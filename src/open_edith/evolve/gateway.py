"""External Model Gateway Proxy and Phase-Scoped Secrets Manager.

Keeps real provider API keys outside agent sandboxes, issues ephemeral per-trial
scoped tokens, enforces per-trial spend caps, applies model-name alias mappings,
captures model_calls & GATEWAY trace events, and scrubs agent-phase secrets before verification.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
import uuid
from dataclasses import dataclass
from typing import Any

import httpx

from ..config import OpenEdithConfig
from ..db import Database


@dataclass
class ScopedTrialToken:
    token: str
    trial_id: str
    job_id: str
    max_trial_spend_usd: float
    spent_usd: float = 0.0
    call_seq: int = 0
    revoked: bool = False


class ModelGateway:
    def __init__(self, config: OpenEdithConfig, db: Database) -> None:
        self.config = config
        self.db = db
        self._trial_tokens: dict[str, ScopedTrialToken] = {}

    def mint_trial_token(self, trial_id: str, job_id: str, max_trial_spend_usd: float) -> str:
        tok = f"oegw_{uuid.uuid4().hex}"
        self._trial_tokens[tok] = ScopedTrialToken(
            token=tok,
            trial_id=trial_id,
            job_id=job_id,
            max_trial_spend_usd=max_trial_spend_usd,
        )
        return tok

    def revoke_trial_token(self, token: str) -> None:
        if token in self._trial_tokens:
            self._trial_tokens[token].revoked = True

    def resolve_model_mapping(self, requested_model: str) -> tuple[str, str | None]:
        row = self.db.fetchone(
            "SELECT target_model, provider_url FROM gateway_mappings WHERE alias = ?",
            (requested_model,),
        )
        if row:
            return str(row["target_model"]), row["provider_url"]
        return requested_model, self.config.upstream_llm_base_url

    def set_model_mapping(self, alias: str, target_model: str, provider_url: str | None = None) -> dict[str, Any]:
        now = time.time()
        self.db.execute(
            """
            INSERT INTO gateway_mappings (alias, target_model, provider_url, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(alias) DO UPDATE SET
                target_model = excluded.target_model,
                provider_url = excluded.provider_url,
                updated_at = excluded.updated_at
            """,
            (alias, target_model, provider_url, now),
        )
        return {"alias": alias, "target_model": target_model, "provider_url": provider_url}

    def list_model_mappings(self) -> list[dict[str, Any]]:
        return self.db.fetchall("SELECT alias, target_model, provider_url, updated_at FROM gateway_mappings ORDER BY alias")

    def remove_model_mapping(self, alias: str) -> bool:
        cur = self.db.execute("DELETE FROM gateway_mappings WHERE alias = ?", (alias,))
        return cur.rowcount > 0

    def clear_model_mappings(self) -> int:
        cur = self.db.execute("DELETE FROM gateway_mappings")
        return cur.rowcount

    # --- Phase-scoped Secrets ("agent" vs "verifier", scrubbed at seal & redacted from traces) ---

    def store_secret(self, name: str, value: str, phase: str = "agent") -> dict[str, Any]:
        if phase not in ("agent", "verifier"):
            raise ValueError("Secret phase must be 'agent' or 'verifier'.")
        sh = hashlib.sha256(value.encode("utf-8")).hexdigest()
        enc = base64.b64encode(value.encode("utf-8")).decode("ascii")
        now = time.time()
        self.db.execute(
            """
            INSERT INTO secrets (secret_name, phase, secret_hash, encrypted_value, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(secret_name) DO UPDATE SET
                phase = excluded.phase,
                secret_hash = excluded.secret_hash,
                encrypted_value = excluded.encrypted_value,
                created_at = excluded.created_at
            """,
            (name, phase, sh, enc, now),
        )
        return {"name": name, "phase": phase, "sha256_prefix": sh[:12], "created_at": now}

    def list_secrets(self) -> list[dict[str, Any]]:
        rows = self.db.fetchall("SELECT secret_name, phase, secret_hash, created_at FROM secrets ORDER BY secret_name")
        return [
            {
                "name": r["secret_name"],
                "phase": r["phase"],
                "sha256_prefix": str(r["secret_hash"])[:12],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def delete_secret(self, name: str) -> bool:
        cur = self.db.execute("DELETE FROM secrets WHERE secret_name = ?", (name,))
        return cur.rowcount > 0

    def get_phase_env(self, phase: str) -> dict[str, str]:
        rows = self.db.fetchall("SELECT secret_name, encrypted_value FROM secrets WHERE phase = ?", (phase,))
        return {
            str(r["secret_name"]): base64.b64decode(str(r["encrypted_value"])).decode("utf-8")
            for r in rows
        }

    def redact_secrets(self, text: str) -> str:
        if not text:
            return text
        rows = self.db.fetchall("SELECT secret_name, encrypted_value FROM secrets")
        out = text
        for r in rows:
            val = base64.b64decode(str(r["encrypted_value"])).decode("utf-8")
            if len(val) >= 4 and val in out:
                out = out.replace(val, f"[REDACTED:{r['secret_name']}]")
        return out

    # --- Proxied Completions / Messages Endpoint ---

    def proxy_completion(
        self,
        scoped_token: str,
        endpoint: str,
        body: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        ctx = self._trial_tokens.get(scoped_token)
        if ctx is None or ctx.revoked:
            return 401, {"error": {"code": "invalid_gateway_token", "message": "Invalid or sealed trial gateway token."}}
        if ctx.spent_usd >= ctx.max_trial_spend_usd:
            return 402, {
                "error": {
                    "code": "trial_spend_cap_exceeded",
                    "message": f"Per-trial spend cap (${ctx.max_trial_spend_usd:.2f}) exceeded.",
                }
            }

        t0 = time.perf_counter()
        req_model = str(body.get("model", "opus-5-5"))
        target_model, provider_url = self.resolve_model_mapping(req_model)
        msgs = body.get("messages", [])
        prompt_text = json.dumps(msgs)
        prompt_tokens = max(16, len(prompt_text) // 4)
        cached_tokens = int(prompt_tokens * 0.4)

        # Forward upstream if configured, else deterministic local gateway response for offline reproducibility
        reply_content = "Inspected files and completed step."
        completion_tokens = 48
        if provider_url and self.config.upstream_llm_api_key:
            try:
                with httpx.Client(timeout=30.0) as client:
                    r = client.post(
                        f"{provider_url.rstrip('/')}/chat/completions",
                        headers={"Authorization": f"Bearer {self.config.upstream_llm_api_key}"},
                        json={**body, "model": target_model},
                    )
                    if r.status_code == 200:
                        up = r.json()
                        reply_content = up["choices"][0]["message"]["content"]
                        u = up.get("usage", {})
                        prompt_tokens = int(u.get("prompt_tokens", prompt_tokens))
                        completion_tokens = int(u.get("completion_tokens", max(8, len(reply_content) // 4)))
            except Exception:
                pass

        cost_usd = round(((prompt_tokens - cached_tokens) * 2.0 + cached_tokens * 0.2 + completion_tokens * 10.0) / 1_000_000.0, 6)
        if ctx.spent_usd + cost_usd > ctx.max_trial_spend_usd:
            return 402, {
                "error": {
                    "code": "trial_spend_cap_exceeded",
                    "message": f"Call would exceed per-trial spend cap (${ctx.max_trial_spend_usd:.2f}).",
                }
            }

        ctx.spent_usd += cost_usd
        ctx.call_seq += 1
        latency = round(time.perf_counter() - t0, 3)

        self.record_gateway_call(
            trial_id=ctx.trial_id,
            job_id=ctx.job_id,
            seq=ctx.call_seq * 10,
            endpoint=endpoint,
            model=target_model,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            latency_sec=latency,
            preview=self.redact_secrets(prompt_text[:200]),
        )

        if endpoint.endswith("/messages"):
            return 200, {
                "id": f"msg_{uuid.uuid4().hex[:16]}",
                "type": "message",
                "role": "assistant",
                "model": target_model,
                "content": [{"type": "text", "text": reply_content}],
                "usage": {"input_tokens": prompt_tokens, "output_tokens": completion_tokens},
            }
        return 200, {
            "id": f"chatcmpl_{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "model": target_model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply_content}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    def record_gateway_call(
        self,
        trial_id: str,
        job_id: str,
        seq: int,
        endpoint: str,
        model: str,
        prompt_tokens: int,
        cached_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        latency_sec: float,
        preview: str = "",
    ) -> None:
        now = time.time()
        call_id = f"mc_{uuid.uuid4().hex[:16]}"
        self.db.execute(
            """
            INSERT INTO model_calls
            (call_id, trial_id, job_id, seq, endpoint, model, prompt_tokens, cached_tokens,
             completion_tokens, cost_usd, latency_sec, key_scope, request_preview, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'scoped', ?, ?)
            """,
            (
                call_id,
                trial_id,
                job_id,
                seq,
                endpoint,
                model,
                prompt_tokens,
                cached_tokens,
                completion_tokens,
                cost_usd,
                latency_sec,
                preview,
                now,
            ),
        )
        ev_data = {
            "title": f"POST {endpoint} · {model}",
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "completion_tokens": completion_tokens,
            "cost_usd": cost_usd,
            "key": "scoped",
        }
        self.db.execute(
            """
            INSERT INTO trace_events
            (event_id, trial_id, job_id, seq, event_type, source, title, input_text, output_text,
             status, duration_sec, cost_usd, data, created_at)
            VALUES (?, ?, ?, ?, 'GATEWAY', 'gateway', ?, ?, ?, 'ok', ?, ?, ?, ?)
            """,
            (
                f"ev_{uuid.uuid4().hex[:16]}",
                trial_id,
                job_id,
                seq,
                f"POST {endpoint} · {model}",
                preview,
                json.dumps({"input_tokens": prompt_tokens, "output_tokens": completion_tokens}),
                latency_sec,
                cost_usd,
                json.dumps(ev_data),
                now,
            ),
        )
