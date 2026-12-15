"""Edith Gateway & Inference Service: auth, tenant RAM caches, ZDR, Flex, async jobs, keepalive."""

from __future__ import annotations

import asyncio
import collections
import hashlib
import hmac
import json
import time
import uuid
from dataclasses import dataclass
from typing import Any

from ..config import OpenEdithConfig
from ..db import Database, hash_api_key
from .engine import CalibratedHybridBackend, LogprobAPIBackend
from .images import ProcessedImage, extract_messages_and_images, validate_and_process_images
from .schemas import (
    EdithAPIError,
    NormalizedAnswer,
    NormalizedDecisionRequest,
    NormalizedQuestion,
    format_decision_response,
    parse_decision_request,
)
from .trajectories import (
    MAX_IMAGE_CONTEXT_TOKENS,
    MAX_TEXT_CONTEXT_TOKENS,
    estimate_tokens,
    is_structured_trajectory_object,
    parse_and_window_structured_input,
)

ANSWER_CACHE_MAX = 100_000
ANSWER_CACHE_TTL_SEC = 24 * 3600
WINDOW_CACHE_MAX = 2_048
WINDOW_CACHE_TTL_SEC = 3600
JOB_TTL_SEC = 2 * 24 * 3600
KEEPALIVE_TOKEN_THRESHOLD = 131_072


@dataclass
class KeyContext:
    key_hash: str
    tenant_id: str
    alias: str
    edith_only: bool
    zdr_enabled: bool
    images_enabled: bool
    credits_usd: float
    max_budget_usd: float | None
    spent_usd: float


class TenantLRUCache:
    def __init__(self, max_entries: int, ttl_sec: float) -> None:
        self.max_entries = max_entries
        self.ttl_sec = ttl_sec
        self._store: collections.OrderedDict[str, tuple[float, Any]] = collections.OrderedDict()

    def get(self, key: str) -> Any | None:
        item = self._store.get(key)
        if item is None:
            return None
        ts, val = item
        if time.time() - ts > self.ttl_sec:
            self._store.pop(key, None)
            return None
        self._store.move_to_end(key)
        return val

    def set(self, key: str, value: Any) -> None:
        self._store[key] = (time.time(), value)
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()


def compute_edith_price_usd(input_tokens: int, service_tier: str) -> float:
    """Whole-request tiering per Edith API Reference:
    Default: <=250K -> $0.04/1M, >250K -> $0.20/1M
    Flex:    <=250K -> $0.02/1M, >250K -> $0.10/1M
    Output tokens are always $0.00.
    """
    if input_tokens <= 250_000:
        rate_per_m = 0.02 if service_tier == "flex" else 0.04
    else:
        rate_per_m = 0.10 if service_tier == "flex" else 0.20
    return (input_tokens * rate_per_m) / 1_000_000.0


class EdithService:
    def __init__(self, config: OpenEdithConfig, db: Database) -> None:
        self.config = config
        self.db = db
        self.answer_cache = TenantLRUCache(ANSWER_CACHE_MAX, ANSWER_CACHE_TTL_SEC)
        self.window_cache = TenantLRUCache(WINDOW_CACHE_MAX, WINDOW_CACHE_TTL_SEC)
        self.hybrid_backend = CalibratedHybridBackend()
        if config.upstream_llm_base_url and config.decision_backend in ("logprobs", "auto"):
            self.backend = LogprobAPIBackend(
                base_url=config.upstream_llm_base_url,
                api_key=config.upstream_llm_api_key,
                model=config.upstream_llm_model,
                fallback=self.hybrid_backend,
            )
        else:
            self.backend = self.hybrid_backend

    def authenticate_key(
        self,
        auth_header: str | None,
        x_api_key: str | None,
        dialect: str = "openai",
        require_eval_access: bool = False,
    ) -> KeyContext:
        raw_key: str | None = None
        if auth_header:
            if auth_header.lower().startswith("bearer "):
                raw_key = auth_header[7:].strip()
            else:
                raw_key = auth_header.strip()
        elif x_api_key:
            raw_key = x_api_key.strip()

        if not raw_key:
            if not self.config.require_auth:
                raw_key = self.config.default_api_key
            else:
                raise EdithAPIError(
                    401,
                    "missing_api_key",
                    "Missing API key. Pass Authorization: Bearer $EVOLVE_API_KEY or x-api-key.",
                    error_type="authentication_error",
                    dialect=dialect,
                )

        kh = hash_api_key(raw_key)
        row = self.db.fetchone("SELECT * FROM api_keys WHERE key_hash = ?", (kh,))
        if row is None:
            raise EdithAPIError(
                401,
                "invalid_api_key",
                "Invalid API key provided.",
                error_type="authentication_error",
                dialect=dialect,
            )
        if row["blocked"]:
            raise EdithAPIError(
                403,
                "key_blocked",
                "This API key has been disabled.",
                error_type="permission_error",
                dialect=dialect,
            )
        if row["expires_at"] is not None and time.time() > float(row["expires_at"]):
            raise EdithAPIError(
                401,
                "key_expired",
                "This API key has expired.",
                error_type="authentication_error",
                dialect=dialect,
            )
        if require_eval_access and bool(row["edith_only"]):
            raise EdithAPIError(
                403,
                "edith_only",
                "This Edith-only API key cannot access evaluation, sandbox, or dataset endpoints.",
                error_type="permission_error",
                dialect=dialect,
            )

        return KeyContext(
            key_hash=kh,
            tenant_id=str(row["tenant_id"]),
            alias=str(row["alias"]),
            edith_only=bool(row["edith_only"]),
            zdr_enabled=bool(row["zdr_enabled"]) or self.config.org_zdr_enabled,
            images_enabled=bool(row["images_enabled"]),
            credits_usd=float(row["credits_usd"]),
            max_budget_usd=float(row["max_budget_usd"]) if row["max_budget_usd"] is not None else None,
            spent_usd=float(row["spent_usd"]),
        )

    def _check_credits(self, key_ctx: KeyContext, dialect: str) -> None:
        if key_ctx.credits_usd <= 0.0:
            raise EdithAPIError(
                402,
                "insufficient_credits",
                "Account credits are exhausted.",
                error_type="billing_error",
                dialect=dialect,
            )
        if key_ctx.max_budget_usd is not None and key_ctx.spent_usd >= key_ctx.max_budget_usd:
            raise EdithAPIError(
                402,
                "key_budget_exceeded",
                "API key spend ceiling (max_budget) has been reached.",
                error_type="billing_error",
                dialect=dialect,
            )

    def _prepare_premise_and_images(
        self,
        req: NormalizedDecisionRequest,
        key_ctx: KeyContext,
        bypass_cache: bool,
        zdr: bool,
    ) -> tuple[str, list[ProcessedImage], bool]:
        """Return (rendered_premise, processed_images, window_cache_hit)."""
        raw_in = req.raw_input
        raw_images: list[tuple[str, str]] = []
        window_cache_hit = False

        if req.top_level_images:
            for idx, b64 in enumerate(req.top_level_images):
                raw_images.append((b64, f"images[{idx}]"))

        if isinstance(raw_in, str):
            premise = raw_in
        elif isinstance(raw_in, list):
            premise, msg_imgs = extract_messages_and_images(raw_in, dialect=req.dialect)
            raw_images.extend(msg_imgs)
        elif isinstance(raw_in, dict):
            # Check OpenAI /v1/decisions rule: structured trajectory + images only supported on /v1/systemone (jev)
            if req.dialect != "jev" and raw_images:
                raise EdithAPIError(
                    400,
                    "invalid_request",
                    "Structured trajectories with images are only accepted on POST /v1/systemone.",
                    param="input",
                    dialect=req.dialect,
                )
            use_win_cache = not bypass_cache and not zdr
            win_key = ""
            if use_win_cache:
                raw_sig = hashlib.sha256(
                    (key_ctx.tenant_id + ":" + json.dumps(raw_in, sort_keys=True)).encode("utf-8")
                ).hexdigest()
                win_key = f"win:{raw_sig}"
                cached_premise = self.window_cache.get(win_key)
                if cached_premise is not None:
                    premise = cached_premise
                    window_cache_hit = True
                else:
                    premise = parse_and_window_structured_input(raw_in, dialect=req.dialect)
                    self.window_cache.set(win_key, premise)
            else:
                premise = parse_and_window_structured_input(raw_in, dialect=req.dialect)
        else:
            raise EdithAPIError(
                422 if req.dialect == "jev" else 400,
                "invalid_request",
                "'input' must be a plain-text string, message array, or structured ATIF/OTel trajectory.",
                param="state" if req.dialect == "jev" else "input",
                dialect=req.dialect,
            )

        processed_images: list[ProcessedImage] = []
        if raw_images:
            if not key_ctx.images_enabled:
                raise EdithAPIError(
                    403,
                    "images_not_enabled",
                    "Image inputs are not enabled for this API key.",
                    error_type="permission_error",
                    dialect=req.dialect,
                )
            processed_images = validate_and_process_images(raw_images, dialect=req.dialect)

        # Token context window checks
        premise_tokens = estimate_tokens(premise)
        image_tokens = sum(im.tokens for im in processed_images)
        q_tokens = sum(
            estimate_tokens(q.instructions)
            + sum(estimate_tokens(f"{c.value} {c.description}") for c in q.choices)
            + sum(estimate_tokens(f"{lv.label} {lv.description}") for lv in q.levels)
            + 8
            for q in req.questions
        )

        if processed_images:
            if premise_tokens + image_tokens + q_tokens > MAX_IMAGE_CONTEXT_TOKENS:
                raise EdithAPIError(
                    400,
                    "context_length_exceeded",
                    f"Multimodal request ({premise_tokens + image_tokens + q_tokens} tokens) exceeds {MAX_IMAGE_CONTEXT_TOKENS} token limit.",
                    param="input",
                    dialect=req.dialect,
                )
        else:
            # Plain-text input exceeding 1,048,576 tokens or leaving no room for at least 1 question
            min_q_tok = max(8, q_tokens // max(1, len(req.questions)))
            if premise_tokens > MAX_TEXT_CONTEXT_TOKENS or premise_tokens + min_q_tok > MAX_TEXT_CONTEXT_TOKENS:
                raise EdithAPIError(
                    400,
                    "context_length_exceeded",
                    f"Input ({premise_tokens} tokens) exceeds {MAX_TEXT_CONTEXT_TOKENS} token context window.",
                    param="input",
                    dialect=req.dialect,
                )

        return premise, processed_images, window_cache_hit

    def _score_with_question_splitting(
        self,
        premise: str,
        images: list[ProcessedImage],
        questions: list[NormalizedQuestion],
    ) -> tuple[list[NormalizedAnswer], int]:
        """Per Edith billing rules: if run + questions exceeds 1,048,576 tokens, split questions
        into batches automatically while billing the run once.
        """
        premise_tok = estimate_tokens(premise)
        budget = max(64, MAX_TEXT_CONTEXT_TOKENS - premise_tok)
        batches: list[list[NormalizedQuestion]] = []
        curr: list[NormalizedQuestion] = []
        curr_tok = 0
        total_q_tok = 0
        for q in questions:
            qt = (
                estimate_tokens(q.instructions)
                + sum(estimate_tokens(f"{c.value} {c.description}") for c in q.choices)
                + sum(estimate_tokens(f"{lv.label} {lv.description}") for lv in q.levels)
                + 8
            )
            total_q_tok += qt
            if curr and curr_tok + qt > budget:
                batches.append(curr)
                curr = [q]
                curr_tok = qt
            else:
                curr.append(q)
                curr_tok += qt
        if curr:
            batches.append(curr)

        all_answers: list[NormalizedAnswer] = []
        for batch in batches:
            all_answers.extend(self.backend.score_questions(premise, images, batch))
        return all_answers, total_q_tok

    def execute_decision_sync(
        self,
        body: Any,
        route: str,
        forced_dialect: str | None,
        key_ctx: KeyContext,
        cache_header: str | None = None,
        zdr_header: str | None = None,
        usage_detail_header: str | None = None,
        prefer_header: str | None = None,
    ) -> tuple[int, dict[str, str], dict[str, Any], bool]:
        """Execute a foreground or background decision call.

        Returns (http_status, extra_headers, response_payload, use_keepalive_stream).
        """
        t_start = time.perf_counter()
        prefer_async = bool(prefer_header and "respond-async" in prefer_header.lower())
        req = parse_decision_request(body, forced_dialect=forced_dialect, prefer_async_header=prefer_async)

        zdr_req = bool(zdr_header and zdr_header.strip().lower() in ("true", "1", "yes"))
        zdr = zdr_req or key_ctx.zdr_enabled
        bypass_cache = zdr or bool(cache_header and cache_header.strip().lower() == "bypass")
        want_usage_detail = bool(
            usage_detail_header and usage_detail_header.strip().lower() in ("true", "1", "yes")
        )

        self._check_credits(key_ctx, dialect=req.dialect)

        if zdr and req.background:
            raise EdithAPIError(
                403,
                "zdr_background_disabled",
                "Background jobs ('background: true' / 'Prefer: respond-async') are disabled under Zero Data Retention (ZDR).",
                error_type="permission_error",
                param="background",
                dialect=req.dialect,
            )

        request_id = f"req_{uuid.uuid4().hex[:24]}"
        headers_out: dict[str, str] = {
            "x-request-id": request_id,
            "Timing-Allow-Origin": "*",
        }
        if zdr:
            headers_out["x-edith-zdr"] = "true"
            headers_out["Cache-Control"] = "no-store"

        # Validate premise & images upfront even for background jobs
        t_render0 = time.perf_counter()
        premise, images, _ = self._prepare_premise_and_images(
            req, key_ctx=key_ctx, bypass_cache=bypass_cache, zdr=zdr
        )
        render_ms = round((time.perf_counter() - t_render0) * 1000.0, 2)

        if req.background:
            job_id = f"job_{uuid.uuid4().hex[:24]}"
            now = time.time()
            self.db.execute(
                """
                INSERT INTO edith_jobs
                (job_id, owner_key_hash, tenant_id, model, service_tier, status, http_status, response_json, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, 'queued', 202, NULL, ?, ?)
                """,
                (job_id, key_ctx.key_hash, key_ctx.tenant_id, req.model, req.service_tier, now, now + JOB_TTL_SEC),
            )
            # Schedule background execution immediately on event loop or inline thread
            self._finish_background_job(
                job_id=job_id,
                request_id=request_id,
                route=route,
                req=req,
                key_ctx=key_ctx,
                premise=premise,
                images=images,
                bypass_cache=bypass_cache,
                want_usage_detail=want_usage_detail,
            )
            headers_out["Location"] = f"/v1/jobs/{job_id}"
            headers_out["Retry-After"] = "5"
            return (
                202,
                headers_out,
                {
                    "object": "decision.job",
                    "id": job_id,
                    "status": "queued",
                    "model": req.model,
                    "created_at": int(now),
                    "url": f"/v1/jobs/{job_id}",
                },
                False,
            )

        payload, total_tokens, use_keepalive, total_ms = self._compute_decision_payload(
            request_id=request_id,
            route=route,
            req=req,
            key_ctx=key_ctx,
            premise=premise,
            images=images,
            bypass_cache=bypass_cache,
            zdr=zdr,
            want_usage_detail=want_usage_detail,
            mode="sync",
            t_start=t_start,
            render_ms=render_ms,
        )
        headers_out["Server-Timing"] = f"total;dur={total_ms}"
        if use_keepalive:
            headers_out["x-edith-keepalive"] = "true"
        return 200, headers_out, payload, use_keepalive

    def _finish_background_job(
        self,
        job_id: str,
        request_id: str,
        route: str,
        req: NormalizedDecisionRequest,
        key_ctx: KeyContext,
        premise: str,
        images: list[ProcessedImage],
        bypass_cache: bool,
        want_usage_detail: bool,
    ) -> None:
        t0 = time.perf_counter()
        try:
            payload, _, _, _ = self._compute_decision_payload(
                request_id=request_id,
                route=route,
                req=req,
                key_ctx=key_ctx,
                premise=premise,
                images=images,
                bypass_cache=bypass_cache,
                zdr=False,
                want_usage_detail=want_usage_detail,
                mode="background",
                t_start=t0,
                render_ms=0.1,
            )
            self.db.execute(
                "UPDATE edith_jobs SET status = 'completed', http_status = 200, response_json = ? WHERE job_id = ?",
                (json.dumps(payload), job_id),
            )
        except EdithAPIError as exc:
            st, err_body = exc.to_payload(req.dialect)
            self.db.execute(
                "UPDATE edith_jobs SET status = 'failed', http_status = ?, response_json = ? WHERE job_id = ?",
                (st, json.dumps(err_body), job_id),
            )

    def poll_job(self, job_id: str, key_ctx: KeyContext, dialect: str = "openai") -> tuple[int, dict[str, str], dict[str, Any]]:
        row = self.db.fetchone("SELECT * FROM edith_jobs WHERE job_id = ?", (job_id,))
        if row is None:
            raise EdithAPIError(
                404, "job_not_found", f"Background job '{job_id}' was not found or expired.", error_type="not_found_error", dialect=dialect
            )
        # Constant-time owner SHA-256 verification per security.md
        if not hmac.compare_digest(str(row["owner_key_hash"]), key_ctx.key_hash):
            raise EdithAPIError(
                404, "job_not_found", f"Background job '{job_id}' was not found or expired.", error_type="not_found_error", dialect=dialect
            )
        if time.time() > float(row["expires_at"]):
            self.db.execute("DELETE FROM edith_jobs WHERE job_id = ?", (job_id,))
            raise EdithAPIError(
                404, "job_not_found", f"Background job '{job_id}' has expired.", error_type="not_found_error", dialect=dialect
            )
        status = str(row["status"])
        if status in ("queued", "running"):
            return (
                202,
                {"Retry-After": "5"},
                {
                    "object": "decision.job",
                    "id": job_id,
                    "status": status,
                    "model": row["model"],
                    "created_at": int(row["created_at"]),
                    "url": f"/v1/jobs/{job_id}",
                },
            )
        body = json.loads(row["response_json"]) if row["response_json"] else {}
        return int(row["http_status"]), {}, body

    def _compute_decision_payload(
        self,
        request_id: str,
        route: str,
        req: NormalizedDecisionRequest,
        key_ctx: KeyContext,
        premise: str,
        images: list[ProcessedImage],
        bypass_cache: bool,
        zdr: bool,
        want_usage_detail: bool,
        mode: str,
        t_start: float,
        render_ms: float,
    ) -> tuple[dict[str, Any], int, bool, float]:
        decision_id = f"dec_{uuid.uuid4().hex[:28]}"
        premise_tokens = estimate_tokens(premise)
        image_tokens = sum(im.tokens for im in images)

        # Build tenant-isolated cache key
        q_canonical = json.dumps(
            [
                {
                    "t": q.qtype,
                    "n": q.name,
                    "i": q.instructions,
                    "c": [(c.value, c.description) for c in q.choices],
                    "l": [(lv.label, lv.description) for lv in q.levels],
                }
                for q in req.questions
            ],
            sort_keys=True,
        )
        img_hashes = ",".join(im.sha256 for im in images)
        cache_key = hashlib.sha256(
            f"{key_ctx.tenant_id}|{req.model}|{premise}|{q_canonical}|{img_hashes}".encode("utf-8")
        ).hexdigest()

        t_eng0 = time.perf_counter()
        cache_hit = False
        cached_entry = None if bypass_cache else self.answer_cache.get(cache_key)
        if cached_entry is not None:
            answers, q_tokens = cached_entry
            cache_hit = True
        else:
            answers, q_tokens = self._score_with_question_splitting(premise, images, req.questions)
            if not bypass_cache:
                self.answer_cache.set(cache_key, (answers, q_tokens))
        engine_ms = round((time.perf_counter() - t_eng0) * 1000.0, 2)

        total_input_tokens = premise_tokens + image_tokens + q_tokens
        cached_tokens = (premise_tokens + image_tokens) if cache_hit else 0
        cost_usd = compute_edith_price_usd(total_input_tokens, req.service_tier)

        # Settle billing metadata on caller's API key
        self.db.execute(
            "UPDATE api_keys SET spent_usd = spent_usd + ?, credits_usd = MAX(0.0, credits_usd - ?) WHERE key_hash = ?",
            (cost_usd, cost_usd, key_ctx.key_hash),
        )

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        usage_detail = None
        timing_obj = None
        if want_usage_detail:
            usage_detail = {
                "engine_prompt_tokens": total_input_tokens,
                "cached_input_tokens": cached_tokens,
                "computed_input_tokens": total_input_tokens - cached_tokens,
                "answer_cache_claims": len(req.questions) if cache_hit else 0,
            }
            timing_obj = {
                "render_ms": render_ms,
                "engine_ms": engine_ms,
                "total_ms": total_ms,
            }

        # Metadata-only activity record (never logs raw trace/questions/images; summary omitted under ZDR)
        summary_meta = (
            None
            if zdr
            else json.dumps(
                {
                    "questions": [q.name or q.qtype for q in req.questions[:8]],
                    "top_answers": [
                        {
                            "name": a.name,
                            "type": a.qtype,
                            "value": a.probability if a.qtype == "predicate" else (a.choice if a.qtype == "choice" else a.score),
                        }
                        for a in answers[:8]
                    ],
                }
            )
        )
        self.db.execute(
            """
            INSERT INTO edith_requests
            (request_id, decision_id, tenant_id, key_hash, key_alias, route, dialect, model, service_tier, mode,
             input_tokens, cached_tokens, image_tokens, question_count, cost_usd, latency_ms, cache_hit, zdr, status_code, summary_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 200, ?, ?)
            """,
            (
                request_id,
                decision_id,
                key_ctx.tenant_id,
                key_ctx.key_hash,
                key_ctx.alias,
                route,
                req.dialect,
                req.model,
                req.service_tier,
                mode,
                total_input_tokens,
                cached_tokens,
                image_tokens,
                len(req.questions),
                cost_usd,
                total_ms,
                int(cache_hit),
                int(zdr),
                summary_meta,
                time.time(),
            ),
        )

        payload = format_decision_response(
            decision_id=decision_id,
            dialect=req.dialect,
            model=req.model,
            service_tier=req.service_tier,
            answers=answers,
            input_tokens=total_input_tokens,
            cached_tokens=cached_tokens,
            image_tokens=image_tokens,
            cost_usd=cost_usd,
            usage_detail=usage_detail,
            timing=timing_obj,
        )
        use_keepalive = mode == "sync" and total_input_tokens > KEEPALIVE_TOKEN_THRESHOLD
        return payload, total_input_tokens, use_keepalive, total_ms
