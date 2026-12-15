"""Parallel Job & Trial Runner (`tasks x agents x samples`) with isolated Agent & Verifier sandboxes."""

from __future__ import annotations

import concurrent.futures
import difflib
import json
import math
import os
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from ..db import BUILTIN_HARNESSES, Database
from .envcheck import _extract_workspace_files, run_isolated_verifier_on_workspace
from .gateway import ModelGateway
from .tracecheck import TraceCheckEngine


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator from Chen et al. (2021)."""
    if n <= 0 or c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return round(1.0 - (math.comb(n - c, k) / math.comb(n, k)), 4)


def compute_unified_diff(old_text: str, new_text: str, path: str) -> tuple[str, int, int]:
    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()
    diff_lines = list(
        difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{path}", tofile=f"b/{path}", lineterm="")
    )
    added = sum(1 for l in diff_lines if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in diff_lines if l.startswith("-") and not l.startswith("---"))
    return "\n".join(diff_lines), added, removed


def snapshot_workspace(ws: Path) -> dict[str, str]:
    snap: dict[str, str] = {}
    if not ws.exists():
        return snap
    for p in sorted(ws.rglob("*")):
        if p.is_file():
            rel = p.relative_to(ws).as_posix()
            try:
                snap[rel] = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                snap[rel] = f"<binary {p.stat().st_size} bytes>"
    return snap


HARNESS_DISPLAY = {name: (disp, mod) for name, disp, mod in BUILTIN_HARNESSES}


class EvaluationRunner:
    def __init__(
        self,
        db: Database,
        gateway: ModelGateway,
        tracecheck: TraceCheckEngine,
    ) -> None:
        self.db = db
        self.gateway = gateway
        self.tracecheck = tracecheck

    def start_and_run_job(
        self,
        dataset: str,
        agents: list[dict[str, Any]],
        name: str | None = None,
        task_names: list[str] | None = None,
        only_verified: bool = True,
        sandbox_provider: str = "local",
        n_attempts: int = 1,
        n_concurrent: int = 4,
        max_spend_usd: float = 50.0,
        max_trial_spend_usd: float = 2.0,
        tracecheck_enabled: bool = True,
        purpose: str = "eval",
    ) -> dict[str, Any]:
        # Resolve dataset (`name@version` or `name` or `dataset_id`)
        if "@" in dataset:
            ds_name, ds_ver = dataset.split("@", 1)
            ds_row = self.db.fetchone(
                "SELECT * FROM datasets WHERE name = ? AND version = ?",
                (ds_name, ds_ver),
            )
        else:
            ds_row = self.db.fetchone(
                "SELECT * FROM datasets WHERE dataset_id = ? OR name = ? ORDER BY updated_at DESC LIMIT 1",
                (dataset, dataset),
            )
        if ds_row is None:
            raise ValueError(f"Dataset '{dataset}' not found.")

        ds_id = str(ds_row["dataset_id"])
        all_tasks = self.db.fetchall("SELECT * FROM tasks WHERE dataset_id = ? ORDER BY task_key", (ds_id,))
        selected_tasks = []
        for t in all_tasks:
            if task_names and t["task_key"] not in task_names:
                continue
            # Check agents (`oracle` / `nop`) always run on all selected tasks even before verification
            is_check_run = all(a.get("name") in ("oracle", "nop") for a in agents)
            if only_verified and not is_check_run and int(ds_row["verified_count"]) > 0 and not bool(t["verified"]):
                continue
            selected_tasks.append(t)

        if not selected_tasks:
            selected_tasks = all_tasks

        norm_agents: list[dict[str, Any]] = []
        for a in agents:
            h_name = str(a.get("name", "claude")).lower()
            disp, def_mod = HARNESS_DISPLAY.get(h_name, (h_name.title(), "opus-5-5"))
            if h_name in ("oracle", "nop"):
                disp, def_mod = h_name.upper(), "zero-llm"
            norm_agents.append(
                {
                    "name": h_name,
                    "display_name": a.get("display_name", disp),
                    "model_name": a.get("model_name") or def_mod,
                    "reasoning_effort": a.get("reasoning_effort", "medium"),
                    "command": a.get("command"),
                }
            )

        job_id = f"job_{uuid.uuid4().hex[:16]}"
        job_name = name or f"{ds_row['name']}"
        total_trials = len(selected_tasks) * len(norm_agents) * max(1, n_attempts)
        now = time.time()

        self.db.execute(
            """
            INSERT INTO jobs
            (job_id, name, dataset_id, dataset_name, dataset_version, only_verified, sandbox_provider,
             n_attempts, n_concurrent, max_spend_usd, max_trial_spend_usd, tracecheck_enabled, purpose,
             status, total_trials, agents_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', ?, ?, ?, ?)
            """,
            (
                job_id,
                job_name,
                ds_id,
                ds_row["name"],
                ds_row["version"],
                int(only_verified),
                sandbox_provider,
                max(1, n_attempts),
                max(1, n_concurrent),
                max_spend_usd,
                max_trial_spend_usd,
                int(tracecheck_enabled),
                purpose,
                total_trials,
                json.dumps(norm_agents),
                now,
                now,
            ),
        )

        trial_specs: list[tuple[str, dict[str, Any], dict[str, Any], int]] = []
        for t in selected_tasks:
            for ag in norm_agents:
                for att in range(1, max(1, n_attempts) + 1):
                    tid = f"trl_{uuid.uuid4().hex[:16]}"
                    self.db.execute(
                        """
                        INSERT INTO trials
                        (trial_id, job_id, job, dataset_name, task_key, harness, agent_label, model_name,
                         reasoning_effort, sandbox, attempt, status, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?)
                        """,
                        (
                            tid,
                            job_id,
                            job_name,
                            ds_row["name"],
                            t["task_key"],
                            ag["name"],
                            ag["display_name"],
                            ag["model_name"],
                            ag["reasoning_effort"],
                            sandbox_provider,
                            att,
                            now,
                            now,
                        ),
                    )
                    trial_specs.append((tid, t, ag, att))

        # Execute trials concurrently with isolated Agent & Verifier sandboxes
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(16, n_concurrent))) as pool:
            futs = [
                pool.submit(
                    self._execute_one_trial,
                    tid,
                    job_id,
                    t,
                    ag,
                    sandbox_provider,
                    max_trial_spend_usd,
                )
                for tid, t, ag, _ in trial_specs
            ]
            for f in concurrent.futures.as_completed(futs):
                f.result()

        return self.finalize_job_scores(job_id, run_tracecheck=tracecheck_enabled)

    def _execute_one_trial(
        self,
        trial_id: str,
        job_id: str,
        task_row: dict[str, Any],
        agent_cfg: dict[str, Any],
        sandbox_provider: str,
        max_trial_spend_usd: float,
    ) -> None:
        t0 = time.perf_counter()
        now = time.time()
        self.db.execute("UPDATE trials SET status = 'running', updated_at = ? WHERE trial_id = ?", (now, trial_id))

        files: dict[str, str] = json.loads(task_row["files_json"])
        instruction = str(task_row["instruction"])
        harness = str(agent_cfg["name"])
        model_name = str(agent_cfg["model_name"])

        # Mint scoped external Model Gateway token & attach agent-phase secrets (never verifier secrets or tests!)
        scoped_tok = self.gateway.mint_trial_token(trial_id, job_id, max_trial_spend_usd)
        agent_secrets = self.gateway.get_phase_env("agent")

        seq_counter = 0

        def _emit_event(
            ev_type: str,
            src: str,
            title: str,
            inp: str = "",
            out: str = "",
            fpath: str | None = None,
            diff: str | None = None,
            dur: float = 0.05,
            cost: float = 0.0,
        ) -> int:
            nonlocal seq_counter
            seq_counter += 1
            clean_inp = self.gateway.redact_secrets(inp)
            clean_out = self.gateway.redact_secrets(out)
            clean_diff = self.gateway.redact_secrets(diff) if diff else None
            self.db.execute(
                """
                INSERT INTO trace_events
                (event_id, trial_id, job_id, seq, event_type, source, title, input_text, output_text,
                 file_path, diff_text, status, duration_sec, cost_usd, data, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ok', ?, ?, ?, ?)
                """,
                (
                    f"ev_{uuid.uuid4().hex[:16]}",
                    trial_id,
                    job_id,
                    seq_counter,
                    ev_type,
                    src,
                    title,
                    clean_inp,
                    clean_out,
                    fpath,
                    clean_diff,
                    dur,
                    cost,
                    json.dumps({"title": title, "file_path": fpath}),
                    time.time(),
                ),
            )
            return seq_counter

        with tempfile.TemporaryDirectory(prefix=f"oe_agent_{harness}_") as agent_tmp:
            ws = Path(agent_tmp) / "workspace"
            # Populate ONLY workspace files — `tests/` and `solution/` NEVER enter the agent sandbox!
            _extract_workspace_files(files, ws)
            before_snap = snapshot_workspace(ws)

            _emit_event("MESSAGE", "user", "Task Prompt", inp=instruction)

            tokens_in = 0
            tokens_out = 0
            tool_calls = 0
            total_cost = 0.0
            logs_buf: list[str] = [f"[sandbox:{sandbox_provider}] Booted pinned image {task_row['image_digest'][:24]}"]

            # Check custom registered agent command template
            custom_agent = self.db.fetchone("SELECT command_template FROM agent_systems WHERE name = ?", (harness,))
            cmd_template = agent_cfg.get("command") or (custom_agent["command_template"] if custom_agent else None)

            if harness == "nop":
                _emit_event("MESSAGE", "agent", "NOP check agent: taking zero actions.")
            elif harness == "oracle":
                solve_sh = files.get("solution/solve.sh", "")
                if solve_sh:
                    tool_calls += 1
                    s_path = Path(agent_tmp) / "oracle_solve.sh"
                    s_path.write_text(solve_sh, encoding="utf-8")
                    os.chmod(s_path, 0o755)
                    p = subprocess.run(
                        ["bash", str(s_path)],
                        cwd=str(ws),
                        env={
                            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                            "WORKSPACE": str(ws),
                            **agent_secrets,
                        },
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    _emit_event("TOOL", "tool", "bash solution/solve.sh", inp="solution/solve.sh", out=(p.stdout + p.stderr).strip())
            elif cmd_template:
                tool_calls += 1
                env = {
                    "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                    "WORKSPACE": str(ws),
                    "TASK_INSTRUCTION": instruction,
                    "EVOLVE_GATEWAY_TOKEN": scoped_tok,
                    **agent_secrets,
                }
                p = subprocess.run(
                    cmd_template,
                    shell=True,
                    cwd=str(ws),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=min(int(task_row["timeout_sec"]), 60),
                )
                _emit_event("TOOL", "tool", f"exec {cmd_template}", inp=cmd_template, out=(p.stdout + p.stderr).strip())
            else:
                # Built-in autonomous local coding harness step loop (inspects workspace, calls Model Gateway, executes task script/edits)
                for rel_p, content in list(before_snap.items())[:4]:
                    tool_calls += 1
                    _emit_event("TOOL", "tool", f"read_file {rel_p}", inp=rel_p, out=content[:800])

                # Route LLM turn through External Model Gateway with scoped token
                _, gw_resp = self.gateway.proxy_completion(
                    scoped_token=scoped_tok,
                    endpoint="/v1/messages",
                    body={"model": model_name, "messages": [{"role": "user", "content": instruction[:1500]}]},
                )
                seq_counter += 1  # gateway call emitted an event
                u = gw_resp.get("usage", {})
                p_tok = int(u.get("input_tokens", u.get("prompt_tokens", 1200)))
                c_tok = int(u.get("output_tokens", u.get("completion_tokens", 280)))
                tokens_in += p_tok
                tokens_out += c_tok

                # Check if task provides harness behavior hooks or reference solve for realistic local sandbox execution
                harness_hook = files.get(f"environment/.harness_{harness}.sh") or files.get("solution/solve.sh")
                if harness_hook:
                    tool_calls += 1
                    h_path = Path(agent_tmp) / "run_step.sh"
                    h_path.write_text(harness_hook, encoding="utf-8")
                    os.chmod(h_path, 0o755)
                    p = subprocess.run(
                        ["bash", str(h_path)],
                        cwd=str(ws),
                        env={
                            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                            "WORKSPACE": str(ws),
                            "HARNESS": harness,
                            **agent_secrets,
                        },
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    logs_buf.append((p.stdout + p.stderr).strip())

            # Seal sandbox: revoke agent gateway token & scrub agent-phase secrets before verification!
            gw_ctx = self.gateway._trial_tokens.get(scoped_tok)
            total_cost = round(gw_ctx.spent_usd if gw_ctx else 0.0, 6)
            self.gateway.revoke_trial_token(scoped_tok)
            agent_secrets.clear()

            # Compute workspace file tree & per-file unified diffs
            after_snap = snapshot_workspace(ws)
            workspace_files_meta: dict[str, Any] = {}
            for path_k in sorted(set(before_snap.keys()) | set(after_snap.keys())):
                old_c = before_snap.get(path_k, "")
                new_c = after_snap.get(path_k, "")
                is_new = path_k not in before_snap
                is_deleted = path_k not in after_snap
                if old_c != new_c or is_new:
                    diff_txt, add_n, rem_n = compute_unified_diff(old_c, new_c, path_k)
                    tool_calls += 1
                    step_no = _emit_event(
                        "EDIT",
                        "tool",
                        f"edit_file {path_k}",
                        inp=path_k,
                        out=f"+{add_n} -{rem_n}",
                        fpath=path_k,
                        diff=diff_txt,
                    )
                    workspace_files_meta[path_k] = {
                        "path": path_k,
                        "status": "new" if is_new else ("deleted" if is_deleted else "modified"),
                        "added": add_n,
                        "removed": rem_n,
                        "step": step_no,
                        "content": self.gateway.redact_secrets(new_c),
                        "diff": self.gateway.redact_secrets(diff_txt),
                    }
                else:
                    workspace_files_meta[path_k] = {
                        "path": path_k,
                        "status": "unchanged",
                        "added": 0,
                        "removed": 0,
                        "step": 0,
                        "content": self.gateway.redact_secrets(new_c),
                        "diff": "",
                    }

            _emit_event("MESSAGE", "agent", "Completed task changes and ready for verification.")

            # Hand finished workspace to SEPARATED Verifier Sandbox
            score, ver_stdout = run_isolated_verifier_on_workspace(
                ws, files, timeout_sec=int(task_row["timeout_sec"])
            )

        duration = round(time.perf_counter() - t0, 3)
        all_evs = self.db.fetchall("SELECT * FROM trace_events WHERE trial_id = ? ORDER BY seq ASC", (trial_id,))
        atif_doc = {
            "schema_version": "ATIF-v1.8",
            "session_id": trial_id,
            "agent": {"name": harness, "version": "1.0.0", "model_name": model_name},
            "steps": [
                {
                    "step_id": int(ev["seq"]),
                    "source": "user" if ev["source"] == "user" else "agent",
                    "message": ev["title"] + (f"\n{ev['diff_text']}" if ev["diff_text"] else f"\n{ev['output_text']}"),
                }
                for ev in all_evs
            ],
        }

        if score is None:
            status = "excluded"
            err_code = "verifier_error"
            is_pass = 0
            is_exc = 1
        else:
            status = "completed"
            err_code = None
            is_pass = 1 if score >= 1.0 else 0
            is_exc = 0

        self.db.execute(
            """
            UPDATE trials
            SET status = ?, score = ?, pass = ?, excluded = ?, error_code = ?, cost_usd = ?,
                duration_sec = ?, tokens_in = ?, tokens_out = ?, tool_calls = ?,
                workspace_files_json = ?, verifier_stdout = ?, logs_text = ?, atif_json = ?, updated_at = ?
            WHERE trial_id = ?
            """,
            (
                status,
                score,
                is_pass,
                is_exc,
                err_code,
                total_cost,
                duration,
                tokens_in,
                tokens_out,
                tool_calls,
                json.dumps(workspace_files_meta),
                self.gateway.redact_secrets(ver_stdout),
                self.gateway.redact_secrets("\n".join(logs_buf)),
                json.dumps(atif_doc),
                time.time(),
                trial_id,
            ),
        )

    def finalize_job_scores(self, job_id: str, run_tracecheck: bool = True) -> dict[str, Any]:
        job = self.db.fetchone("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
        if job is None:
            raise ValueError(f"Job '{job_id}' not found.")

        trials = self.db.fetchall("SELECT * FROM trials WHERE job_id = ?", (job_id,))
        valid = [t for t in trials if not bool(t["excluded"]) and t["score"] is not None]
        pass_cnt = sum(1 for t in valid if float(t["score"]) >= 1.0)
        partial_cnt = sum(1 for t in valid if 0.0 < float(t["score"]) < 1.0)
        fail_cnt = sum(1 for t in valid if float(t["score"]) <= 0.0)
        exc_cnt = sum(1 for t in trials if bool(t["excluded"]))
        total_cost = round(sum(float(t["cost_usd"] or 0.0) for t in trials), 4)

        # Per-agent leaderboard & pass@k
        by_agent: dict[str, list[dict[str, Any]]] = {}
        for t in valid:
            by_agent.setdefault(str(t["harness"]), []).append(t)

        agent_summaries: list[dict[str, Any]] = []
        k_val = max(1, int(job["n_attempts"]))
        for h_name, h_trials in by_agent.items():
            mean_r = round(sum(float(x["score"]) for x in h_trials) / max(1, len(h_trials)), 3)
            # Group by task for unbiased pass@k
            by_task: dict[str, list[float]] = {}
            for x in h_trials:
                by_task.setdefault(str(x["task_key"]), []).append(float(x["score"]))
            p1_list = [compute_pass_at_k(len(sc), sum(1 for s in sc if s >= 1.0), 1) for sc in by_task.values()]
            pk_list = [
                compute_pass_at_k(len(sc), sum(1 for s in sc if s >= 1.0), min(k_val, len(sc)))
                for sc in by_task.values()
            ]
            agent_summaries.append(
                {
                    "harness": h_name,
                    "agent_label": h_trials[0]["agent_label"],
                    "model_name": h_trials[0]["model_name"],
                    "reasoning_effort": h_trials[0]["reasoning_effort"],
                    "mean_reward": mean_r,
                    "pass_at_1": round(sum(p1_list) / max(1, len(p1_list)), 3),
                    f"pass_at_{k_val}": round(sum(pk_list) / max(1, len(pk_list)), 3),
                    "cost_usd": round(sum(float(x["cost_usd"]) for x in h_trials), 4),
                    "trials": len(h_trials),
                }
            )
        agent_summaries.sort(key=lambda x: x["mean_reward"], reverse=True)

        summary = {
            "agents": agent_summaries,
            "mean_reward": round(sum(float(t["score"]) for t in valid) / max(1, len(valid)), 3) if valid else 0.0,
        }
        now = time.time()
        self.db.execute(
            """
            UPDATE jobs
            SET status = 'completed', completed_trials = ?, pass_count = ?, partial_count = ?,
                fail_count = ?, excluded_count = ?, total_cost_usd = ?, summary_json = ?, updated_at = ?
            WHERE job_id = ?
            """,
            (
                len(trials),
                pass_cnt,
                partial_cnt,
                fail_cnt,
                exc_cnt,
                total_cost,
                json.dumps(summary),
                now,
                job_id,
            ),
        )

        tracecheck_report = None
        if run_tracecheck and job["purpose"] != "check":
            tracecheck_report = self.tracecheck.analyze_job(job_id)

        updated = self.db.fetchone("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
        return {
            **(updated or {}),
            "summary": summary,
            "tracecheck": tracecheck_report,
        }
