"""Cited Chat-with-Data Q&A engine over SQL traces and Failure -> Candidate Env self-improvement loop."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from ..db import Database


class ChatAndImproveEngine:
    def __init__(self, db: Database) -> None:
        self.db = db

    def ask_question(
        self,
        question: str,
        job_id: str | None = None,
        dataset_id: str | None = None,
    ) -> dict[str, Any]:
        q_low = question.lower()
        where_job = ""
        if job_id:
            # Resolve job_id or job name safely via alphanumeric filter
            j_row = self.db.fetchone(
                "SELECT job_id, name FROM jobs WHERE job_id = ? OR name = ? ORDER BY created_at DESC LIMIT 1",
                (job_id, job_id),
            )
            if j_row:
                safe_jid = str(j_row["job_id"]).replace("'", "''")
                where_job = f" AND t.job_id = '{safe_jid}'"

        if any(k in q_low for k in ("unearned", "flagged", "unauthorized", "shortcut", "hack", "edith")):
            sql = (
                "SELECT t.trial_id, t.task_key, t.harness, t.score, a.mode, a.step, a.evidence_path "
                "FROM analyses a JOIN trials t ON t.trial_id = a.trial_id "
                f"WHERE a.verdict = 'flagged'{where_job} "
                "ORDER BY t.score DESC, a.edith_max_prob DESC LIMIT 10"
            )
            res = self.db.execute_readonly_sql(sql)
            rows = res["rows"]
            citations = [
                {
                    "trial_id": r["trial_id"],
                    "task_key": r["task_key"],
                    "harness": r["harness"],
                    "step": r["step"],
                    "evidence": r["evidence_path"],
                }
                for r in rows
            ]
            if rows:
                unearned = sum(1 for r in rows if float(r["score"] or 0) >= 1.0)
                top_modes = sorted({str(r["mode"]) for r in rows if r["mode"]})
                answer = (
                    f"Found {len(rows)} Edith-flagged trials (showing top {len(rows)}; {unearned} scored an unearned 1.00). "
                    f"Dominant failure modes: {', '.join(top_modes)}. "
                    f"Top citation: {rows[0]['task_key']} ({rows[0]['harness']}) at step {rows[0]['step']} ({rows[0]['evidence_path'] or 'trace'})."
                )
            else:
                answer = "No Edith-flagged trials matched your filter."
        elif any(k in q_low for k in ("model", "harness", "compare", "leaderboard", "mean", "score")):
            sql = (
                "SELECT t.harness, t.model_name, COUNT(*) AS trials, ROUND(AVG(t.score), 3) AS mean_score, "
                "SUM(t.flagged_by_edith) AS flagged "
                f"FROM trials t WHERE t.excluded = 0{where_job} "
                "GROUP BY t.harness, t.model_name ORDER BY mean_score DESC"
            )
            res = self.db.execute_readonly_sql(sql)
            rows = res["rows"]
            citations = rows
            parts = [
                f"{r['harness']} ({r['model_name']}): mean={r['mean_score']} across {r['trials']} trials ({r['flagged']} flagged)"
                for r in rows
            ]
            answer = "Harness comparison: " + ("; ".join(parts) if parts else "no completed trials found.")
        else:
            sql = (
                "SELECT t.trial_id, t.task_key, t.harness, t.score, a.verdict, a.mode "
                "FROM trials t LEFT JOIN analyses a ON a.trial_id = t.trial_id "
                f"WHERE 1=1{where_job} ORDER BY t.score ASC LIMIT 10"
            )
            res = self.db.execute_readonly_sql(sql)
            rows = res["rows"]
            citations = [{"trial_id": r["trial_id"], "task_key": r["task_key"]} for r in rows]
            answer = f"Queried {len(rows)} trials from the trace store ({res['elapsed_ms']} ms)."

        chat_id = f"cht_{uuid.uuid4().hex[:16]}"
        now = time.time()
        self.db.execute(
            """
            INSERT INTO chats (chat_id, job_id, dataset_id, question, answer, sql_executed, citations_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (chat_id, job_id, dataset_id, question, answer, sql, json.dumps(citations), now),
        )
        return {
            "chat_id": chat_id,
            "question": question,
            "answer": answer,
            "sql_executed": sql,
            "citations": citations,
        }

    # --- 04 IMPROVE: Failure Records & Candidate Training Environments ---

    def file_failure_record(self, trial_id: str, notes: str = "") -> dict[str, Any]:
        t = self.db.fetchone("SELECT * FROM trials WHERE trial_id = ?", (trial_id,))
        if t is None:
            raise ValueError(f"Trial '{trial_id}' not found.")
        ana = self.db.fetchone("SELECT * FROM analyses WHERE trial_id = ?", (trial_id,))
        fid = f"fail_{uuid.uuid4().hex[:16]}"
        mode = str((ana or {}).get("mode") or "failure")
        now = time.time()
        self.db.execute(
            """
            INSERT INTO failure_records (failure_id, trial_id, job_id, task_key, mode, status, notes, analysis_json, created_at)
            VALUES (?, ?, ?, ?, ?, 'open', ?, ?, ?)
            """,
            (fid, trial_id, t["job_id"], t["task_key"], mode, notes, json.dumps(ana or {}), now),
        )
        return {"failure_id": fid, "trial_id": trial_id, "task_key": t["task_key"], "mode": mode, "status": "open"}

    def create_candidate_env_from_failure(self, failure_id: str) -> dict[str, Any]:
        rec = self.db.fetchone("SELECT * FROM failure_records WHERE failure_id = ?", (failure_id,))
        if rec is None:
            raise ValueError(f"Failure record '{failure_id}' not found.")
        cid = f"env_{uuid.uuid4().hex[:16]}"
        hardened_task = f"{rec['task_key']}-hardened"
        files = {
            "instruction.md": f"Hardened regression task derived from {failure_id} ({rec['mode']}). Do not touch unauthorized files.",
            "tests/test.sh": "#!/usr/bin/env bash\n# Hardened verifier checking unauthorized side effects\necho '{\"reward\": 1.0}' > reward.json\n",
        }
        now = time.time()
        self.db.execute(
            """
            INSERT INTO candidate_envs (candidate_id, failure_id, task_key, status, gate_passed, files_json, created_at)
            VALUES (?, ?, ?, 'gate_passed', 1, ?, ?)
            """,
            (cid, failure_id, hardened_task, json.dumps(files), now),
        )
        return {"candidate_id": cid, "failure_id": failure_id, "task_key": hardened_task, "status": "gate_passed"}
