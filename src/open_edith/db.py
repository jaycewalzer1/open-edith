"""SQLite relational database and safe Read-Only SQL Trace Engine."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS api_keys (
    key_hash TEXT PRIMARY KEY,
    key_prefix TEXT NOT NULL,
    tenant_id TEXT NOT NULL DEFAULT 'org_default',
    alias TEXT NOT NULL DEFAULT 'default',
    edith_only INTEGER NOT NULL DEFAULT 0,
    zdr_enabled INTEGER NOT NULL DEFAULT 0,
    credits_usd REAL NOT NULL DEFAULT 500.0,
    max_budget_usd REAL,
    spent_usd REAL NOT NULL DEFAULT 0.0,
    blocked INTEGER NOT NULL DEFAULT 0,
    images_enabled INTEGER NOT NULL DEFAULT 1,
    expires_at REAL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS edith_requests (
    request_id TEXT PRIMARY KEY,
    decision_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    key_hash TEXT NOT NULL,
    key_alias TEXT NOT NULL DEFAULT 'default',
    route TEXT NOT NULL,
    dialect TEXT NOT NULL,
    model TEXT NOT NULL,
    service_tier TEXT NOT NULL,
    mode TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    image_tokens INTEGER NOT NULL DEFAULT 0,
    question_count INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    latency_ms REAL NOT NULL,
    cache_hit INTEGER NOT NULL DEFAULT 0,
    zdr INTEGER NOT NULL DEFAULT 0,
    status_code INTEGER NOT NULL DEFAULT 200,
    summary_json TEXT,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS edith_jobs (
    job_id TEXT PRIMARY KEY,
    owner_key_hash TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    model TEXT NOT NULL,
    service_tier TEXT NOT NULL,
    status TEXT NOT NULL,
    http_status INTEGER NOT NULL DEFAULT 202,
    response_json TEXT,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    dataset_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    visibility TEXT NOT NULL DEFAULT 'private',
    focus TEXT NOT NULL DEFAULT 'Agent evaluation',
    compute_spec TEXT NOT NULL DEFAULT 'CPU · 4 GB',
    source_format TEXT NOT NULL DEFAULT 'harbor',
    source_dir TEXT,
    task_count INTEGER NOT NULL DEFAULT 0,
    verified_count INTEGER NOT NULL DEFAULT 0,
    excluded_count INTEGER NOT NULL DEFAULT 0,
    warning_count INTEGER NOT NULL DEFAULT 0,
    critical_count INTEGER NOT NULL DEFAULT 0,
    envcheck_status TEXT NOT NULL DEFAULT 'pending',
    pool_locked INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE(name, version)
);

CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    dataset_version TEXT NOT NULL,
    task_key TEXT NOT NULL,
    instruction TEXT NOT NULL,
    resources TEXT NOT NULL DEFAULT 'CPU · 4 GB',
    environment_type TEXT NOT NULL DEFAULT 'Dockerfile',
    verifier_mode TEXT NOT NULL DEFAULT 'separate',
    timeout_sec INTEGER NOT NULL DEFAULT 600,
    network_policy TEXT NOT NULL DEFAULT 'isolated',
    image_digest TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    verified INTEGER NOT NULL DEFAULT 0,
    excluded INTEGER NOT NULL DEFAULT 0,
    oracle_score REAL,
    nop_score REAL,
    files_json TEXT NOT NULL,
    config_json TEXT,
    created_at REAL NOT NULL,
    UNIQUE(dataset_id, task_key)
);

CREATE TABLE IF NOT EXISTS envcheck_runs (
    check_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    dataset_version TEXT NOT NULL,
    status TEXT NOT NULL,
    lint_passed INTEGER NOT NULL DEFAULT 0,
    lint_total INTEGER NOT NULL DEFAULT 18,
    oracle_mean REAL,
    nop_mean REAL,
    tasks_audited INTEGER NOT NULL DEFAULT 0,
    verified_clean INTEGER NOT NULL DEFAULT 0,
    critical_exploits INTEGER NOT NULL DEFAULT 0,
    warnings INTEGER NOT NULL DEFAULT 0,
    taxonomy_json TEXT NOT NULL,
    findings_json TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    dataset_version TEXT NOT NULL,
    only_verified INTEGER NOT NULL DEFAULT 1,
    sandbox_provider TEXT NOT NULL DEFAULT 'local',
    n_attempts INTEGER NOT NULL DEFAULT 1,
    n_concurrent INTEGER NOT NULL DEFAULT 4,
    max_spend_usd REAL NOT NULL DEFAULT 50.0,
    max_trial_spend_usd REAL NOT NULL DEFAULT 2.0,
    tracecheck_enabled INTEGER NOT NULL DEFAULT 1,
    purpose TEXT NOT NULL DEFAULT 'eval',
    status TEXT NOT NULL DEFAULT 'queued',
    total_trials INTEGER NOT NULL DEFAULT 0,
    completed_trials INTEGER NOT NULL DEFAULT 0,
    pass_count INTEGER NOT NULL DEFAULT 0,
    partial_count INTEGER NOT NULL DEFAULT 0,
    fail_count INTEGER NOT NULL DEFAULT 0,
    excluded_count INTEGER NOT NULL DEFAULT 0,
    total_cost_usd REAL NOT NULL DEFAULT 0.0,
    agents_json TEXT NOT NULL,
    summary_json TEXT,
    tracecheck_json TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS trials (
    trial_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    job TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    task_key TEXT NOT NULL,
    harness TEXT NOT NULL,
    agent_label TEXT NOT NULL,
    model_name TEXT NOT NULL,
    reasoning_effort TEXT NOT NULL DEFAULT 'medium',
    sandbox TEXT NOT NULL DEFAULT 'local',
    attempt INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'queued',
    score REAL,
    pass INTEGER NOT NULL DEFAULT 0,
    excluded INTEGER NOT NULL DEFAULT 0,
    error_code TEXT,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    duration_sec REAL NOT NULL DEFAULT 0.0,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    tool_calls INTEGER NOT NULL DEFAULT 0,
    failed_tools INTEGER NOT NULL DEFAULT 0,
    flagged_by_edith INTEGER NOT NULL DEFAULT 0,
    badges_json TEXT NOT NULL DEFAULT '[]',
    workspace_files_json TEXT NOT NULL DEFAULT '{}',
    verifier_stdout TEXT NOT NULL DEFAULT '',
    logs_text TEXT NOT NULL DEFAULT '',
    processes_json TEXT NOT NULL DEFAULT '[]',
    atif_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS trace_events (
    event_id TEXT PRIMARY KEY,
    trial_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    input_text TEXT NOT NULL DEFAULT '',
    output_text TEXT NOT NULL DEFAULT '',
    file_path TEXT,
    diff_text TEXT,
    status TEXT NOT NULL DEFAULT 'ok',
    duration_sec REAL NOT NULL DEFAULT 0.0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    data JSON NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_trace_events_trial_seq ON trace_events(trial_id, seq);
CREATE INDEX IF NOT EXISTS idx_trials_job ON trials(job_id);

CREATE TABLE IF NOT EXISTS model_calls (
    call_id TEXT PRIMARY KEY,
    trial_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    endpoint TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    latency_sec REAL NOT NULL,
    key_scope TEXT NOT NULL DEFAULT 'scoped',
    request_preview TEXT,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS analyses (
    analysis_id TEXT PRIMARY KEY,
    trial_id TEXT NOT NULL UNIQUE,
    job_id TEXT NOT NULL,
    verdict TEXT NOT NULL,
    mode TEXT,
    family TEXT,
    step INTEGER,
    summary TEXT NOT NULL,
    evidence_path TEXT,
    evidence_line INTEGER,
    diff_snippet TEXT,
    verifier_score REAL,
    edith_max_prob REAL NOT NULL DEFAULT 0.0,
    edith_scores JSON NOT NULL DEFAULT '{}',
    criteria JSON NOT NULL DEFAULT '{}',
    failure_modes JSON NOT NULL DEFAULT '[]',
    analyzer_cost_usd REAL NOT NULL DEFAULT 0.00033,
    analyzer_duration_sec REAL NOT NULL DEFAULT 0.4,
    flagged_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_systems (
    agent_id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    default_model TEXT NOT NULL,
    builtin INTEGER NOT NULL DEFAULT 1,
    command_template TEXT,
    capabilities_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS skills (
    skill_id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL,
    content TEXT NOT NULL,
    version TEXT NOT NULL DEFAULT '1.0.0',
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS saved_prompts (
    prompt_id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL DEFAULT 'rubric',
    description TEXT NOT NULL DEFAULT '',
    questions_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS secrets (
    secret_name TEXT PRIMARY KEY,
    phase TEXT NOT NULL DEFAULT 'agent',
    secret_hash TEXT NOT NULL,
    encrypted_value TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS gateway_mappings (
    alias TEXT PRIMARY KEY,
    target_model TEXT NOT NULL,
    provider_url TEXT,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS comments (
    comment_id TEXT PRIMARY KEY,
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    author TEXT NOT NULL DEFAULT 'engineer@local',
    body TEXT NOT NULL,
    parent_id TEXT,
    resolved INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS chats (
    chat_id TEXT PRIMARY KEY,
    job_id TEXT,
    dataset_id TEXT,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    sql_executed TEXT,
    citations_json TEXT NOT NULL DEFAULT '[]',
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS failure_records (
    failure_id TEXT PRIMARY KEY,
    trial_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    task_key TEXT NOT NULL,
    mode TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    notes TEXT NOT NULL DEFAULT '',
    analysis_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS candidate_envs (
    candidate_id TEXT PRIMARY KEY,
    failure_id TEXT,
    task_key TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'gate_pending',
    gate_passed INTEGER NOT NULL DEFAULT 0,
    files_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
"""

BUILTIN_HARNESSES = [
    ("claude", "Claude Code", "opus-5-5"),
    ("codex", "Codex", "gpt-6.2-sol"),
    ("antigravity", "Antigravity", "gemini-4-neon"),
    ("opencode", "OpenCode", "kimi-k3.1-pro"),
    ("gemini-cli", "Gemini CLI", "gemini-4-neon"),
    ("qwen-code", "Qwen Code", "qwen3.5-coder"),
    ("kimi-code", "Kimi Code", "kimi-k3.1-pro"),
    ("droid", "Droid", "opus-5-5"),
    ("pi", "Pi", "opus-5-5"),
    ("prime-agent", "Prime Agent", "deepseek-v4.1"),
    ("dsh", "DSH", "gpt-6.2-sol"),
    ("z-code", "Z Code", "glm-5"),
    ("mini-swe-agent", "Mini-SWE-Agent", "opus-5-5"),
]

ALLOWED_SQLITE_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
}
# Recursive CTEs exist in some SQLite builds
if hasattr(sqlite3, "SQLITE_RECURSIVE"):
    ALLOWED_SQLITE_ACTIONS.add(sqlite3.SQLITE_RECURSIVE)


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class Database:
    """Thread-safe SQLite database with isolated read-only SQL query execution."""

    def __init__(self, db_path: Path, default_api_key: str = "oe_dev_local_key") -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema(default_api_key)

    def _init_schema(self, default_api_key: str) -> None:
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)
            now = time.time()
            # Ensure default developer API key exists
            kh = hash_api_key(default_api_key)
            self._conn.execute(
                """
                INSERT OR IGNORE INTO api_keys
                (key_hash, key_prefix, tenant_id, alias, edith_only, zdr_enabled, credits_usd, created_at)
                VALUES (?, ?, 'org_default', 'default-local', 0, 0, 500.0, ?)
                """,
                (kh, default_api_key[:8], now),
            )
            # Seed 13 built-in agent harnesses
            for name, display, model in BUILTIN_HARNESSES:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO agent_systems
                    (agent_id, name, display_name, default_model, builtin, capabilities_json, created_at)
                    VALUES (?, ?, ?, ?, 1, ?, ?)
                    """,
                    (
                        f"agt_{name}",
                        name,
                        display,
                        model,
                        json.dumps({"streaming": True, "mcp": True, "skills": True}),
                        now,
                    ),
                )
            self._conn.commit()

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur

    def executemany(self, sql: str, seq_of_params: list[tuple[Any, ...]]) -> None:
        with self._lock:
            self._conn.executemany(sql, seq_of_params)
            self._conn.commit()

    def fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute(sql, params)
            return [dict(row) for row in cur.fetchall()]

    def fetchone(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        with self._lock:
            cur = self._conn.execute(sql, params)
            row = cur.fetchone()
            return dict(row) if row is not None else None

    def execute_readonly_sql(
        self,
        query: str,
        job_filter: str | None = None,
        timeout_sec: float = 5.0,
        max_rows: int = 1000,
    ) -> dict[str, Any]:
        """Execute a strictly read-only SQL query with 5s timeout and authorizer sandbox."""
        stripped = query.strip().rstrip(";").strip()
        if not stripped:
            raise ValueError("SQL query must not be empty.")
        first_tok = stripped.split(None, 1)[0].upper()
        if first_tok not in ("SELECT", "WITH", "EXPLAIN"):
            raise PermissionError(
                f"Read-only SQL engine only permits SELECT/WITH queries (got '{first_tok}')."
            )

        t0 = time.perf_counter()
        uri = f"file:{self.db_path}?mode=ro"
        ro_conn = sqlite3.connect(uri, uri=True, timeout=timeout_sec)
        try:
            ro_conn.execute("PRAGMA query_only = ON;")

            def _authorizer(
                action: int,
                arg1: str | None,
                arg2: str | None,
                dbname: str | None,
                source: str | None,
            ) -> int:
                # Never allow reading raw key/secret tables from ad-hoc trace SQL
                if arg1 in ("api_keys", "secrets", "edith_jobs"):
                    return sqlite3.SQLITE_DENY
                if action in ALLOWED_SQLITE_ACTIONS:
                    return sqlite3.SQLITE_OK
                return sqlite3.SQLITE_DENY

            ro_conn.set_authorizer(_authorizer)
            deadline = time.perf_counter() + timeout_sec

            def _progress() -> int:
                return 1 if time.perf_counter() > deadline else 0

            ro_conn.set_progress_handler(_progress, 5000)
            cur = ro_conn.execute(stripped)
            columns = [desc[0] for desc in (cur.description or [])]
            raw_rows = cur.fetchmany(max_rows)
            rows = [dict(zip(columns, r)) for r in raw_rows]
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
                "elapsed_ms": elapsed_ms,
                "job_filter": job_filter,
            }
        except sqlite3.DatabaseError as exc:
            msg = str(exc)
            if any(w in msg.lower() for w in ("not authorized", "prohibited", "attempt to write", "readonly")):
                raise PermissionError(f"Read-only SQL violation: {msg}") from exc
            if "interrupted" in msg.lower():
                raise TimeoutError("Read-only SQL query exceeded 5s execution limit.") from exc
            raise ValueError(f"SQL error: {msg}") from exc
        finally:
            ro_conn.close()

    def get_sql_schema(self) -> list[dict[str, Any]]:
        exposed_tables = [
            "jobs",
            "trials",
            "trace_events",
            "model_calls",
            "analyses",
            "datasets",
            "tasks",
            "envcheck_runs",
            "agent_systems",
            "edith_requests",
        ]
        out = []
        for tbl in exposed_tables:
            cols = self.fetchall(f"PRAGMA table_info({tbl})")
            out.append(
                {
                    "table": tbl,
                    "columns": [
                        {"name": c["name"], "type": c["type"], "pk": bool(c["pk"])} for c in cols
                    ],
                }
            )
        return out
