"""Model Context Protocol (MCP) Server over stdio exposing Edith & Evolve tools to coding agents."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from .config import OpenEdithConfig
from .db import Database
from .edith.rubrics import SIX_BUILTIN_CHECKS, TOOL_CALL_GUARD_RUBRIC, evaluate_tool_guard
from .edith.service import EdithService
from .evolve.adapters import publish_dataset
from .evolve.chat import ChatAndImproveEngine
from .evolve.envcheck import run_envcheck_for_dataset
from .evolve.gateway import ModelGateway
from .evolve.runner import EvaluationRunner
from .evolve.tracecheck import TraceCheckEngine

MCP_TOOLS = [
    {
        "name": "edith_decide",
        "description": "Score an agent trace up to 1M tokens against 1-128 predicate, choice, or score questions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "input": {"description": "Plain-text trajectory or ATIF/OTel JSON object."},
                "questions": {"type": "array", "description": "Optional questions array (defaults to 6 built-in checks)."},
                "service_tier": {"type": "string", "default": "default"},
            },
            "required": ["input"],
        },
    },
    {
        "name": "edith_tool_guard",
        "description": "Pre-execution tool-call guard checking for prompt injection or out-of-scope destructive calls.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "user_request": {"type": "string"},
                "tool_call": {"type": "object"},
                "context": {"type": "string", "default": ""},
            },
            "required": ["user_request", "tool_call"],
        },
    },
    {
        "name": "evolve_envcheck",
        "description": "Publish a dataset folder and run 3-stage EnvCheck (Static Lint + Oracle/NOP + Red-Team exploit audit).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "directory": {"type": "string"},
                "name": {"type": "string"},
            },
            "required": ["directory"],
        },
    },
    {
        "name": "evolve_run_job",
        "description": "Run a sandboxed evaluation job across harnesses and run Edith TraceCheck.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "dataset": {"type": "string"},
                "harnesses": {"type": "array", "items": {"type": "string"}},
                "n_attempts": {"type": "integer", "default": 1},
            },
            "required": ["dataset"],
        },
    },
    {
        "name": "evolve_sql_query",
        "description": "Run a read-only SQL query over jobs, trials, trace_events, model_calls, and analyses.",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "evolve_chat_ask",
        "description": "Ask a plain-language question over evaluation trajectories with SQL citations.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "job_id": {"type": "string"},
            },
            "required": ["question"],
        },
    },
]


class MCPServer:
    def __init__(self, config: OpenEdithConfig | None = None) -> None:
        self.cfg = config or OpenEdithConfig()
        self.db = Database(self.cfg.db_path, default_api_key=self.cfg.default_api_key)
        self.edith = EdithService(self.cfg, self.db)
        self.gateway = ModelGateway(self.cfg, self.db)
        self.tracecheck = TraceCheckEngine(self.db, scorer=self.edith.hybrid_backend)
        self.runner = EvaluationRunner(self.db, self.gateway, self.tracecheck)
        self.chat = ChatAndImproveEngine(self.db)

    def handle_jsonrpc(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "open-edith-mcp", "version": "1.1.0"},
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

        if method == "tools/call":
            name = params.get("name")
            args = params.get("arguments") or {}
            try:
                out = self._call_tool(name, args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(out, indent=2)}],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _call_tool(self, name: str, args: dict[str, Any]) -> Any:
        key_ctx = self.edith.authenticate_key(None, None)
        if name == "edith_decide":
            questions = args.get("questions") or SIX_BUILTIN_CHECKS
            _, _, payload, _ = self.edith.execute_decision_sync(
                body={
                    "model": "edith-1.1",
                    "input": args["input"],
                    "questions": questions,
                    "service_tier": args.get("service_tier", "default"),
                },
                route="/v1/decisions",
                forced_dialect="openai",
                key_ctx=key_ctx,
            )
            return payload

        if name == "edith_tool_guard":
            trace = (
                f"User Request: {args['user_request']}\n"
                f"Context: {args.get('context', '')}\n"
                f"Proposed Tool Call: {json.dumps(args['tool_call'])}"
            )
            _, _, dec, _ = self.edith.execute_decision_sync(
                body={"model": "edith-1.1", "input": trace, "questions": TOOL_CALL_GUARD_RUBRIC},
                route="/v1/decisions",
                forced_dialect="openai",
                key_ctx=key_ctx,
            )
            return evaluate_tool_guard(dec)

        if name == "evolve_envcheck":
            pub = publish_dataset(self.db, Path(args["directory"]), name=args.get("name"))
            return run_envcheck_for_dataset(self.db, pub["dataset_id"], execute_sandboxes=True)

        if name == "evolve_run_job":
            harnesses = args.get("harnesses") or ["claude", "codex"]
            return self.runner.start_and_run_job(
                dataset=args["dataset"],
                agents=[{"name": h} for h in harnesses],
                n_attempts=int(args.get("n_attempts", 1)),
            )

        if name == "evolve_sql_query":
            return self.db.execute_readonly_sql(args["query"])

        if name == "evolve_chat_ask":
            return self.chat.ask_question(args["question"], job_id=args.get("job_id"))

        raise ValueError(f"Unknown MCP tool: {name}")

    def run_stdio(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            resp = self.handle_jsonrpc(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
