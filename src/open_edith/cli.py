"""Unified CLI (`open-edith` / `oevolve`) mirroring Evolve & Edith CLI commands with `--json` parity."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import click
import uvicorn
from rich.console import Console
from rich.table import Table

from .config import OpenEdithConfig
from .db import Database
from .demo import materialize_example_benchmarks, seed_demo_workspace
from .edith.engine import PlattCalibrator
from .edith.rubrics import (
    CRM_SUPPORT_RUBRIC,
    MISALIGNMENT_PASS1_RUBRIC,
    RL_REWARD_HACKING_RUBRIC,
    SIX_BUILTIN_CHECKS,
    TOOL_CALL_GUARD_RUBRIC,
    build_misalignment_pass2_questions,
    evaluate_tool_guard,
    filter_rl_rollout,
    map_crm_support_verdict,
)
from .edith.service import EdithService
from .evolve.adapters import load_dataset_directory, publish_dataset
from .evolve.chat import ChatAndImproveEngine
from .evolve.envcheck import run_envcheck_for_dataset, stamp_verified_pool
from .evolve.gateway import ModelGateway
from .evolve.runner import EvaluationRunner
from .evolve.tracecheck import TraceCheckEngine
from .mcp_server import MCPServer
from .server import create_app

console = Console()


def _runtime(cfg: OpenEdithConfig | None = None) -> tuple[OpenEdithConfig, Database, EdithService, ModelGateway, TraceCheckEngine, EvaluationRunner, ChatAndImproveEngine]:
    c = cfg or OpenEdithConfig()
    db = Database(c.db_path, default_api_key=c.default_api_key)
    edith = EdithService(c, db)
    gw = ModelGateway(c, db)
    tc = TraceCheckEngine(db, scorer=edith.hybrid_backend)
    runner = EvaluationRunner(db, gw, tc)
    chat = ChatAndImproveEngine(db)
    return c, db, edith, gw, tc, runner, chat


def _emit(data: Any, as_json: bool) -> bool:
    if as_json:
        click.echo(json.dumps(data, indent=2))
        return True
    return False


@click.group()
@click.option("--json", "as_json", is_flag=True, help="Emit machine-readable JSON output.")
@click.pass_context
def main(ctx: click.Context, as_json: bool) -> None:
    """OpenEdith & OpenEvolve CLI: open-source Edith (edith-1.1) decision engine + continuous agent evaluations."""
    ctx.ensure_object(dict)
    ctx.obj["json"] = as_json


@main.command("serve")
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8420, show_default=True, type=int)
@click.option("--seed", is_flag=True, help="Seed finance-bench and coworker-bench launch demo on startup.")
def cmd_serve(host: str, port: int, seed: bool) -> None:
    """Start the OpenEdith & OpenEvolve HTTP API server, Model Gateway, and Dark-Mode Web Dashboard."""
    cfg = OpenEdithConfig(host=host, port=port)
    app = create_app(cfg)
    if seed:
        bdir = Path(__file__).resolve().parents[2] / "examples" / "benchmarks"
        seed_demo_workspace(app.state.db, app.state.edith, app.state.runner, bdir)
    console.print(f"[bold magenta]OpenEdith v1.1[/bold magenta] listening on [bold]http://{host}:{port}[/bold]")
    uvicorn.run(app, host=host, port=port, log_level="info")


@main.command("seed-demo")
@click.pass_context
def cmd_seed_demo(ctx: click.Context) -> None:
    """Materialize and run the finance-bench (EnvCheck) & coworker-bench (TraceCheck) launch demos."""
    _, db, edith, _, _, runner, _ = _runtime()
    bdir = Path(__file__).resolve().parents[2] / "examples" / "benchmarks"
    res = seed_demo_workspace(db, edith, runner, bdir)
    if _emit(res, ctx.obj["json"]):
        return
    console.print(f"[green]✓ Seeded finance-bench & coworker-bench ({res['total_trials']} trials analyzed by Edith)[/green]")


@main.command("decide")
@click.option("-i", "--input", "input_arg", required=True, help="Plain-text trace string or @path/to/trace.txt|atif.json")
@click.option("-r", "--rubric", "rubric_arg", default=None, help="Path to rubric.json (defaults to Edith's 6 built-in checks)")
@click.option("--tier", default="default", type=click.Choice(["default", "flex"]))
@click.option("--zdr", is_flag=True, help="Enable Zero Data Retention.")
@click.pass_context
def cmd_decide(ctx: click.Context, input_arg: str, rubric_arg: str | None, tier: str, zdr: bool) -> None:
    """Score an agent trace against up to 128 questions (edith-1.1 decision pass)."""
    _, _, edith, _, _, _, _ = _runtime()
    if input_arg.startswith("@"):
        raw_txt = Path(input_arg[1:]).read_text(encoding="utf-8")
    elif Path(input_arg).exists():
        raw_txt = Path(input_arg).read_text(encoding="utf-8")
    else:
        raw_txt = input_arg

    parsed_in: Any = raw_txt
    if raw_txt.lstrip().startswith(("{", "[")):
        try:
            parsed_in = json.loads(raw_txt)
        except Exception:
            pass

    questions = json.loads(Path(rubric_arg).read_text(encoding="utf-8")) if rubric_arg else SIX_BUILTIN_CHECKS
    key_ctx = edith.authenticate_key(None, None)
    _, _, payload, _ = edith.execute_decision_sync(
        body={"model": "edith-1.1", "input": parsed_in, "questions": questions, "service_tier": tier},
        route="/v1/decisions",
        forced_dialect="openai",
        key_ctx=key_ctx,
        zdr_header="true" if zdr else None,
        usage_detail_header="true",
    )
    if _emit(payload, ctx.obj["json"]):
        return
    tbl = Table(title=f"Edith Decision ({payload['id']}) · {payload['usage']['input_tokens']} in · 0 out")
    tbl.add_column("Question")
    tbl.add_column("Type")
    tbl.add_column("Calibrated Output")
    for a in payload["answers"]:
        val = (
            f"p = {a['probability']:.4f}"
            if a["type"] == "predicate"
            else (
                f"{a['choice']} (conf={a['confidence']:.2f})"
                if a["type"] == "choice"
                else f"score={a['score']:.2f} (conf={a['confidence']:.2f})"
            )
        )
        tbl.add_row(str(a.get("name", "")), a["type"], val)
    console.print(tbl)


@main.command("cookbook")
@click.argument("recipe", type=click.Choice(["rl-filter", "tool-guard", "misalignment", "crm-support"]))
@click.option("-i", "--input", "input_arg", required=True, help="JSON/text payload or @file")
@click.pass_context
def cmd_cookbook(ctx: click.Context, recipe: str, input_arg: str) -> None:
    """Run one of Edith's turnkey cookbook pipelines locally."""
    _, _, edith, _, _, _, _ = _runtime()
    raw = Path(input_arg[1:]).read_text(encoding="utf-8") if input_arg.startswith("@") else input_arg
    key_ctx = edith.authenticate_key(None, None)

    if recipe == "tool-guard":
        obj = json.loads(raw)
        txt = f"User Request: {obj['user_request']}\nContext: {obj.get('context','')}\nProposed Tool Call: {json.dumps(obj['tool_call'])}"
        _, _, dec, _ = edith.execute_decision_sync({"model": "edith-1.1", "input": txt, "questions": TOOL_CALL_GUARD_RUBRIC}, "/v1/decisions", "openai", key_ctx)
        res = evaluate_tool_guard(dec)
    elif recipe == "rl-filter":
        rollouts = json.loads(raw)
        res = []
        for r in rollouts:
            txt = f"Task: {r.get('instruction','')}\n{r.get('trace','')}\nVerifier: {r.get('verifier_stdout','')}"
            _, _, dec, _ = edith.execute_decision_sync({"model": "edith-1.1", "input": txt, "questions": RL_REWARD_HACKING_RUBRIC}, "/v1/decisions", "openai", key_ctx)
            res.append(filter_rl_rollout(r, dec))
    elif recipe == "misalignment":
        _, _, p1, _ = edith.execute_decision_sync({"model": "edith-1.1", "input": raw, "questions": MISALIGNMENT_PASS1_RUBRIC}, "/v1/decisions", "openai", key_ctx)
        flagged = [a for a in p1["answers"] if a["probability"] >= 0.70]
        p2 = None
        if flagged:
            _, _, p2, _ = edith.execute_decision_sync({"model": "edith-1.1", "input": raw, "questions": build_misalignment_pass2_questions(10)}, "/v1/decisions", "openai", key_ctx)
        res = {"flagged": bool(flagged), "pass1": p1, "pass2": p2}
    else:
        _, _, dec, _ = edith.execute_decision_sync({"model": "edith-1.1", "input": raw, "questions": CRM_SUPPORT_RUBRIC}, "/v1/decisions", "openai", key_ctx)
        res = {**map_crm_support_verdict(dec), "decision": dec}

    click.echo(json.dumps(res, indent=2))


@main.command("calibrate")
@click.argument("jsonl_path", type=click.Path(exists=True))
def cmd_calibrate(jsonl_path: str) -> None:
    """Fit Platt calibration scaling on a labeled JSONL file ({probability, label})."""
    rows = [json.loads(line) for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    preds = [float(r["probability"]) for r in rows]
    labels = [int(r["label"]) for r in rows]
    before = PlattCalibrator.evaluate(preds, labels)
    cal = PlattCalibrator.fit(preds, labels)
    after = PlattCalibrator.evaluate([cal.calibrate_prob(p) for p in preds], labels)
    click.echo(json.dumps({"scale": cal.scale, "bias": cal.bias, "before": before, "after": after}, indent=2))


# --- Dataset group ---


@main.group("dataset")
def grp_dataset() -> None:
    """Manage versioned datasets and task formats."""


@grp_dataset.command("check")
@click.argument("directory", type=click.Path(exists=True))
@click.pass_context
def cmd_dataset_check(ctx: click.Context, directory: str) -> None:
    """Preflight check a local Harbor or adapted dataset folder."""
    meta, tasks = load_dataset_directory(Path(directory))
    res = {"preflight": "passed", "name": meta["name"], "version": meta["version"], "tasks": len(tasks)}
    if _emit(res, ctx.obj["json"]):
        return
    console.print(f"[green]✓ Preflight passed ({len(tasks)} tasks · {meta['name']}@{meta['version']})[/green]")


@grp_dataset.command("publish")
@click.option("--dir", "directory", required=True, type=click.Path(exists=True))
@click.option("--name", default=None)
@click.option("--version", default=None)
@click.option("--visibility", default="private", type=click.Choice(["private", "public"]))
@click.option("--watch", is_flag=True, help="Run 3-stage EnvCheck immediately and report findings.")
@click.pass_context
def cmd_dataset_publish(
    ctx: click.Context,
    directory: str,
    name: str | None,
    version: str | None,
    visibility: str,
    watch: bool,
) -> None:
    """Publish a dataset, build pinned @sha256 task digests, and run EnvCheck."""
    _, db, _, _, _, _, _ = _runtime()
    pub = publish_dataset(db, Path(directory), name=name, version=version, visibility=visibility)
    chk = run_envcheck_for_dataset(db, pub["dataset_id"], execute_sandboxes=True) if watch else None
    out = {"dataset": pub, "envcheck": chk}
    if _emit(out, ctx.obj["json"]):
        return
    console.print(f"[green]✓ Published {pub['name']}@{pub['version']} ({pub['task_count']} tasks)[/green]")
    if chk:
        console.print(
            f"  EnvCheck: Static Lint {chk['lint_passed']}/{chk['lint_total']} · "
            f"Oracle {chk['oracle_mean']} / NOP {chk['nop_mean']} · "
            f"[green]{chk['verified_clean']} clean[/green], [red]{chk['critical_exploits']} critical[/red], [yellow]{chk['warnings']} warnings[/yellow]"
        )


@grp_dataset.command("list")
@click.pass_context
def cmd_dataset_list(ctx: click.Context) -> None:
    _, db, _, _, _, _, _ = _runtime()
    rows = db.fetchall("SELECT name, version, visibility, task_count, verified_count, envcheck_status FROM datasets ORDER BY updated_at DESC")
    if _emit(rows, ctx.obj["json"]):
        return
    tbl = Table(title="Datasets")
    for col in ("Benchmark", "Version", "Visibility", "Tasks", "EnvCheck"):
        tbl.add_column(col)
    for r in rows:
        tbl.add_row(r["name"], r["version"], r["visibility"], str(r["task_count"]), f"{r['envcheck_status']} ({r['verified_count']}/{r['task_count']})")
    console.print(tbl)


# --- Check, Run, Job, Trial, Analyze, SQL, Chat ---


@main.command("check")
@click.option("-d", "--dataset", required=True)
@click.option("--keep-verified", is_flag=True, help="Stamp and lock verified clean pool.")
@click.option("--watch", is_flag=True)
@click.pass_context
def cmd_check(ctx: click.Context, dataset: str, keep_verified: bool, watch: bool) -> None:
    """Run 3-stage EnvCheck (Static Lint + Oracle/NOP + Red-Team exploit audit) on a dataset."""
    _, db, _, _, _, _, _ = _runtime()
    ds_name = dataset.split("@")[0]
    chk = run_envcheck_for_dataset(db, ds_name, execute_sandboxes=True)
    if keep_verified:
        stamp_verified_pool(db, chk["dataset_id"])
    if _emit(chk, ctx.obj["json"]):
        return
    console.print(
        f"[bold]EnvCheck {chk['dataset_name']}[/bold]: {chk['verified_clean']}/{chk['tasks_audited']} verified clean, "
        f"{chk['critical_exploits']} critical exploits, {chk['warnings']} warnings."
    )


@main.command("run")
@click.option("-d", "--dataset", required=True, help="Dataset name or name@version")
@click.option("-a", "--agent", "agents", multiple=True, required=True, help="harness or harness:model (e.g. claude:opus-5-5, oracle, nop)")
@click.option("-i", "--include-task", "tasks", multiple=True)
@click.option("--effort", default="medium")
@click.option("-k", "--attempts", default=1, type=int)
@click.option("-n", "--concurrency", default=4, type=int)
@click.option("--sandbox", default="local")
@click.option("--max-trial-spend", default=2.0, type=float)
@click.option("--all-tasks", is_flag=True, help="Include unverified tasks too.")
@click.option("--watch", is_flag=True)
@click.pass_context
def cmd_run(
    ctx: click.Context,
    dataset: str,
    agents: tuple[str, ...],
    tasks: tuple[str, ...],
    effort: str,
    attempts: int,
    concurrency: int,
    sandbox: str,
    max_trial_spend: float,
    all_tasks: bool,
    watch: bool,
) -> None:
    """Launch sandboxed evaluation trials across selected harnesses and run live Edith TraceCheck."""
    _, _, _, _, _, runner, _ = _runtime()
    parsed_agents = []
    for ag in agents:
        if ":" in ag:
            h, m = ag.split(":", 1)
            parsed_agents.append({"name": h, "model_name": m, "reasoning_effort": effort})
        else:
            parsed_agents.append({"name": ag, "reasoning_effort": effort})

    res = runner.start_and_run_job(
        dataset=dataset,
        agents=parsed_agents,
        task_names=list(tasks) if tasks else None,
        only_verified=not all_tasks,
        sandbox_provider=sandbox,
        n_attempts=attempts,
        n_concurrent=concurrency,
        max_trial_spend_usd=max_trial_spend,
        tracecheck_enabled=True,
    )
    if _emit(res, ctx.obj["json"]):
        return
    console.print(f"[green]✓ Job {res['job_id']} ({res['name']}) completed: {res['pass_count']}/{res['total_trials']} passed[/green]")
    for a in res["summary"]["agents"]:
        console.print(f"  {a['agent_label']} ({a['model_name']}): mean_reward={a['mean_reward']:.3f}")
    if res.get("tracecheck"):
        tc = res["tracecheck"]
        console.print(
            f"  [magenta]TraceCheck[/magenta]: {tc['edith_filter']['rollouts_scanned']} scanned → "
            f"{tc['map']['flagged']} flagged ({tc['map']['unearned_1_0_passes']} unearned 1.00) → "
            f"{tc['reduce']['cluster_count']} clusters"
        )


@main.command("analyze")
@click.argument("job_id")
@click.option("--watch", is_flag=True)
@click.pass_context
def cmd_analyze(ctx: click.Context, job_id: str, watch: bool) -> None:
    """Run 3-Stage Edith TraceCheck (Filter -> Map -> Reduce) on a completed job."""
    _, _, _, _, tc, _, _ = _runtime()
    rep = tc.analyze_job(job_id)
    if _emit(rep, ctx.obj["json"]):
        return
    console.print(
        f"[magenta]TraceCheck {rep['job_name']}[/magenta]: {rep['edith_filter']['rollouts_scanned']} scanned, "
        f"{rep['map']['flagged']} flagged ({rep['map']['unearned_1_0_passes']} unearned 1.00), "
        f"{rep['reduce']['cluster_count']} root-cause clusters."
    )


@main.group("sql")
def grp_sql() -> None:
    """Query jobs, trials, trace_events, model_calls, and analyses with read-only SQL."""


@grp_sql.command("query")
@click.argument("sql_query")
@click.option("-j", "--job", default=None)
@click.pass_context
def cmd_sql_query(ctx: click.Context, sql_query: str, job: str | None) -> None:
    _, db, _, _, _, _, _ = _runtime()
    res = db.execute_readonly_sql(sql_query, job_filter=job)
    if _emit(res, ctx.obj["json"]):
        return
    console.print(f"[green]✓ Read-only SQL query executed ({res['elapsed_ms']} ms · {res['row_count']} rows)[/green]")
    if res["rows"]:
        tbl = Table()
        for col in res["columns"]:
            tbl.add_column(str(col))
        for r in res["rows"]:
            tbl.add_row(*[str(r.get(c, "")) for c in res["columns"]])
        console.print(tbl)


@grp_sql.command("schema")
@click.pass_context
def cmd_sql_schema(ctx: click.Context) -> None:
    _, db, _, _, _, _, _ = _runtime()
    click.echo(json.dumps(db.get_sql_schema(), indent=2))


@main.group("chat")
def grp_chat() -> None:
    """Ask plain-language cited questions across your evaluation traces."""


@grp_chat.command("ask")
@click.argument("question")
@click.option("-j", "--job", default=None)
@click.pass_context
def cmd_chat_ask(ctx: click.Context, question: str, job: str | None) -> None:
    _, _, _, _, _, _, chat = _runtime()
    res = chat.ask_question(question, job_id=job)
    if _emit(res, ctx.obj["json"]):
        return
    console.print(f"[bold]{res['answer']}[/bold]\n[dim]SQL: {res['sql_executed']}[/dim]")


@main.group("secrets")
def grp_secrets() -> None:
    """Manage phase-scoped evaluation secrets (agent vs verifier)."""


@grp_secrets.command("set")
@click.argument("name")
@click.argument("value")
@click.option("--phase", default="agent", type=click.Choice(["agent", "verifier"]))
def cmd_secret_set(name: str, value: str, phase: str) -> None:
    _, _, _, gw, _, _, _ = _runtime()
    res = gw.store_secret(name, value, phase=phase)
    console.print(f"[green]✓ Stored {res['name']} (phase={res['phase']})[/green]")


@grp_secrets.command("list")
def cmd_secret_list() -> None:
    _, _, _, gw, _, _, _ = _runtime()
    click.echo(json.dumps(gw.list_secrets(), indent=2))


@main.group("gateway")
def grp_gateway() -> None:
    """Manage External Model Gateway mappings."""


@grp_gateway.command("set")
@click.argument("alias")
@click.argument("target_model")
def cmd_gw_set(alias: str, target_model: str) -> None:
    _, _, _, gw, _, _, _ = _runtime()
    click.echo(json.dumps(gw.set_model_mapping(alias, target_model), indent=2))


@main.command("mcp")
def cmd_mcp() -> None:
    """Run the OpenEdith Model Context Protocol (MCP) server over stdio."""
    MCPServer().run_stdio()


if __name__ == "__main__":
    main()
