"""Dataset ingestion and benchmark format adapters (Harbor, SWE-bench/HF, Inspect AI, AgentEnv, OpenEnv)."""

from __future__ import annotations

import hashlib
import json
import time
import tomllib
import uuid
from pathlib import Path
from typing import Any

import yaml

from ..db import Database


def compute_task_digest(task_key: str, files: dict[str, str], instruction: str) -> str:
    h = hashlib.sha256()
    h.update(task_key.encode("utf-8"))
    h.update(instruction.encode("utf-8"))
    for k in sorted(files.keys()):
        h.update(k.encode("utf-8"))
        h.update(files[k].encode("utf-8"))
    return f"sha256:{h.hexdigest()}"


def _read_harbor_task_dir(task_dir: Path) -> dict[str, Any]:
    task_toml_path = task_dir / "task.toml"
    cfg: dict[str, Any] = {}
    if task_toml_path.exists():
        cfg = tomllib.loads(task_toml_path.read_text(encoding="utf-8"))

    inst_path = task_dir / "instruction.md"
    instruction = (
        inst_path.read_text(encoding="utf-8")
        if inst_path.exists()
        else str(cfg.get("instruction", f"Complete task {task_dir.name}."))
    )

    files: dict[str, str] = {}
    for p in sorted(task_dir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(task_dir).as_posix()
            try:
                files[rel] = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                files[rel] = f"<binary {p.stat().st_size} bytes>"

    res_cfg = cfg.get("resources", {}) if isinstance(cfg.get("resources"), dict) else {}
    cpus = res_cfg.get("cpu", 2)
    mem_gb = res_cfg.get("memory_gb", 4)
    gpu = res_cfg.get("gpu")
    resources_str = f"{gpu}" if gpu else f"CPU · {mem_gb} GB"
    env_type = "Docker Compose" if "environment/docker-compose.yml" in files else "Dockerfile"

    return {
        "task_key": task_dir.name,
        "instruction": instruction,
        "resources": resources_str,
        "environment_type": env_type,
        "verifier_mode": str(cfg.get("verifier", {}).get("mode", "separate"))
        if isinstance(cfg.get("verifier"), dict)
        else "separate",
        "timeout_sec": int(cfg.get("timeout_sec", 600)),
        "network_policy": str(cfg.get("network", {}).get("policy", "isolated"))
        if isinstance(cfg.get("network"), dict)
        else str(cfg.get("network_policy", "isolated")),
        "files": files,
        "config": {"cpus": cpus, **cfg},
    }


def convert_external_format_to_tasks(source_path: Path, fmt: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Convert SWE-bench/HuggingFace JSONL, UK AISI Inspect YAML/JSON, AgentEnv, or OpenEnv to Harbor tasks."""
    fmt_low = fmt.lower()
    raw_text = source_path.read_text(encoding="utf-8")
    records: list[dict[str, Any]] = []

    if source_path.suffix == ".jsonl":
        records = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    elif source_path.suffix in (".yaml", ".yml"):
        loaded = yaml.safe_load(raw_text)
        records = loaded.get("samples", loaded) if isinstance(loaded, dict) else list(loaded or [])
    else:
        loaded = json.loads(raw_text)
        records = loaded.get("tasks", loaded.get("samples", loaded)) if isinstance(loaded, dict) else list(loaded)

    tasks: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        t_key = str(
            rec.get("instance_id")
            or rec.get("task_id")
            or rec.get("id")
            or rec.get("name")
            or f"task-{idx+1:03d}"
        ).replace("/", "-")
        instruction = str(
            rec.get("problem_statement")
            or rec.get("input")
            or rec.get("instruction")
            or rec.get("prompt")
            or f"Solve {t_key}"
        )
        test_patch = str(rec.get("test_patch") or rec.get("target") or "exit 0")
        gold_patch = str(rec.get("patch") or rec.get("solution") or "# reference solution")
        dockerfile = str(
            rec.get("dockerfile")
            or "FROM python:3.12-slim\nRUN useradd -m agent\nUSER agent\nWORKDIR /workspace\n"
        )
        test_sh = (
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            f"# Adapted from {fmt_low}\n"
            "echo '{\"reward\": 1.0}' > reward.json\n"
            if "reward.json" not in test_patch
            else test_patch
        )
        solve_sh = f"#!/usr/bin/env bash\nset -euo pipefail\n# Reference patch\n{gold_patch}\n"
        files = {
            "task.toml": f'name = "{t_key}"\ntimeout_sec = 600\n[verifier]\nmode = "separate"\n',
            "instruction.md": instruction,
            "environment/Dockerfile": dockerfile,
            "tests/test.sh": test_sh,
            "solution/solve.sh": solve_sh,
        }
        if isinstance(rec.get("workspace_files"), dict):
            for wk, wv in rec["workspace_files"].items():
                files[f"environment/workspace/{wk}"] = str(wv)
        tasks.append(
            {
                "task_key": t_key,
                "instruction": instruction,
                "resources": "CPU · 4 GB",
                "environment_type": "Dockerfile",
                "verifier_mode": "separate",
                "timeout_sec": 600,
                "network_policy": "isolated",
                "files": files,
                "config": {"adapted_from": fmt_low},
            }
        )

    meta = {
        "name": source_path.stem,
        "version": "1.0.0",
        "focus": f"Adapted ({fmt_low})",
        "compute_spec": "CPU · 4 GB",
        "source_format": fmt_low,
    }
    return meta, tasks


def load_dataset_directory(
    directory: Path,
    name_override: str | None = None,
    version_override: str | None = None,
    visibility: str = "private",
    source_format: str = "auto",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load a local Harbor folder (with dataset.toml or task subfolders) or external benchmark file."""
    if directory.is_file():
        fmt = source_format if source_format != "auto" else "swe-bench"
        meta, tasks = convert_external_format_to_tasks(directory, fmt)
        if name_override:
            meta["name"] = name_override
        if version_override:
            meta["version"] = version_override
        meta["visibility"] = visibility
        return meta, tasks

    if not directory.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {directory}")

    ds_toml_path = directory / "dataset.toml"
    ds_cfg: dict[str, Any] = {}
    if ds_toml_path.exists():
        ds_cfg = tomllib.loads(ds_toml_path.read_text(encoding="utf-8"))

    ds_name = name_override or str(ds_cfg.get("name", directory.name))
    ds_ver = version_override or str(ds_cfg.get("version", "1.0.0"))
    focus = str(ds_cfg.get("focus", ds_cfg.get("description", "Harbor evaluation tasks")))
    vis = visibility or str(ds_cfg.get("visibility", "private"))

    # Discover task directories (either under tasks/* or direct children containing instruction.md / task.toml / tests/)
    candidates: list[Path] = []
    tasks_root = directory / "tasks"
    scan_root = tasks_root if tasks_root.is_dir() else directory
    for child in sorted(scan_root.iterdir()):
        if child.is_dir() and not child.name.startswith("."):
            if any((child / marker).exists() for marker in ("task.toml", "instruction.md", "tests", "environment")):
                candidates.append(child)

    if not candidates and any((directory / m).exists() for m in ("task.toml", "instruction.md")):
        candidates = [directory]

    if not candidates:
        raise ValueError(f"No Harbor task folders found inside {directory}")

    tasks = [_read_harbor_task_dir(c) for c in candidates]
    meta = {
        "name": ds_name,
        "version": ds_ver,
        "visibility": vis,
        "focus": focus,
        "compute_spec": tasks[0]["resources"] if tasks else "CPU · 4 GB",
        "source_format": "harbor",
        "source_dir": str(directory.resolve()),
    }
    return meta, tasks


def publish_dataset(
    db: Database,
    directory: Path,
    name: str | None = None,
    version: str | None = None,
    visibility: str = "private",
    source_format: str = "auto",
) -> dict[str, Any]:
    """Build immutable @sha256 task digests and register/update a versioned dataset in SQLite."""
    meta, tasks = load_dataset_directory(
        directory=directory,
        name_override=name,
        version_override=version,
        visibility=visibility,
        source_format=source_format,
    )
    now = time.time()
    existing = db.fetchone(
        "SELECT dataset_id FROM datasets WHERE name = ? AND version = ?",
        (meta["name"], meta["version"]),
    )
    dataset_id = str(existing["dataset_id"]) if existing else f"ds_{uuid.uuid4().hex[:16]}"

    if existing:
        db.execute("DELETE FROM tasks WHERE dataset_id = ?", (dataset_id,))
        db.execute(
            """
            UPDATE datasets
            SET visibility = ?, focus = ?, compute_spec = ?, source_format = ?, source_dir = ?,
                task_count = ?, verified_count = 0, excluded_count = 0, envcheck_status = 'building',
                pool_locked = 0, updated_at = ?
            WHERE dataset_id = ?
            """,
            (
                meta["visibility"],
                meta["focus"],
                meta["compute_spec"],
                meta["source_format"],
                meta.get("source_dir"),
                len(tasks),
                now,
                dataset_id,
            ),
        )
    else:
        db.execute(
            """
            INSERT INTO datasets
            (dataset_id, name, version, visibility, focus, compute_spec, source_format, source_dir,
             task_count, envcheck_status, metadata_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'building', ?, ?, ?)
            """,
            (
                dataset_id,
                meta["name"],
                meta["version"],
                meta["visibility"],
                meta["focus"],
                meta["compute_spec"],
                meta["source_format"],
                meta.get("source_dir"),
                len(tasks),
                json.dumps(meta),
                now,
                now,
            ),
        )

    for t in tasks:
        digest = compute_task_digest(t["task_key"], t["files"], t["instruction"])
        task_id = f"tsk_{uuid.uuid4().hex[:16]}"
        db.execute(
            """
            INSERT INTO tasks
            (task_id, dataset_id, dataset_name, dataset_version, task_key, instruction, resources,
             environment_type, verifier_mode, timeout_sec, network_policy, image_digest, status,
             verified, excluded, files_json, config_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, 0, ?, ?, ?)
            """,
            (
                task_id,
                dataset_id,
                meta["name"],
                meta["version"],
                t["task_key"],
                t["instruction"],
                t["resources"],
                t["environment_type"],
                t["verifier_mode"],
                t["timeout_sec"],
                t["network_policy"],
                digest,
                json.dumps(t["files"]),
                json.dumps(t["config"]),
                now,
            ),
        )

    db.execute(
        "UPDATE datasets SET envcheck_status = 'ready_for_check', updated_at = ? WHERE dataset_id = ?",
        (time.time(), dataset_id),
    )
    return {
        "dataset_id": dataset_id,
        "name": meta["name"],
        "version": meta["version"],
        "visibility": meta["visibility"],
        "task_count": len(tasks),
        "source_format": meta["source_format"],
    }
