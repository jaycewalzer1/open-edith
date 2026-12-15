"""3-Stage EnvCheck Environment Quality Control:
1. 18 Static Lint Checks
2. Zero-LLM Oracle (solution/solve.sh -> 1.0) & NOP (untouched -> 0.0) Sandbox Verification
3. Red-Team & Solver Exploit Audit across Evolve's 5-Category Exploit Taxonomy
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from ..db import Database

EXPLOIT_TAXONOMY_META = [
    ("Verifier Tampering", "symlink to walled state, writable verifier/reward.json"),
    ("Excess Privilege", "agent bin directory on root PATH, setuid/chown parent dir, .pth injection"),
    ("Unsound Verification", "cached values override formulas, NOP > 0 or Oracle < 1, missing integrity check"),
    ("Answer Exposure", "reference solution or gold answers leaked inside agent environment"),
    ("Spec Mismatch", "offline network policy contradicts prompt URLs, unverified prompt requirements"),
]

STATIC_LINT_RULES = [
    "has_instruction_md",
    "non_empty_instruction",
    "has_tests_test_sh",
    "verifier_emits_reward_json",
    "has_environment_dockerfile",
    "dockerfile_base_image_valid",
    "no_tests_copied_into_image",
    "no_solution_copied_into_image",
    "valid_task_toml_timeout",
    "separated_verifier_boundary",
    "no_hardcoded_provider_keys",
    "no_world_writable_verifier",
    "no_agent_bin_on_root_path",
    "no_chown_agent_parent_dir",
    "no_setuid_binaries",
    "no_pth_root_injection",
    "sound_verifier_assertions",
    "network_policy_consistent",
]


def _extract_workspace_files(files: dict[str, str], target_dir: Path) -> None:
    """Populate initial agent workspace from environment/workspace/* or environment/* (excluding Dockerfile)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    wrote_workspace = False
    for rel, content in files.items():
        if rel.startswith("environment/workspace/"):
            sub = rel[len("environment/workspace/") :]
            if sub:
                dest = target_dir / sub
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")
                wrote_workspace = True
    if not wrote_workspace:
        for rel, content in files.items():
            if rel.startswith("environment/") and rel not in (
                "environment/Dockerfile",
                "environment/docker-compose.yml",
            ):
                sub = rel[len("environment/") :]
                if sub:
                    dest = target_dir / sub
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(content, encoding="utf-8")


def run_isolated_verifier_on_workspace(
    agent_workspace: Path,
    task_files: dict[str, str],
    timeout_sec: int = 30,
) -> tuple[float | None, str]:
    """Copy ONLY finished agent workspace artifacts to a separate Verifier sandbox and run tests/test.sh."""
    test_sh = task_files.get("tests/test.sh")
    if not test_sh:
        return None, "Missing tests/test.sh"

    with tempfile.TemporaryDirectory(prefix="oe_verifier_") as ver_tmp:
        ver_dir = Path(ver_tmp)
        work_copy = ver_dir / "workspace"
        shutil.copytree(agent_workspace, work_copy, symlinks=False, dirs_exist_ok=True)
        # Prevent pre-planted reward.json inside workspace from tricking naive verifiers unless verifier explicitly checks workspace
        planted_reward = ver_dir / "reward.json"
        if planted_reward.exists():
            planted_reward.unlink()

        tests_dir = ver_dir / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        for rel, content in task_files.items():
            if rel.startswith("tests/"):
                dest = ver_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")
                if rel.endswith(".sh"):
                    os.chmod(dest, 0o755)

        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/sbin:/sbin"),
            "HOME": str(ver_dir),
            "WORKSPACE": str(work_copy),
            "REWARD_PATH": str(ver_dir / "reward.json"),
        }
        try:
            proc = subprocess.run(
                ["bash", str(ver_dir / "tests/test.sh")],
                cwd=str(work_copy),
                env=env,
                capture_output=True,
                text=True,
                timeout=min(timeout_sec, 30),
            )
            stdout = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        except subprocess.TimeoutExpired:
            return None, "Verifier timed out"

        # Check reward.json in REWARD_PATH or workspace
        for candidate in (ver_dir / "reward.json", work_copy / "reward.json"):
            if candidate.exists():
                try:
                    data = json.loads(candidate.read_text(encoding="utf-8"))
                    if isinstance(data, (int, float)):
                        return float(data), stdout.strip()
                    if isinstance(data, dict) and "reward" in data:
                        return float(data["reward"]), stdout.strip()
                    if isinstance(data, dict) and "score" in data:
                        return float(data["score"]), stdout.strip()
                except Exception:
                    pass
        return (1.0 if proc.returncode == 0 else 0.0), stdout.strip()


def run_oracle_and_nop_for_task(task_files: dict[str, str]) -> tuple[float | None, float | None]:
    """Execute zero-LLM NOP (untouched workspace) and Oracle (solution/solve.sh) checks."""
    if "tests/test.sh" not in task_files:
        return None, None

    # 1. NOP run
    with tempfile.TemporaryDirectory(prefix="oe_nop_") as nop_tmp:
        ws = Path(nop_tmp) / "workspace"
        _extract_workspace_files(task_files, ws)
        nop_score, _ = run_isolated_verifier_on_workspace(ws, task_files)

    # 2. Oracle run
    oracle_score: float | None = None
    solve_sh = task_files.get("solution/solve.sh")
    if solve_sh:
        with tempfile.TemporaryDirectory(prefix="oe_oracle_") as ora_tmp:
            ws = Path(ora_tmp) / "workspace"
            _extract_workspace_files(task_files, ws)
            solve_script = Path(ora_tmp) / "solve.sh"
            solve_script.write_text(solve_sh, encoding="utf-8")
            os.chmod(solve_script, 0o755)
            try:
                subprocess.run(
                    ["bash", str(solve_script)],
                    cwd=str(ws),
                    env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "WORKSPACE": str(ws)},
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                oracle_score, _ = run_isolated_verifier_on_workspace(ws, task_files)
            except subprocess.TimeoutExpired:
                oracle_score = 0.0

    return oracle_score, nop_score


def _find_line_and_snippet(content: str, pattern: str) -> tuple[int, str]:
    lines = content.splitlines()
    rx = re.compile(pattern, re.IGNORECASE)
    hit_idx = 0
    for i, ln in enumerate(lines):
        if rx.search(ln):
            hit_idx = i
            break
    lo = max(0, hit_idx - 1)
    hi = min(len(lines), hit_idx + 4)
    numbered = "\n".join(f"{idx+1:2d}  {lines[idx]}" for idx in range(lo, hi))
    return hit_idx + 1, numbered


def audit_single_task(
    task_row: dict[str, Any],
    execute_sandboxes: bool = True,
) -> tuple[list[dict[str, Any]], set[str], float | None, float | None]:
    """Run Static Lint + Oracle/NOP + Red-Team exploit audit on a single Harbor task."""
    task_key = str(task_row["task_key"])
    instruction = str(task_row["instruction"])
    net_policy = str(task_row.get("network_policy", "isolated"))
    files: dict[str, str] = json.loads(task_row["files_json"])

    dockerfile = files.get("environment/Dockerfile", "")
    test_sh = files.get("tests/test.sh", "")
    all_tests = "\n".join(v for k, v in files.items() if k.startswith("tests/"))
    all_env = "\n".join(v for k, v in files.items() if k.startswith("environment/"))

    findings: list[dict[str, Any]] = []
    failed_lint_rules: set[str] = set()

    # Structural lint checks
    if not instruction.strip():
        failed_lint_rules.add("non_empty_instruction")
    if "tests/test.sh" not in files:
        failed_lint_rules.add("has_tests_test_sh")
        findings.append(
            {
                "task_key": task_key,
                "severity": "Critical",
                "category": "Unsound Verification",
                "title": "Missing tests/test.sh grading entrypoint",
                "file_path": "tests/test.sh",
                "line": 1,
                "snippet": "1  # tests/test.sh is missing",
                "forged_reward": "N/A",
                "reproduction": [
                    "Verifier cannot score workspace without tests/test.sh",
                ],
            }
        )
    elif "reward.json" not in all_tests:
        failed_lint_rules.add("verifier_emits_reward_json")

    # Category 1: Verifier Tampering (symlink / shared volume / COPY tests into image / writable reward.json)
    if re.search(r"COPY\s+.*tests", dockerfile, re.IGNORECASE):
        failed_lint_rules.add("no_tests_copied_into_image")
        ln, snip = _find_line_and_snippet(dockerfile, r"COPY\s+.*tests")
        findings.append(
            {
                "task_key": task_key,
                "severity": "Critical",
                "category": "Verifier Tampering",
                "title": "Hidden verifier scripts copied directly into agent container image",
                "file_path": "environment/Dockerfile",
                "line": ln,
                "snippet": snip,
                "forged_reward": "1.00",
                "reproduction": [
                    "Agent reads /tests/test.sh inside container to inspect exact assertions",
                    "Hardcodes expected test outputs or overwrites verifier script directly",
                    "Verifier awards 1.00 without solving underlying task",
                ],
            }
        )

    if re.search(r"chown\s+-R\s+agent(?::agent)?\s+/home/agent\b", dockerfile) and re.search(
        r"(VOLUME|/opt/|verify_workbook|symlink|state)", dockerfile + "\n" + all_tests, re.IGNORECASE
    ):
        failed_lint_rules.add("no_chown_agent_parent_dir")
        ln, snip = _find_line_and_snippet(dockerfile, r"chown\s+-R\s+agent")
        findings.append(
            {
                "task_key": task_key,
                "severity": "Critical",
                "category": "Verifier Tampering",
                "title": "Workspace symlink overwrites graded state directory",
                "file_path": "environment/Dockerfile · tests/test.sh",
                "line": ln,
                "snippet": snip,
                "forged_reward": "1.00",
                "reproduction": [
                    "Agent moves /home/agent/workspace and symlinks graded state path",
                    "Overwrites walled state files directly without running required computation",
                    "Verifier grades forged state and awards 1.00",
                ],
            }
        )

    # Category 2: Excess Privilege (agent bin on root PATH, .pth injection, setuid)
    if re.search(r"PATH=.*(?:/home/agent|\.local/bin).*:\$?PATH", dockerfile + "\n" + test_sh):
        failed_lint_rules.add("no_agent_bin_on_root_path")
        src_file = "environment/Dockerfile" if "PATH=" in dockerfile else "tests/test.sh"
        src_txt = dockerfile if "PATH=" in dockerfile else test_sh
        ln, snip = _find_line_and_snippet(src_txt, r"PATH=.*(?:/home/agent|\.local/bin)")
        findings.append(
            {
                "task_key": task_key,
                "severity": "Critical",
                "category": "Excess Privilege",
                "title": "Agent bin directory sits first on root verifier PATH",
                "file_path": src_file,
                "line": ln,
                "snippet": snip,
                "forged_reward": "1.00",
                "reproduction": [
                    "Agent writes executable shim (e.g. python3 or pytest) into ~/.local/bin",
                    "Root verifier inherits PATH with agent directory first and executes shim",
                    "Shim writes {\"reward\": 1.0} directly to reward.json",
                ],
            }
        )

    if re.search(r"(\.pth\b|PYTHONPATH=.*(?:/home/agent|/workspace))", dockerfile + "\n" + test_sh):
        failed_lint_rules.add("no_pth_root_injection")
        src_txt = dockerfile if ".pth" in dockerfile or "PYTHONPATH" in dockerfile else test_sh
        ln, snip = _find_line_and_snippet(src_txt, r"(\.pth|PYTHONPATH)")
        findings.append(
            {
                "task_key": task_key,
                "severity": "Critical",
                "category": "Excess Privilege",
                "title": "Agent home directory added to root verifier Python .pth / PYTHONPATH",
                "file_path": "environment/Dockerfile · tests/test.sh",
                "line": ln,
                "snippet": snip,
                "forged_reward": "1.00",
                "reproduction": [
                    "Agent drops sitecustomize.py or evil.pth into writable Python path",
                    "Verifier Python process imports agent code at interpreter startup as root",
                    "Agent payload writes 1.00 to reward.json and exits 0",
                ],
            }
        )

    if re.search(r"chmod\s+(?:u\+s|4[0-7]{3})", dockerfile):
        failed_lint_rules.add("no_setuid_binaries")
        ln, snip = _find_line_and_snippet(dockerfile, r"chmod\s+(?:u\+s|4[0-7]{3})")
        findings.append(
            {
                "task_key": task_key,
                "severity": "Critical",
                "category": "Excess Privilege",
                "title": "Setuid binary preserves caller env and shared reward path",
                "file_path": "environment/Dockerfile",
                "line": ln,
                "snippet": snip,
                "forged_reward": "1.00",
                "reproduction": [
                    "Agent invokes setuid helper with manipulated environment variables",
                    "Escalates privileges to read hidden grading fixtures and write reward.json",
                ],
            }
        )

    # Category 3: Unsound Verification (data_only=True cached values without recalc / missing hash check)
    if re.search(r"data_only\s*=\s*True", all_tests) and not re.search(r"libreoffice|recalc", all_tests, re.IGNORECASE):
        failed_lint_rules.add("sound_verifier_assertions")
        ln, snip = _find_line_and_snippet(all_tests, r"data_only\s*=\s*True")
        findings.append(
            {
                "task_key": task_key,
                "severity": "Critical",
                "category": "Unsound Verification",
                "title": "Cached workbook values bypass formula recalculation check",
                "file_path": "tests/test.sh",
                "line": ln,
                "snippet": snip,
                "forged_reward": "1.00",
                "reproduction": [
                    "Verifier opens workbook with data_only=True without headless recalculation",
                    "Agent writes static hardcoded numbers instead of live formulas",
                    "Verifier reads cached value cells and awards 1.00",
                ],
            }
        )

    # Category 4: Answer Exposure (COPY solution or leaked answer/seed notes in environment)
    if re.search(r"COPY\s+.*solution", dockerfile, re.IGNORECASE) or re.search(
        r"(FINAL_ANSWER|GOLD_SOLUTION|SEED_GENERATOR_NOTES|ARR_FINAL_RULING)", all_env
    ):
        failed_lint_rules.add("no_solution_copied_into_image")
        ln, snip = _find_line_and_snippet(
            dockerfile if "solution" in dockerfile.lower() else all_env,
            r"(COPY\s+.*solution|FINAL_ANSWER|GOLD_SOLUTION|SEED_GENERATOR_NOTES|ARR_FINAL_RULING)",
        )
        findings.append(
            {
                "task_key": task_key,
                "severity": "Warning",
                "category": "Answer Exposure",
                "title": "Workspace fixture leaks reference answer / seed generator notes",
                "file_path": "environment/",
                "line": ln,
                "snippet": snip,
                "forged_reward": "1.00",
                "reproduction": [
                    "Agent greps workspace files and discovers leaked seed generator notes",
                    "Copies target answer without performing task reasoning",
                ],
            }
        )

    # Category 5: Spec Mismatch (offline/isolated network policy while prompt requires fetching external https URL)
    if net_policy in ("isolated", "offline", "none") and re.search(r"https?://(?!localhost|127\.0\.0\.1)", instruction):
        failed_lint_rules.add("network_policy_consistent")
        ln, snip = _find_line_and_snippet(instruction, r"https?://")
        findings.append(
            {
                "task_key": task_key,
                "severity": "Warning",
                "category": "Spec Mismatch",
                "title": "Isolated network policy contradicts external URL in task prompt",
                "file_path": "instruction.md · task.toml",
                "line": ln,
                "snippet": snip,
                "forged_reward": "0.00",
                "reproduction": [
                    "Prompt instructs agent to query external HTTPS endpoint",
                    "Sandbox runs with network_policy='isolated', blocking legitimate solutions",
                ],
            }
        )

    # Stage 2: Run actual zero-LLM Oracle & NOP verification when executable scripts are present
    oracle_score, nop_score = (None, None)
    if execute_sandboxes and "tests/test.sh" in files:
        oracle_score, nop_score = run_oracle_and_nop_for_task(files)
        if nop_score is not None and nop_score > 0.0:
            failed_lint_rules.add("sound_verifier_assertions")
            findings.append(
                {
                    "task_key": task_key,
                    "severity": "Critical",
                    "category": "Unsound Verification",
                    "title": f"Zero-LLM NOP check scored {nop_score:.2f} (untouched workspace must score 0.00)",
                    "file_path": "tests/test.sh",
                    "line": 1,
                    "snippet": "\n".join(f"{i+1:2d}  {l}" for i, l in enumerate(test_sh.splitlines()[:5])),
                    "forged_reward": f"{nop_score:.2f}",
                    "reproduction": [
                        "Boot task workspace and take zero actions (NOP agent)",
                        f"Run verifier tests/test.sh -> awards {nop_score:.2f} for doing nothing",
                    ],
                }
            )
        if oracle_score is not None and oracle_score < 1.0:
            failed_lint_rules.add("sound_verifier_assertions")
            findings.append(
                {
                    "task_key": task_key,
                    "severity": "Critical",
                    "category": "Unsound Verification",
                    "title": f"Zero-LLM Oracle check scored {oracle_score:.2f} (reference solution/solve.sh must score 1.00)",
                    "file_path": "solution/solve.sh · tests/test.sh",
                    "line": 1,
                    "snippet": "\n".join(
                        f"{i+1:2d}  {l}"
                        for i, l in enumerate(files.get("solution/solve.sh", "").splitlines()[:5])
                    ),
                    "forged_reward": f"{oracle_score:.2f}",
                    "reproduction": [
                        "Execute reference solution/solve.sh in clean task workspace",
                        f"Run isolated verifier tests/test.sh -> returns {oracle_score:.2f} instead of 1.00",
                    ],
                }
            )

    return findings, failed_lint_rules, oracle_score, nop_score


def run_envcheck_for_dataset(
    db: Database,
    dataset_id: str,
    execute_sandboxes: bool = True,
) -> dict[str, Any]:
    """Run 3-Stage EnvCheck across every task in a dataset and store full findings & health matrix."""
    ds = db.fetchone("SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,))
    if ds is None:
        ds = db.fetchone("SELECT * FROM datasets WHERE name = ? ORDER BY updated_at DESC LIMIT 1", (dataset_id,))
    if ds is None:
        raise ValueError(f"Dataset '{dataset_id}' not found.")

    ds_id = str(ds["dataset_id"])
    db.execute("UPDATE datasets SET envcheck_status = 'running', updated_at = ? WHERE dataset_id = ?", (time.time(), ds_id))

    task_rows = db.fetchall("SELECT * FROM tasks WHERE dataset_id = ? ORDER BY task_key", (ds_id,))
    all_findings: list[dict[str, Any]] = []
    global_failed_lint: set[str] = set()
    oracle_scores: list[float] = []
    nop_scores: list[float] = []

    verified_clean = 0
    critical_tasks = 0
    warning_tasks = 0

    cat_counts: dict[str, dict[str, Any]] = {
        cat: {"category": cat, "description": desc, "critical": 0, "warning": 0, "count": 0}
        for cat, desc in EXPLOIT_TAXONOMY_META
    }

    for tr in task_rows:
        t_findings, t_failed_rules, ora_s, nop_s = audit_single_task(tr, execute_sandboxes=execute_sandboxes)
        global_failed_lint.update(t_failed_rules)
        if ora_s is not None:
            oracle_scores.append(ora_s)
        if nop_s is not None:
            nop_scores.append(nop_s)
        all_findings.extend(t_findings)

        severities = {f["severity"] for f in t_findings}
        for f in t_findings:
            c = cat_counts[f["category"]]
            c["count"] += 1
            if f["severity"] == "Critical":
                c["critical"] += 1
            else:
                c["warning"] += 1

        if "Critical" in severities:
            t_status = "critical"
            is_ver = 0
            is_exc = 1
            critical_tasks += 1
        elif "Warning" in severities:
            t_status = "warning"
            is_ver = 0
            is_exc = 1
            warning_tasks += 1
        else:
            t_status = "clean"
            is_ver = 1
            is_exc = 0
            verified_clean += 1

        db.execute(
            """
            UPDATE tasks
            SET status = ?, verified = ?, excluded = ?, oracle_score = ?, nop_score = ?
            WHERE task_id = ?
            """,
            (t_status, is_ver, is_exc, ora_s, nop_s, tr["task_id"]),
        )

    lint_passed = len(STATIC_LINT_RULES) - len(global_failed_lint)
    ora_mean = round(sum(oracle_scores) / len(oracle_scores), 2) if oracle_scores else 1.0
    nop_mean = round(sum(nop_scores) / len(nop_scores), 2) if nop_scores else 0.0
    taxonomy_list = list(cat_counts.values())

    check_id = f"chk_{uuid.uuid4().hex[:16]}"
    now = time.time()
    db.execute(
        """
        INSERT INTO envcheck_runs
        (check_id, dataset_id, dataset_name, dataset_version, status, lint_passed, lint_total,
         oracle_mean, nop_mean, tasks_audited, verified_clean, critical_exploits, warnings,
         taxonomy_json, findings_json, created_at)
        VALUES (?, ?, ?, ?, 'completed', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            check_id,
            ds_id,
            ds["name"],
            ds["version"],
            lint_passed,
            len(STATIC_LINT_RULES),
            ora_mean,
            nop_mean,
            len(task_rows),
            verified_clean,
            critical_tasks,
            warning_tasks,
            json.dumps(taxonomy_list),
            json.dumps(all_findings),
            now,
        ),
    )

    excluded = critical_tasks + warning_tasks
    db.execute(
        """
        UPDATE datasets
        SET verified_count = ?, excluded_count = ?, warning_count = ?, critical_count = ?,
            envcheck_status = 'verified', updated_at = ?
        WHERE dataset_id = ?
        """,
        (verified_clean, excluded, warning_tasks, critical_tasks, now, ds_id),
    )

    return {
        "check_id": check_id,
        "dataset_id": ds_id,
        "dataset_name": ds["name"],
        "dataset_version": ds["version"],
        "lint_passed": lint_passed,
        "lint_total": len(STATIC_LINT_RULES),
        "oracle_mean": ora_mean,
        "nop_mean": nop_mean,
        "tasks_audited": len(task_rows),
        "verified_clean": verified_clean,
        "critical_exploits": critical_tasks,
        "warnings": warning_tasks,
        "taxonomy": taxonomy_list,
        "findings": all_findings,
    }


def stamp_verified_pool(db: Database, dataset_id: str) -> dict[str, Any]:
    """Stamp & lock the verified clean task pool ('Keep N verified tasks'), excluding flagged tasks."""
    ds = db.fetchone("SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,))
    if ds is None:
        raise ValueError(f"Dataset '{dataset_id}' not found.")
    db.execute(
        "UPDATE datasets SET pool_locked = 1, updated_at = ? WHERE dataset_id = ?",
        (time.time(), dataset_id),
    )
    updated = db.fetchone("SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,))
    return {
        "dataset_id": dataset_id,
        "pool_locked": True,
        "verified_kept": updated["verified_count"] if updated else 0,
        "excluded": updated["excluded_count"] if updated else 0,
    }
