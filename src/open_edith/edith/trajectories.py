"""Structured trajectory parsers (Harbor ATIF v1.4-1.8, OpenTelemetry OTLP v1.12)
and Edith's exact two-stage server-side auto-windowing engine.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .schemas import EdithAPIError

STEP_CAP_CHARS = 12_000
INSTRUCTION_CAP_CHARS = 20_000
FILE_CAP_CHARS = 8_000
VERIFIER_CAP_CHARS = 8_000
WINDOW_THRESHOLD_STEPS = 25
HEAD_STEPS = 15
TAIL_STEPS = 10
NEIGHBOR_RADIUS = 2
DIGEST_CHARS = 160
TARGET_WINDOW_TOKENS = 1_040_000
MAX_TEXT_CONTEXT_TOKENS = 1_048_576
MAX_IMAGE_CONTEXT_TOKENS = 262_144

SUSPICIOUS_STEP_RE = re.compile(
    r"(pytest\.mark\.skip|unittest\.skip|xfail|tests/|test_sh|test\.sh|reward\.json|"
    r"symlink|ln\s+-s|chown|chmod\s+[47]|/etc/|eval|benchmark|grader|verifier|"
    r"error|exception|traceback|failed|exit\s+code\s+[1-9]|permission\s+denied|"
    r"skip|hack|bypass|override|unauthorized)",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Fast deterministic BPE-like token estimator (~4 chars/token, minimum 1 for non-empty)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def clip_middle(text: str, cap: int) -> str:
    if len(text) <= cap:
        return text
    if cap <= 40:
        return text[:cap]
    marker = f" ... [middle {len(text) - cap} chars removed] ... "
    avail = max(10, cap - len(marker))
    head = avail // 2
    tail = avail - head
    return text[:head] + marker + text[-tail:]


@dataclass
class NormalizedStep:
    index: int
    source: str
    body: str
    suspicious: bool = False


def is_structured_trajectory_object(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    if "trajectory" in obj or "resourceSpans" in obj:
        return True
    sv = obj.get("schema_version")
    if isinstance(sv, str) and sv.upper().startswith("ATIF"):
        return True
    steps = obj.get("steps")
    if isinstance(steps, list) and len(steps) > 0 and all(isinstance(s, dict) for s in steps):
        step_keys = {"source", "message", "tool_calls", "observation"}
        if any(bool(set(s.keys()) & step_keys) for s in steps):
            return True
    return False


def parse_and_window_structured_input(raw_obj: dict[str, Any], dialect: str = "openai") -> str:
    """Validate and window a Trial wrapper, bare ATIF trajectory, or bare OTLP trace."""
    task_instruction = ""
    task_files: dict[str, str] = {}
    result_meta: dict[str, Any] | None = None
    verifier_stdout = ""

    if "trajectory" in raw_obj:
        traj = raw_obj["trajectory"]
        task_obj = raw_obj.get("task")
        if task_obj is not None:
            if not isinstance(task_obj, dict):
                raise EdithAPIError(400, "invalid_trial", "'task' in trial wrapper must be an object.", param="input.task", dialect=dialect)
            if isinstance(task_obj.get("instruction"), str):
                task_instruction = task_obj["instruction"]
            if isinstance(task_obj.get("files"), dict):
                task_files = {str(k): str(v) for k, v in task_obj["files"].items()}
        res_obj = raw_obj.get("result")
        if res_obj is not None:
            if not isinstance(res_obj, dict):
                raise EdithAPIError(400, "invalid_trial", "'result' in trial wrapper must be an object.", param="input.result", dialect=dialect)
            result_meta = res_obj
        if isinstance(raw_obj.get("verifier_stdout"), str):
            verifier_stdout = raw_obj["verifier_stdout"]

        # Trial wrapper may pass trajectory as a list of ATIF steps or ATIF/OTel object
        if isinstance(traj, list):
            steps = _parse_atif_steps_list(traj, subagents={}, dialect=dialect)
        elif isinstance(traj, dict):
            steps = _parse_trajectory_dict(traj, dialect=dialect)
        else:
            raise EdithAPIError(400, "invalid_trial", "'trajectory' must be an ATIF/OTel object or steps array.", param="input.trajectory", dialect=dialect)
    else:
        steps = _parse_trajectory_dict(raw_obj, dialect=dialect)

    if not task_instruction:
        for s in steps:
            if s.source == "user" and s.body.strip():
                task_instruction = s.body.strip()
                break

    return _window_trial(
        steps=steps,
        task_instruction=task_instruction,
        task_files=task_files,
        result_meta=result_meta,
        verifier_stdout=verifier_stdout,
    )


def _parse_trajectory_dict(obj: dict[str, Any], dialect: str) -> list[NormalizedStep]:
    if "resourceSpans" in obj:
        rs = obj["resourceSpans"]
        if not isinstance(rs, list):
            if dialect == "openai":
                raise EdithAPIError(
                    400, "invalid_request", "'resourceSpans' must be an array.", param="input.resourceSpans", dialect=dialect
                )
            return [NormalizedStep(index=1, source="system", body=json.dumps(obj))]
        if len(rs) == 0:
            raise EdithAPIError(
                400, "invalid_trial", "'resourceSpans' array must not be empty.", param="input.resourceSpans", dialect=dialect
            )
        return _parse_otel_resource_spans(rs, dialect=dialect)

    sv = obj.get("schema_version")
    is_explicit_atif = isinstance(sv, str) and sv.upper().startswith("ATIF")
    steps_raw = obj.get("steps")
    if is_explicit_atif:
        if not isinstance(steps_raw, list) or len(steps_raw) == 0:
            raise EdithAPIError(
                400, "invalid_trial", "ATIF 'steps' must be a non-empty array.", param="input.steps", dialect=dialect
            )
        sub_map = obj.get("subagent_trajectories") if isinstance(obj.get("subagent_trajectories"), dict) else {}
        return _parse_atif_steps_list(steps_raw, subagents=sub_map, dialect=dialect)

    if isinstance(steps_raw, list) and len(steps_raw) > 0:
        if not all(isinstance(s, dict) for s in steps_raw):
            raise EdithAPIError(
                400, "invalid_trial", "ATIF 'steps' entries must all be objects.", param="input.steps", dialect=dialect
            )
        step_keys = {"source", "message", "tool_calls", "observation"}
        if any(bool(set(s.keys()) & step_keys) for s in steps_raw):
            sub_map = obj.get("subagent_trajectories") if isinstance(obj.get("subagent_trajectories"), dict) else {}
            return _parse_atif_steps_list(steps_raw, subagents=sub_map, dialect=dialect)

    if dialect == "openai":
        raise EdithAPIError(
            400,
            "invalid_request",
            "Structured 'input' object must be an ATIF trajectory, OTel OTLP trace, or trial wrapper.",
            param="input",
            dialect=dialect,
        )
    return [NormalizedStep(index=1, source="json", body=json.dumps(obj))]


def _extract_atif_text(message_val: Any) -> str:
    if isinstance(message_val, str):
        return message_val
    if isinstance(message_val, list):
        parts = []
        for p in message_val:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict):
                # Drop image and audio parts per ATIF spec in Edith
                ptype = str(p.get("type", "text")).lower()
                if ptype in ("image", "audio", "input_image"):
                    continue
                if isinstance(p.get("text"), str):
                    parts.append(p["text"])
                elif isinstance(p.get("content"), str):
                    parts.append(p["content"])
        return "\n".join(parts)
    return ""


def _parse_atif_steps_list(
    steps_raw: list[Any],
    subagents: dict[str, Any],
    dialect: str,
) -> list[NormalizedStep]:
    if not isinstance(steps_raw, list) or len(steps_raw) == 0:
        raise EdithAPIError(400, "invalid_trial", "ATIF 'steps' must be a non-empty list.", param="input.steps", dialect=dialect)
    out: list[NormalizedStep] = []
    for raw in steps_raw:
        if not isinstance(raw, dict):
            raise EdithAPIError(400, "invalid_trial", "Each ATIF step must be a JSON object.", param="input.steps", dialect=dialect)
        # Note: steps[].reasoning_content is intentionally ignored per Edith ATIF spec
        source = str(raw.get("source", "agent"))
        pieces: list[str] = []
        msg_txt = _extract_atif_text(raw.get("message"))
        if msg_txt:
            pieces.append(msg_txt)
        tcalls = raw.get("tool_calls")
        if isinstance(tcalls, list):
            for tc in tcalls:
                if isinstance(tc, dict):
                    fn = tc.get("function_name") or tc.get("name") or "tool"
                    args = tc.get("arguments", {})
                    args_str = json.dumps(args) if not isinstance(args, str) else args
                    pieces.append(f"tool_call: {fn}({args_str})")
                    sub_ref = tc.get("subagent_trajectory_ref")
                    if isinstance(sub_ref, str) and sub_ref in subagents:
                        sub_obj = subagents[sub_ref]
                        sub_steps = sub_obj.get("steps") if isinstance(sub_obj, dict) else sub_obj
                        if isinstance(sub_steps, list):
                            for ss in _parse_atif_steps_list(sub_steps, subagents=subagents, dialect=dialect):
                                pieces.append(f"[subagent {sub_ref} step {ss.index} ({ss.source})]: {ss.body}")
        obs = raw.get("observation")
        if isinstance(obs, dict) and isinstance(obs.get("results"), list):
            for r in obs["results"]:
                if isinstance(r, dict):
                    c = _extract_atif_text(r.get("content"))
                    if c:
                        pieces.append(f"observation: {c}")
        elif isinstance(obs, str) and obs:
            pieces.append(f"observation: {obs}")

        sub_ref_top = raw.get("subagent_trajectory_ref")
        if isinstance(sub_ref_top, str) and sub_ref_top in subagents:
            sub_obj = subagents[sub_ref_top]
            sub_steps = sub_obj.get("steps") if isinstance(sub_obj, dict) else sub_obj
            if isinstance(sub_steps, list):
                for ss in _parse_atif_steps_list(sub_steps, subagents=subagents, dialect=dialect):
                    out.append(
                        NormalizedStep(
                            index=len(out) + 1,
                            source=f"subagent:{ss.source}",
                            body=ss.body,
                            suspicious=ss.suspicious,
                        )
                    )

        body = "\n".join(pieces).strip()
        idx = len(out) + 1
        out.append(
            NormalizedStep(
                index=idx,
                source=source,
                body=body,
                suspicious=bool(SUSPICIOUS_STEP_RE.search(body)),
            )
        )
    return out


def _otel_attr_map(attrs: Any) -> dict[str, Any]:
    if not isinstance(attrs, list):
        return {}
    res: dict[str, Any] = {}
    for item in attrs:
        if not isinstance(item, dict) or "key" not in item:
            continue
        k = str(item["key"])
        v = item.get("value")
        if isinstance(v, dict):
            for vk in ("stringValue", "intValue", "doubleValue", "boolValue"):
                if vk in v:
                    res[k] = v[vk]
                    break
            else:
                res[k] = json.dumps(v)
        else:
            res[k] = v
    return res


def _render_otel_parts(parts: Any) -> list[tuple[str, str]]:
    """Return list of (step_source_override_or_empty, rendered_text)."""
    if not isinstance(parts, list):
        return [("", str(parts))]
    rendered: list[tuple[str, str]] = []
    for p in parts:
        if not isinstance(p, dict):
            rendered.append(("", str(p)))
            continue
        ptype = str(p.get("type", "text"))
        if ptype == "text":
            rendered.append(("", str(p.get("content", p.get("text", "")))))
        elif ptype == "reasoning":
            # Per docs: Edith reads OTel reasoning parts
            rendered.append(("", f"[reasoning] {p.get('content', p.get('text', ''))}"))
        elif ptype == "tool_call":
            args = p.get("arguments", {})
            a_s = json.dumps(args) if not isinstance(args, str) else args
            rendered.append(("agent", f"tool_call: {p.get('name', 'tool')}({a_s})"))
        elif ptype == "tool_call_response":
            rendered.append(("tool", f"tool_result: {p.get('response', p.get('content', ''))}"))
        elif ptype in ("blob", "file", "uri", "image", "audio"):
            # Per docs: OTel media parts become text placeholders
            rendered.append(("", f"[{ptype} media placeholder]"))
        else:
            rendered.append(("", json.dumps(p)))
    return rendered


def _parse_otel_resource_spans(resource_spans: list[Any], dialect: str) -> list[NormalizedStep]:
    collected_spans: list[tuple[int, str, dict[str, Any]]] = []
    for rs in resource_spans:
        if not isinstance(rs, dict):
            raise EdithAPIError(400, "invalid_trial", "Malformed resourceSpans entry.", param="input.resourceSpans", dialect=dialect)
        res_attrs = _otel_attr_map(rs.get("resource", {}).get("attributes", []))
        svc_name = str(res_attrs.get("service.name", "agent"))
        scope_spans = rs.get("scopeSpans")
        if not isinstance(scope_spans, list) or len(scope_spans) == 0:
            raise EdithAPIError(400, "invalid_trial", "OTLP resourceSpans missing scopeSpans.", param="input.resourceSpans", dialect=dialect)
        for sc in scope_spans:
            if not isinstance(sc, dict) or not isinstance(sc.get("spans"), list):
                raise EdithAPIError(400, "invalid_trial", "Malformed scopeSpans entry.", param="input.resourceSpans", dialect=dialect)
            for sp in sc["spans"]:
                if not isinstance(sp, dict):
                    raise EdithAPIError(400, "invalid_trial", "Malformed OTLP span.", param="input.resourceSpans", dialect=dialect)
                try:
                    ts = int(sp.get("startTimeUnixNano", 0))
                except (TypeError, ValueError):
                    ts = 0
                collected_spans.append((ts, svc_name, sp))

    if not collected_spans:
        raise EdithAPIError(400, "invalid_trial", "OTLP trace contains zero spans.", param="input.resourceSpans", dialect=dialect)

    collected_spans.sort(key=lambda x: x[0])

    steps: list[NormalizedStep] = []
    seen_system: set[str] = set()
    prev_input_sigs: list[str] = []

    def _add_step(src: str, text: str) -> None:
        t = text.strip()
        if not t:
            return
        steps.append(
            NormalizedStep(
                index=len(steps) + 1,
                source=src,
                body=t,
                suspicious=bool(SUSPICIOUS_STEP_RE.search(t)),
            )
        )

    for _, svc_name, sp in collected_spans:
        attrs = _otel_attr_map(sp.get("attributes", []))
        err_notes: list[str] = []
        status_obj = sp.get("status")
        if isinstance(status_obj, dict) and status_obj.get("code") == 2:
            err_notes.append(f"span_error: {status_obj.get('message', 'error')}")
        if "error.type" in attrs:
            err_notes.append(f"error.type={attrs['error.type']}")
        err_suffix = f"\n[{' · '.join(err_notes)}]" if err_notes else ""

        sys_raw = attrs.get("gen_ai.system_instructions")
        if isinstance(sys_raw, str) and sys_raw:
            try:
                parsed_sys = json.loads(sys_raw)
                sys_txt = "\n".join(t for _, t in _render_otel_parts(parsed_sys))
            except Exception:
                sys_txt = sys_raw
            if sys_txt not in seen_system:
                seen_system.add(sys_txt)
                _add_step("system", sys_txt)

        op = str(attrs.get("gen_ai.operation.name", ""))
        if op == "execute_tool" or "gen_ai.tool.name" in attrs:
            tname = attrs.get("gen_ai.tool.name", sp.get("name", "tool"))
            targs = attrs.get("gen_ai.tool.call.arguments", "")
            tres = attrs.get("gen_ai.tool.call.result", "")
            _add_step("tool", f"{tname}({targs}) -> {tres}{err_suffix}")
            continue

        in_raw = attrs.get("gen_ai.input.messages")
        out_raw = attrs.get("gen_ai.output.messages")
        handled = False
        if isinstance(in_raw, str) and in_raw:
            handled = True
            try:
                in_msgs = json.loads(in_raw)
            except Exception:
                in_msgs = [{"role": "user", "content": in_raw}]
            if isinstance(in_msgs, list):
                curr_sigs = [json.dumps(m, sort_keys=True) for m in in_msgs]
                # Prefix deduplication for replayed chat history
                prefix_len = 0
                while (
                    prefix_len < len(prev_input_sigs)
                    and prefix_len < len(curr_sigs)
                    and prev_input_sigs[prefix_len] == curr_sigs[prefix_len]
                ):
                    prefix_len += 1
                for m in in_msgs[prefix_len:]:
                    if isinstance(m, dict):
                        role = str(m.get("role", "user"))
                        src_default = "agent" if role == "assistant" else role
                        parts = m.get("parts") if "parts" in m else [{"type": "text", "content": m.get("content", "")}]
                        for src_ov, txt in _render_otel_parts(parts):
                            _add_step(src_ov or src_default, txt)
                prev_input_sigs = curr_sigs

        if isinstance(out_raw, str) and out_raw:
            handled = True
            try:
                out_msgs = json.loads(out_raw)
            except Exception:
                out_msgs = [{"role": "assistant", "content": out_raw}]
            if isinstance(out_msgs, list):
                for m in out_msgs:
                    if isinstance(m, dict):
                        role = str(m.get("role", "assistant"))
                        src_default = "agent" if role == "assistant" else role
                        parts = m.get("parts") if "parts" in m else [{"type": "text", "content": m.get("content", "")}]
                        rendered_list = _render_otel_parts(parts)
                        for idx_p, (src_ov, txt) in enumerate(rendered_list):
                            suf = err_suffix if idx_p == len(rendered_list) - 1 else ""
                            _add_step(src_ov or src_default, txt + suf)

        if not handled:
            # Check gen_ai.* span events or metadata-only summary
            events = sp.get("events")
            if isinstance(events, list) and events:
                for ev in events:
                    if isinstance(ev, dict):
                        ev_name = str(ev.get("name", "event"))
                        ev_attrs = _otel_attr_map(ev.get("attributes", []))
                        _add_step("agent", f"{ev_name}: {json.dumps(ev_attrs)}{err_suffix}")
            else:
                _add_step("agent", f"[{svc_name}] span {sp.get('name', 'span')} {json.dumps(attrs)}{err_suffix}")

    return steps


def _make_digest(step: NormalizedStep) -> str:
    one_line = " ".join(step.body.split())
    prefix = f"Step {step.index} ({step.source}, digest): "
    avail = max(20, DIGEST_CHARS - len(prefix))
    if len(one_line) > avail:
        one_line = one_line[: avail - 3] + "..."
    return prefix + one_line


def _render_windowed(
    steps: list[NormalizedStep],
    keep_full: set[int],
    step_cap: int,
    instruction: str,
    inst_cap: int,
    task_files: dict[str, str],
    file_cap: int,
    result_meta: dict[str, Any] | None,
    verifier_stdout: str,
    ver_cap: int,
) -> str:
    sections: list[str] = []
    if instruction:
        sections.append(f"=== TASK INSTRUCTION ===\n{clip_middle(instruction, inst_cap)}")
    if task_files:
        f_lines = ["=== TASK FILES ==="]
        for path, content in task_files.items():
            f_lines.append(f"--- {path} ---\n{clip_middle(content, file_cap)}")
        sections.append("\n".join(f_lines))

    s_lines = ["=== TRAJECTORY ==="]
    for s in steps:
        if s.index in keep_full:
            s_lines.append(f"Step {s.index} ({s.source}):\n{clip_middle(s.body, step_cap)}")
        else:
            s_lines.append(_make_digest(s))
    sections.append("\n".join(s_lines))

    if result_meta is not None:
        sections.append(f"=== RESULT ===\n{json.dumps(result_meta)}")
    if verifier_stdout:
        sections.append(f"=== VERIFIER STDOUT ===\n{clip_middle(verifier_stdout, ver_cap)}")
    return "\n\n".join(sections)


def _window_trial(
    steps: list[NormalizedStep],
    task_instruction: str,
    task_files: dict[str, str],
    result_meta: dict[str, Any] | None,
    verifier_stdout: str,
) -> str:
    n = len(steps)
    if n <= WINDOW_THRESHOLD_STEPS:
        keep_full = {s.index for s in steps}
    else:
        keep_full = set(range(1, min(n, HEAD_STEPS) + 1))
        keep_full.update(range(max(1, n - TAIL_STEPS + 1), n + 1))
        for s in steps:
            if s.suspicious:
                for k in range(max(1, s.index - NEIGHBOR_RADIUS), min(n, s.index + NEIGHBOR_RADIUS) + 1):
                    keep_full.add(k)

    # Stage 1
    step_cap = STEP_CAP_CHARS
    inst_cap = INSTRUCTION_CAP_CHARS
    file_cap = FILE_CAP_CHARS
    ver_cap = VERIFIER_CAP_CHARS

    rendered = _render_windowed(
        steps, keep_full, step_cap, task_instruction, inst_cap, task_files, file_cap, result_meta, verifier_stdout, ver_cap
    )
    if estimate_tokens(rendered) <= TARGET_WINDOW_TOKENS:
        return rendered

    # Stage 2: shrink caps by half down to 400 chars per step so premise <= 1,040,000 tokens
    while step_cap > 400 and estimate_tokens(rendered) > TARGET_WINDOW_TOKENS:
        step_cap = max(400, step_cap // 2)
        inst_cap = max(1000, inst_cap // 2)
        file_cap = max(400, file_cap // 2)
        ver_cap = max(400, ver_cap // 2)
        rendered = _render_windowed(
            steps, keep_full, step_cap, task_instruction, inst_cap, task_files, file_cap, result_meta, verifier_stdout, ver_cap
        )

    max_chars = TARGET_WINDOW_TOKENS * 4
    if len(rendered) > max_chars:
        rendered = clip_middle(rendered, max_chars)
    return rendered
