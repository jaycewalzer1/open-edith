"""Edith Decision API schemas, error hierarchy, and multi-dialect adapters.

Supports all four documented Edith dialects with 1:1 error & schema fidelity:
1. OpenAI Decisions (canonical): POST /v1/decisions, /openai/v1/decisions
2. TypeSafe Jev / AutoJev: POST /v1/systemone, /typesafe/v1/systemone
3. SGLang Decisions: POST /sglang/v1/decisions (or auto-detected on /v1/decisions)
4. OpenRouter Decisions: POST /api/alpha/decisions, /api/v1/systemone
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class EdithAPIError(Exception):
    """Structured Edith error supporting OpenAI, TypeSafe Jev (422), and SGLang formats."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        error_type: str = "invalid_request_error",
        param: str | None = None,
        dialect: str = "openai",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.error_type = error_type
        self.param = param
        self.dialect = dialect

    def to_payload(self, dialect: str | None = None) -> tuple[int, dict[str, Any]]:
        d = dialect or self.dialect
        if d == "jev":
            return (
                self.status_code,
                {
                    "detail": self.message,
                    "code": self.code,
                    "param": self.param,
                },
            )
        if d == "sglang":
            return (
                self.status_code,
                {
                    "object": "error",
                    "message": self.message,
                    "type": self.error_type,
                    "param": self.param,
                    "code": self.code,
                },
            )
        return (
            self.status_code,
            {
                "error": {
                    "message": self.message,
                    "type": self.error_type,
                    "param": self.param,
                    "code": self.code,
                }
            },
        )


@dataclass
class ChoiceOption:
    value: str | bool
    description: str = ""


@dataclass
class ScoreLevel:
    label: str
    description: str = ""


@dataclass
class NormalizedQuestion:
    qtype: str  # "predicate" | "choice" | "score"
    instructions: str
    name: str | None = None
    choices: list[ChoiceOption] = field(default_factory=list)
    levels: list[ScoreLevel] = field(default_factory=list)


@dataclass
class NormalizedAnswer:
    qtype: str
    name: str | None
    probability: float | None = None  # predicate
    choice: str | bool | None = None  # choice
    score: float | None = None  # score
    probabilities: list[dict[str, Any]] = field(default_factory=list)
    confidence: float | None = None


@dataclass
class NormalizedDecisionRequest:
    dialect: str  # "openai" | "jev" | "sglang" | "openrouter"
    model: str
    raw_input: Any
    top_level_images: list[str] | None
    questions: list[NormalizedQuestion]
    service_tier: str  # "default" | "flex"
    background: bool


RETIRED_MODELS = {"edith-1", "monitor-1", "evolve/edith-1", "evolve/monitor-1"}
SUPPORTED_CANONICAL_MODELS = {
    "edith-1.1",
    "evolve/edith-1.1",
    "open-edith-1.1",
    "open-edith",
}
COMPAT_FOREIGN_MODELS = {
    "jev-latest",
    "jev-1",
    "autojev",
    "gpt-6-luna",
    "pplx-decider-v1",
    "clef-1",
}


def resolve_model_name(raw_model: Any, dialect: str = "openai") -> str:
    if raw_model is None:
        return "edith-1.1"
    if not isinstance(raw_model, str) or not raw_model.strip():
        raise EdithAPIError(
            422 if dialect == "jev" else 400,
            "invalid_request",
            "'model' must be a non-empty string.",
            param="model",
            dialect=dialect,
        )
    m = raw_model.strip()
    m_low = m.lower()
    if m_low in RETIRED_MODELS:
        raise EdithAPIError(
            400,
            "model_retired",
            f"Model '{m}' has been retired. Use 'edith-1.1'.",
            param="model",
            dialect=dialect,
        )
    if m_low in SUPPORTED_CANONICAL_MODELS or m_low in COMPAT_FOREIGN_MODELS:
        return "edith-1.1"
    if m_low.startswith(("edith", "monitor", "evolve/")):
        raise EdithAPIError(
            400,
            "model_not_found",
            f"Model '{m}' was not found. Use 'edith-1.1'.",
            param="model",
            dialect=dialect,
        )
    # Per docs: model names from other decision APIs route to edith-1.1
    return "edith-1.1"


def detect_decisions_dialect(body: dict[str, Any], forced_dialect: str | None = None) -> str:
    if forced_dialect:
        return forced_dialect
    questions = body.get("questions")
    if isinstance(questions, list):
        for q in questions:
            if isinstance(q, dict) and (
                "id" in q or "options" in q or "question" in q or q.get("type") == "yes_no"
            ):
                return "sglang"
    if "state" in body and isinstance(questions, dict):
        return "jev"
    return "openai"


def parse_decision_request(
    body: Any,
    forced_dialect: str | None = None,
    prefer_async_header: bool = False,
) -> NormalizedDecisionRequest:
    if not isinstance(body, dict):
        raise EdithAPIError(
            400,
            "invalid_request",
            "Request body must be a JSON object.",
            dialect=forced_dialect or "openai",
        )
    dialect = detect_decisions_dialect(body, forced_dialect)
    val_status = 422 if dialect == "jev" else 400

    model = resolve_model_name(body.get("model"), dialect=dialect)

    # Service tier normalization
    raw_tier = body.get("service_tier")
    if raw_tier is None and dialect in ("jev", "sglang"):
        if body.get("priority") == "batch":
            raw_tier = "flex"
    if raw_tier in (None, "default", "auto"):
        service_tier = "default"
    elif raw_tier == "flex":
        service_tier = "flex"
    else:
        raise EdithAPIError(
            val_status,
            "invalid_request",
            "'service_tier' must be 'default', 'auto', or 'flex'.",
            param="service_tier",
            dialect=dialect,
        )

    raw_bg = body.get("background", False)
    if not isinstance(raw_bg, bool):
        raise EdithAPIError(
            val_status,
            "invalid_request",
            "'background' must be a boolean.",
            param="background",
            dialect=dialect,
        )
    background = bool(raw_bg or prefer_async_header)

    if dialect == "jev":
        return _parse_jev_request(body, model, service_tier, background)
    if dialect == "sglang":
        return _parse_sglang_request(body, model, service_tier, background)
    return _parse_openai_request(body, dialect, model, service_tier, background)


def _parse_openai_request(
    body: dict[str, Any],
    dialect: str,
    model: str,
    service_tier: str,
    background: bool,
) -> NormalizedDecisionRequest:
    allowed_top = {"model", "input", "questions", "service_tier", "background"}
    if dialect == "openrouter":
        allowed_top = allowed_top | {"provider"}
    unknown = set(body.keys()) - allowed_top
    if unknown:
        bad = sorted(unknown)[0]
        raise EdithAPIError(
            400,
            "invalid_request",
            f"Unknown top-level field '{bad}'.",
            param=bad,
            dialect=dialect,
        )
    if "input" not in body or body["input"] is None:
        raise EdithAPIError(
            400,
            "invalid_request",
            "'input' is required.",
            param="input",
            dialect=dialect,
        )
    raw_q = body.get("questions")
    if not isinstance(raw_q, list) or not (1 <= len(raw_q) <= 128):
        raise EdithAPIError(
            400,
            "invalid_request",
            "'questions' must be an array of 1 to 128 questions.",
            param="questions",
            dialect=dialect,
        )

    seen_names: set[str] = set()
    questions: list[NormalizedQuestion] = []
    for idx, q in enumerate(raw_q):
        param_p = f"questions[{idx}]"
        if not isinstance(q, dict):
            raise EdithAPIError(
                400,
                "invalid_request",
                f"{param_p} must be an object.",
                param=param_p,
                dialect=dialect,
            )
        qtype = q.get("type")
        if qtype not in ("predicate", "choice", "score"):
            raise EdithAPIError(
                400,
                "invalid_request",
                f"{param_p}.type must be 'predicate', 'choice', or 'score'.",
                param=f"{param_p}.type",
                dialect=dialect,
            )
        allowed_q = {"type", "instructions", "name"}
        if qtype == "choice":
            allowed_q.add("choices")
        elif qtype == "score":
            allowed_q.add("levels")
        extra_q = set(q.keys()) - allowed_q
        if extra_q:
            bad = sorted(extra_q)[0]
            raise EdithAPIError(
                400,
                "invalid_request",
                f"Unknown field '{bad}' on {qtype} question.",
                param=f"{param_p}.{bad}",
                dialect=dialect,
            )

        instructions = q.get("instructions")
        if not isinstance(instructions, str) or not instructions.strip():
            raise EdithAPIError(
                400,
                "invalid_request",
                f"{param_p}.instructions must be a non-empty string.",
                param=f"{param_p}.instructions",
                dialect=dialect,
            )
        name = q.get("name")
        if name is not None:
            if not isinstance(name, str) or not name.strip():
                raise EdithAPIError(
                    400,
                    "invalid_request",
                    f"{param_p}.name must be a non-empty string when provided.",
                    param=f"{param_p}.name",
                    dialect=dialect,
                )
            if name in seen_names:
                raise EdithAPIError(
                    400,
                    "invalid_request",
                    f"Duplicate question name '{name}'.",
                    param=f"{param_p}.name",
                    dialect=dialect,
                )
            seen_names.add(name)

        if qtype == "predicate":
            questions.append(
                NormalizedQuestion(qtype="predicate", instructions=instructions.strip(), name=name)
            )
        elif qtype == "choice":
            raw_choices = q.get("choices")
            if not isinstance(raw_choices, list) or not (1 <= len(raw_choices) <= 255):
                raise EdithAPIError(
                    400,
                    "invalid_request",
                    f"{param_p}.choices must be an array of 1 to 255 options.",
                    param=f"{param_p}.choices",
                    dialect=dialect,
                )
            seen_vals: set[tuple[str, Any]] = set()
            opts: list[ChoiceOption] = []
            for c_idx, c in enumerate(raw_choices):
                if not isinstance(c, dict) or "value" not in c:
                    raise EdithAPIError(
                        400,
                        "invalid_request",
                        f"{param_p}.choices[{c_idx}] must be an object with 'value'.",
                        param=f"{param_p}.choices[{c_idx}]",
                        dialect=dialect,
                    )
                extra_c = set(c.keys()) - {"value", "description"}
                if extra_c:
                    bad = sorted(extra_c)[0]
                    raise EdithAPIError(
                        400,
                        "invalid_request",
                        f"Unknown field '{bad}' in choice option.",
                        param=f"{param_p}.choices[{c_idx}].{bad}",
                        dialect=dialect,
                    )
                val = c["value"]
                if not isinstance(val, (str, bool)) or (isinstance(val, str) and not val.strip()):
                    raise EdithAPIError(
                        400,
                        "invalid_request",
                        f"{param_p}.choices[{c_idx}].value must be a non-empty string or boolean.",
                        param=f"{param_p}.choices[{c_idx}].value",
                        dialect=dialect,
                    )
                key = (type(val).__name__, val)
                if key in seen_vals:
                    raise EdithAPIError(
                        400,
                        "invalid_request",
                        f"Duplicate choice value '{val}'.",
                        param=f"{param_p}.choices[{c_idx}].value",
                        dialect=dialect,
                    )
                seen_vals.add(key)
                desc = c.get("description", "")
                if desc is not None and not isinstance(desc, str):
                    raise EdithAPIError(
                        400,
                        "invalid_request",
                        f"{param_p}.choices[{c_idx}].description must be a string.",
                        param=f"{param_p}.choices[{c_idx}].description",
                        dialect=dialect,
                    )
                opts.append(ChoiceOption(value=val, description=desc or ""))
            questions.append(
                NormalizedQuestion(
                    qtype="choice", instructions=instructions.strip(), name=name, choices=opts
                )
            )
        else:
            raw_levels = q.get("levels")
            if not isinstance(raw_levels, list) or not (2 <= len(raw_levels) <= 10):
                raise EdithAPIError(
                    400,
                    "invalid_request",
                    f"{param_p}.levels must be an array of 2 to 10 ordered levels.",
                    param=f"{param_p}.levels",
                    dialect=dialect,
                )
            lvls: list[ScoreLevel] = []
            for l_idx, lv in enumerate(raw_levels):
                if not isinstance(lv, dict) or not isinstance(lv.get("label"), str) or not lv["label"].strip():
                    raise EdithAPIError(
                        400,
                        "invalid_request",
                        f"{param_p}.levels[{l_idx}] must be an object with non-empty 'label'.",
                        param=f"{param_p}.levels[{l_idx}]",
                        dialect=dialect,
                    )
                extra_l = set(lv.keys()) - {"label", "description"}
                if extra_l:
                    bad = sorted(extra_l)[0]
                    raise EdithAPIError(
                        400,
                        "invalid_request",
                        f"Unknown field '{bad}' in score level.",
                        param=f"{param_p}.levels[{l_idx}].{bad}",
                        dialect=dialect,
                    )
                desc = lv.get("description", "")
                if desc is not None and not isinstance(desc, str):
                    raise EdithAPIError(
                        400,
                        "invalid_request",
                        f"{param_p}.levels[{l_idx}].description must be a string.",
                        param=f"{param_p}.levels[{l_idx}].description",
                        dialect=dialect,
                    )
                lvls.append(ScoreLevel(label=lv["label"].strip(), description=desc or ""))
            questions.append(
                NormalizedQuestion(
                    qtype="score", instructions=instructions.strip(), name=name, levels=lvls
                )
            )

    return NormalizedDecisionRequest(
        dialect=dialect,
        model=model,
        raw_input=body["input"],
        top_level_images=None,
        questions=questions,
        service_tier=service_tier,
        background=background,
    )


def _parse_jev_request(
    body: dict[str, Any],
    model: str,
    service_tier: str,
    background: bool,
) -> NormalizedDecisionRequest:
    if "state" not in body or body["state"] is None:
        raise EdithAPIError(422, "invalid_request", "'state' is required.", param="state", dialect="jev")
    raw_q = body.get("questions")
    if not isinstance(raw_q, dict) or not (1 <= len(raw_q) <= 128):
        raise EdithAPIError(
            422,
            "invalid_request",
            "'questions' must be an object map of 1 to 128 questions.",
            param="questions",
            dialect="jev",
        )
    top_images: list[str] | None = None
    if "images" in body and body["images"] is not None:
        if not isinstance(body["images"], list) or not all(isinstance(x, str) for x in body["images"]):
            raise EdithAPIError(
                422,
                "invalid_image",
                "'images' must be an array of base64 strings.",
                param="images",
                dialect="jev",
            )
        top_images = body["images"]

    questions: list[NormalizedQuestion] = []
    for name, q in raw_q.items():
        if not isinstance(q, dict):
            raise EdithAPIError(
                422, "invalid_request", f"questions.{name} must be an object.", param=f"questions.{name}", dialect="jev"
            )
        qtype = q.get("type")
        instructions = q.get("instructions") or q.get("criteria_text") or ""
        if not isinstance(instructions, str) or not instructions.strip():
            raise EdithAPIError(
                422,
                "invalid_request",
                f"questions.{name}.instructions is required.",
                param=f"questions.{name}.instructions",
                dialect="jev",
            )
        if qtype in ("noul", "predicate"):
            crit = q.get("criteria")
            inst = f"{instructions.strip()} ({crit})" if isinstance(crit, str) and crit.strip() else instructions.strip()
            questions.append(NormalizedQuestion(qtype="predicate", instructions=inst, name=name))
        elif qtype == "choice":
            crit = q.get("criteria")
            if not isinstance(crit, dict) or not (1 <= len(crit) <= 255):
                raise EdithAPIError(
                    422,
                    "invalid_request",
                    f"questions.{name}.criteria must be a map of 1 to 255 options.",
                    param=f"questions.{name}.criteria",
                    dialect="jev",
                )
            opts = [ChoiceOption(value=k, description=str(v or "")) for k, v in crit.items()]
            questions.append(
                NormalizedQuestion(qtype="choice", instructions=instructions.strip(), name=name, choices=opts)
            )
        elif qtype == "score":
            crit = q.get("criteria")
            if not isinstance(crit, list) or not (2 <= len(crit) <= 10):
                raise EdithAPIError(
                    422,
                    "invalid_request",
                    f"questions.{name}.criteria must be an ordered array of 2 to 10 level labels.",
                    param=f"questions.{name}.criteria",
                    dialect="jev",
                )
            lvls = [
                ScoreLevel(label=x["label"], description=x.get("description", ""))
                if isinstance(x, dict)
                else ScoreLevel(label=str(x))
                for x in crit
            ]
            questions.append(
                NormalizedQuestion(qtype="score", instructions=instructions.strip(), name=name, levels=lvls)
            )
        else:
            raise EdithAPIError(
                422,
                "invalid_request",
                f"questions.{name}.type must be 'noul', 'choice', or 'score'.",
                param=f"questions.{name}.type",
                dialect="jev",
            )

    return NormalizedDecisionRequest(
        dialect="jev",
        model=model,
        raw_input=body["state"],
        top_level_images=top_images,
        questions=questions,
        service_tier=service_tier,
        background=background,
    )


def _parse_sglang_request(
    body: dict[str, Any],
    model: str,
    service_tier: str,
    background: bool,
) -> NormalizedDecisionRequest:
    if "input" not in body or body["input"] is None:
        raise EdithAPIError(400, "invalid_request", "'input' is required.", param="input", dialect="sglang")
    if "images" in body:
        raise EdithAPIError(
            400,
            "invalid_request",
            "Pass images inside 'input' parts on SGLang Decisions, not as top-level 'images'.",
            param="images",
            dialect="sglang",
        )
    raw_q = body.get("questions")
    if not isinstance(raw_q, list) or not (1 <= len(raw_q) <= 128):
        raise EdithAPIError(
            400,
            "invalid_request",
            "'questions' must be an array of 1 to 128 questions.",
            param="questions",
            dialect="sglang",
        )
    seen_ids: set[str] = set()
    questions: list[NormalizedQuestion] = []
    for idx, q in enumerate(raw_q):
        if not isinstance(q, dict):
            raise EdithAPIError(
                400, "invalid_request", f"questions[{idx}] must be an object.", param=f"questions[{idx}]", dialect="sglang"
            )
        qid = q.get("id") or q.get("name") or f"q_{idx}"
        if not isinstance(qid, str) or qid in seen_ids:
            raise EdithAPIError(
                400, "invalid_request", f"Invalid or duplicate question id '{qid}'.", param=f"questions[{idx}].id", dialect="sglang"
            )
        seen_ids.add(qid)
        qtype = q.get("type")
        inst = q.get("question") or q.get("instructions")
        if not isinstance(inst, str) or not inst.strip():
            raise EdithAPIError(
                400,
                "invalid_request",
                f"questions[{idx}].question must be a non-empty string.",
                param=f"questions[{idx}].question",
                dialect="sglang",
            )
        if qtype in ("yes_no", "predicate"):
            questions.append(NormalizedQuestion(qtype="predicate", instructions=inst.strip(), name=qid))
        elif qtype == "choice":
            raw_opts = q.get("options") or q.get("choices")
            if not isinstance(raw_opts, list) or not (1 <= len(raw_opts) <= 255):
                raise EdithAPIError(
                    400,
                    "invalid_request",
                    f"questions[{idx}].options must have 1 to 255 items.",
                    param=f"questions[{idx}].options",
                    dialect="sglang",
                )
            opts = []
            for o in raw_opts:
                if isinstance(o, dict):
                    val = o.get("name") if "name" in o else o.get("value")
                    opts.append(ChoiceOption(value=val, description=str(o.get("description", ""))))
                else:
                    opts.append(ChoiceOption(value=str(o)))
            questions.append(NormalizedQuestion(qtype="choice", instructions=inst.strip(), name=qid, choices=opts))
        elif qtype == "score":
            raw_lvls = q.get("levels")
            if not isinstance(raw_lvls, list) or not (2 <= len(raw_lvls) <= 10):
                raise EdithAPIError(
                    400,
                    "invalid_request",
                    f"questions[{idx}].levels must have 2 to 10 items.",
                    param=f"questions[{idx}].levels",
                    dialect="sglang",
                )
            lvls = [
                ScoreLevel(label=lv["label"], description=str(lv.get("description", "")))
                if isinstance(lv, dict)
                else ScoreLevel(label=str(lv))
                for lv in raw_lvls
            ]
            questions.append(NormalizedQuestion(qtype="score", instructions=inst.strip(), name=qid, levels=lvls))
        else:
            raise EdithAPIError(
                400,
                "invalid_request",
                f"questions[{idx}].type must be 'yes_no', 'choice', or 'score'.",
                param=f"questions[{idx}].type",
                dialect="sglang",
            )

    return NormalizedDecisionRequest(
        dialect="sglang",
        model=model,
        raw_input=body["input"],
        top_level_images=None,
        questions=questions,
        service_tier=service_tier,
        background=background,
    )


def format_decision_response(
    decision_id: str,
    dialect: str,
    model: str,
    service_tier: str,
    answers: list[NormalizedAnswer],
    input_tokens: int,
    cached_tokens: int,
    image_tokens: int,
    cost_usd: float,
    usage_detail: dict[str, Any] | None = None,
    timing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if dialect == "jev":
        ans_map: dict[str, Any] = {}
        for idx, a in enumerate(answers):
            key = a.name or f"q_{idx}"
            if a.qtype == "predicate":
                ans_map[key] = {"type": "noul", "noul": round(float(a.probability or 0.0), 4)}
            elif a.qtype == "choice":
                ans_map[key] = {
                    "type": "choice",
                    "choice": a.choice,
                    "probabilities": {str(p["value"]): p["probability"] for p in a.probabilities},
                    "confidence": a.confidence,
                }
            else:
                ans_map[key] = {
                    "type": "score",
                    "score": a.score,
                    "probabilities": {str(p["value"]): p["probability"] for p in a.probabilities},
                    "legend": {str(p["value"]): p["label"] for p in a.probabilities},
                    "confidence": a.confidence,
                }
        usage_obj: dict[str, Any] = {
            "input_tokens": input_tokens,
            "output_tokens": 0,
            "total_tokens": input_tokens,
        }
        if image_tokens > 0:
            usage_obj["image_tokens"] = image_tokens
        res = {
            "id": decision_id,
            "object": "systemone.decision",
            "model": model,
            "service_tier": service_tier,
            "answers": ans_map,
            "usage": usage_obj,
        }
        if timing:
            res["timing"] = timing
        return res

    if dialect == "sglang":
        ans_map = {}
        for idx, a in enumerate(answers):
            key = a.name or f"q_{idx}"
            if a.qtype == "predicate":
                p = round(float(a.probability or 0.0), 4)
                ans_map[key] = {
                    "type": "yes_no",
                    "probabilities": {"yes": p, "no": round(1.0 - p, 4)},
                }
            elif a.qtype == "choice":
                ans_map[key] = {
                    "type": "choice",
                    "choice": a.choice,
                    "probabilities": {str(p["value"]): p["probability"] for p in a.probabilities},
                    "confidence": a.confidence,
                }
            else:
                ans_map[key] = {
                    "type": "score",
                    "score": a.score,
                    "probabilities": a.probabilities,
                    "confidence": a.confidence,
                }
        usage_obj = {
            "prompt_tokens": input_tokens,
            "completion_tokens": 0,
            "total_tokens": input_tokens,
        }
        if image_tokens > 0:
            usage_obj["prompt_tokens_details"] = {"image_tokens": image_tokens}
        res = {
            "id": decision_id,
            "object": "decision",
            "model": model,
            "service_tier": service_tier,
            "answers": ans_map,
            "usage": usage_obj,
        }
        if timing:
            res["timing"] = timing
        return res

    # Canonical OpenAI Decisions (& OpenRouter Decisions)
    out_answers: list[dict[str, Any]] = []
    for a in answers:
        item: dict[str, Any] = {"type": a.qtype}
        if a.name is not None:
            item["name"] = a.name
        if a.qtype == "predicate":
            item["probability"] = round(float(a.probability or 0.0), 4)
        elif a.qtype == "choice":
            item["choice"] = a.choice
            item["probabilities"] = a.probabilities
            item["confidence"] = round(float(a.confidence or 0.0), 4)
        else:
            item["score"] = round(float(a.score or 0.0), 4)
            item["probabilities"] = a.probabilities
            item["confidence"] = round(float(a.confidence or 0.0), 4)
        out_answers.append(item)

    details: dict[str, Any] = {
        "cached_tokens": cached_tokens,
        "cache_write_tokens": 0,
    }
    if image_tokens > 0:
        details["image_tokens"] = image_tokens

    usage_payload: dict[str, Any] = {
        "input_tokens": input_tokens,
        "input_tokens_details": details,
        "output_tokens": 0,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": input_tokens,
    }
    if dialect == "openrouter":
        usage_payload["cost"] = round(cost_usd, 8)
    if usage_detail:
        usage_payload.update(usage_detail)

    payload: dict[str, Any] = {
        "id": decision_id,
        "object": "decision",
        "model": model,
        "service_tier": service_tier,
        "answers": out_answers,
        "usage": usage_payload,
    }
    if dialect == "openrouter":
        payload["provider"] = "open-edith"
    if timing:
        payload["timing"] = timing
    return payload
