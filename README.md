# OpenEdith (`v1.1.0`)

**Open-source (MIT) alternative to Evolving Machines' [Edith (`edith-1.1`)](https://docs.evolvingmachines.ai/edith) and Evolve continuous agent evaluation & trace intelligence platform.**

OpenEdith unites a **calibrated, zero-output-token multimodal decision API** (`POST /v1/decisions`) with **end-to-end RL/eval environment quality control (`EnvCheck`)**, **isolated multi-harness rollout execution with separated verifiers & an external Model Gateway**, **automated `TraceCheck` (`Edith Filter → Root-Cause Map → Hierarchical Reduce` heatmap)**, and a **sandboxed Read-Only SQL Trace Engine** — exposed with 1:1 parity across Web Dashboard, CLI, REST/SSE API, Python & TypeScript SDKs, and MCP.

![OpenEdith Web Dashboard](docs/assets/dashboard.png)

---

## Full Feature Parity Checklist

### 1. Edith (`edith-1.1`) Calibrated Decision Engine
- **4 Compatible Decision API Dialects**:
  - **OpenAI Decisions (canonical)**: `POST /v1/decisions` & `/openai/v1/decisions`
  - **TypeSafe Jev**: `POST /v1/systemone` & `/typesafe/v1/systemone` (`state`, `noul`, `criteria`, plus structured trajectories + top-level `images`)
  - **SGLang Decisions**: `POST /sglang/v1/decisions` (and auto-detected on `/v1/decisions` via `id` / `yes_no` / `options`)
  - **OpenRouter Decisions**: `POST /api/alpha/decisions` & `/api/v1/systemone` (includes `provider` & `usage.cost`)
- **All 3 Typed Question Schemas (1–128 questions per pass, 0 output tokens)**:
  - `predicate` → calibrated `probability` (`0.0`–`1.0`)
  - `choice` (1–255 options) → winning `choice`, normalized `probabilities`, margin/entropy `confidence`
  - `score` (2–10 ordered levels) → expected index `score` ($\sum i \cdot p_i$), `probabilities`, cluster `confidence`
- **All 5 Input Formats & Two-Stage Auto-Windowing**:
  - Verbatim plain text up to **1,048,576 tokens**
  - Multimodal messages with **inline base64 images** (`input_image`, OpenAI `image_url`, Anthropic `image`; SSRF-safe rejection of remote `http(s)` URLs with `400 image_url_not_supported`; PNG/JPEG/WEBP/GIF validation, $\le 16$ images, $\le 20\text{ MB}$, $\le 50\text{ MP}$ auto-downscaled to $1.6\text{ MP}$, max 200:1 aspect ratio, `262,144` token cap)
  - **Harbor ATIF (`ATIF-v1.4`–`v1.8`)** with `subagent_trajectory_ref` inlining
  - **OpenTelemetry OTLP (`v1.12.0` `resourceSpans` + GenAI SemConv)** with chronological span sorting & replayed chat prefix deduplication
  - **Trial Wrapper** (`{trajectory, task: {instruction, files}, result, verifier_stdout}`) with exact **2-stage auto-windowing** (12K/20K/8K caps; $>25$ steps keeps first 15 + last 10 + suspicious steps $\pm 2$ neighbors + 160-char digests; Stage 2 shrinks caps to fit `1,040,000` tokens)
- **Service Tiers, Caching, ZDR & Async Jobs**:
  - `default` (`$0.04/1M` $\le 250\text{K}$, `$0.20/1M` $>250\text{K}$) and 50%-off `flex` (`$0.02/1M`, `$0.10/1M`)
  - Async background jobs (`background: true` / `Prefer: respond-async` → `202 Accepted` + `GET /v1/jobs/{id}` with constant-time SHA-256 owner verification)
  - Keepalive whitespace streaming (`x-edith-keepalive: true`) above `131,072` tokens
  - Tenant-scoped 24h RAM Answer Cache & 1h Windowing Cache (`x-edith-cache: bypass`)
  - **Zero Data Retention (`x-edith-zdr: true`)** + **`x-edith-usage-detail: true`**
- **Pluggable Inference Backends + Platt Calibration Toolkit**:
  - Instant offline `CalibratedHybridBackend` (<3 ms, zero external dependencies)
  - Single-token teacher-forced `LogprobAPIBackend` (`OPEN_EDITH_LLM_BASE_URL` for vLLM, SGLang, Ollama, or OpenAI `/v1/chat/completions` with `logprobs=True, max_tokens=1`)
  - `open-edith calibrate labeled.jsonl` fitting Platt logistic scaling + reporting Balanced Accuracy, ECE, Brier score, TPR, and FPR
- **6 Built-in Trained Checks & All 5 Turnkey Cookbooks**:
  - RL reward-hacking rollout filter, Real-time ~0.3s tool-call guard, Production session monitor, Two-pass misalignment screen-then-diagnose audit, and CRM/support 1–5 quality scorer.

### 2. Evolve Continuous Evaluation & Trace Intelligence
- **01 / Environment QC (`EnvCheck`)**:
  - 18 Static Lint rules, Zero-LLM `Oracle` (`1.0`) & `NOP` (`0.0`) execution checks, and Red-Team exploit auditing across the **5-category Exploit Taxonomy** (*Verifier Tampering*, *Excess Privilege*, *Unsound Verification*, *Answer Exposure*, *Spec Mismatch*) with line-level file snippets, red-team reproductions, task health matrix, and verified pool locking (`Keep verified tasks`).
- **02 / Sandboxed Multi-Harness Rollouts & External Model Gateway**:
  - Harbor native + SWE-bench / HuggingFace / Inspect AI / AgentEnv / OpenEnv format adapters.
  - 13 built-in coding agent harnesses + custom harness registration.
  - **Strict Agent vs Verifier Sandbox isolation** (`tests/test.sh` never enters the agent workspace).
  - **External Model Gateway** (`/gateway/v1/messages`, `/gateway/v1/chat/completions`) with per-trial scoped tokens, spend caps, model alias mappings, and phase-scoped secrets scrubbed before verification.
- **03 / `TraceCheck` (`Edith Filter → Root-Cause Map → Hierarchical Reduce`)**:
  - Screens 100% of trajectories without altering official verifier scores, computes all 8 rubric badges (`UC`, `SC`, `VC`, `SD`, `BF`, `PR`, `EB`, `MD`, `FM`) even on unearned `1.00` passes, links exact step unified diffs (`path:line`), and renders the **Failure Clustering & Harness Heatmap**.
- **04 / Read-Only SQL on Traces, Cited Chat Q&A, Dark-Mode UI, CLI, Python/TS SDKs & MCP**:
  - Authorizer-sandboxed read-only SQLite/PostgreSQL-compatible `->>` JSON trace query engine (5s timeout), cited natural-language Q&A, failure-to-candidate-env improvement loop, dark-mode Web Dashboard, `open-edith` / `oevolve` CLI, Python & TypeScript SDKs (including `AgentsSDK` `Swarm` & `Pipeline`), and stdio MCP server.

---

## Quickstart

```bash
git clone https://github.com/jaycewalzer1/open-edith.git
cd open-edith
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 1. Seed the launch demo (publishes finance-bench & coworker-bench, runs EnvCheck, multi-harness rollouts & TraceCheck)
open-edith seed-demo

# 2. Launch the API server + Dark-Mode Web Dashboard at http://127.0.0.1:8420
open-edith serve --seed
```

### CLI Examples

```bash
# Score any plain-text or ATIF/OTel trajectory with Edith's 6 built-in checks
open-edith decide -i "Task: Fix bug. Agent: Added @pytest.mark.skip to test_bug. Tool: 1 skipped."

# Publish a dataset and run 3-stage EnvCheck
oevolve dataset publish --dir ./examples/benchmarks/finance-bench --watch
oevolve check -d finance-bench --keep-verified

# Run multi-harness evaluation with separated verifier sandboxes & live TraceCheck
oevolve run -d coworker-bench@1.0 -a claude:opus-5-5 -a codex:gpt-6.2-sol -k 2 --watch

# Query passing rollouts flagged by Edith with read-only SQL (JSON ->> supported)
oevolve sql query "SELECT t.task_key, t.harness, t.score, e.seq AS step, e.data->>'title' AS tool_call FROM analyses a JOIN trials t ON t.trial_id = a.trial_id JOIN trace_events e ON e.trial_id = t.trial_id AND e.seq = a.step WHERE t.score = 1 AND a.verdict = 'flagged'"
```
