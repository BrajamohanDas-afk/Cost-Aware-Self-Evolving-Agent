# Cost-Aware Self-Evolving Agent — Project Process & Design Document

> **Status:** planning complete, no code written yet.
> **Created:** 2026-12-14
> **Blueprint:** `../../5 Self-Improving AI Agent Projects.md` → Project 1
> **Paper:** HarnessWorld — *Learning to Look Ahead for Efficient Recursive Self-Improvement of Agent Harnesses* (arXiv:2612.15249, 09 Dec 2026)
> **Paper URL:** https://arxiv.org/html/2612.15249v1

---

## Table of contents

1. [One-paragraph pitch](#1-one-paragraph-pitch)
2. [Problem the project solves](#2-problem-the-project-solves)
3. [What the paper actually does](#3-what-the-paper-actually-does)
4. [Decision log (frozen)](#4-decision-log-frozen)
5. [Scope: what we build, what we don't](#5-scope-what-we-build-what-we-dont)
6. [Deviations from the paper (declared up front)](#6-deviations-from-the-paper-declared-up-front)
7. [Architecture](#7-architecture)
8. [Repository layout](#8-repository-layout)
9. [Tech stack (complete)](#9-tech-stack-complete)
10. [Models, routing, and cost plan](#10-models-routing-and-cost-plan)
11. [The harness and the edit contract](#11-the-harness-and-the-edit-contract)
12. [Benchmarks and grading](#12-benchmarks-and-grading)
13. [The evolution round (exact protocol)](#13-the-evolution-round-exact-protocol)
14. [World model and online learning](#14-world-model-and-online-learning)
15. [Metrics and definitions](#15-metrics-and-definitions)
16. [Database schema](#16-database-schema)
17. [Dashboard](#17-dashboard)
18. [CLI and planned commands](#18-cli-and-planned-commands)
19. [Build phases and milestones](#19-build-phases-and-milestones)
20. [Definition of done](#20-definition-of-done)
21. [Risks and mitigations](#21-risks-and-mitigations)
22. [Open questions (non-blocking)](#22-open-questions-non-blocking)
23. [Working agreement](#23-working-agreement)
24. [Glossary](#24-glossary)

---

## 1. One-paragraph pitch

Most self-improving agents waste money: for every candidate edit to their harness they run the
entire evaluation suite, even for edits that are obviously broken. This project builds a
**world-model lookahead** in front of that evaluation. A cheap predictor estimates what each
candidate edit would do to the agent's behavior and score; only the first edit of the
highest-value predicted path is actually executed. The predictor learns from every real result,
accepted or rejected. The deliverable is a working 10-round evolution loop on HumanEval + Spider
with a live dashboard proving, from its own logs, that it spent far fewer executions and dollars
than exhaustive search — and that its predictions track reality.

---

## 2. Problem the project solves

Normally, testing whether one harness edit works costs a full benchmark run. With `K` candidates
per round and `R` rounds, exhaustive search costs roughly `K × R × tasks` executions, most of
them on edits that had no chance.

The project's claim, measured from its own ledger:

- **Execution savings** — real scored executions vs. what exhaustive search would have run.
- **Dollar savings** — measured API spend vs. the same baseline estimate.
- **Prediction quality** — MAE between predicted and actual score (does the filter actually work?).
- **No quality collapse** — the retained harness should still improve, not just spend less.

This is the thesis: *lookahead is cheaper than evaluation, and its mistakes are learnable.*

---

## 3. What the paper actually does

State at evolution round `t`:

```
S_t = (H_t, B_t, O_t)
```

| Symbol | Meaning |
| --- | --- |
| `H_t` | the harness: the software layer that governs the agent (prompts, workflow, policies) |
| `B_t` | natural-language summary of how the agent behaved on held-in tasks |
| `O_t` | score on held-in tasks |

Round procedure from the paper:

1. Run the task agent under `H_t` on **held-in** tasks → score `O_t` + execution traces.
2. **Behavior Descriptor** summarizes traces into `B_t`.
3. **Proposer** (fixed model) reads `(task domain C_X, S_t)` and emits up to `K=4` candidate edits.
   Invalid and duplicate edits are removed.
4. **Apply** is deterministic: `H_{t+1}^k = Apply(H_t, ΔH_t^k)`.
5. **World Model** predicts `(B̂, Ô) = W_θ(C_X, S_t, ΔH_t^k)` with no real execution.
6. **Multi-step lookahead**: for each candidate, the Proposer writes a follow-up edit conditioned
   on the *predicted* successor state; the World Model predicts again. Each path is scored by a
   weighted average of predicted held-in scores.
7. Only the **first edit of the highest-scoring path** is executed on held-in + held-out tasks.
8. **Acceptance (two-split non-regression):** accept iff `q_in(new) ≥ q_in(old)` **and**
   `q_out(new) ≥ q_out(old)`, with at least one strict inequality. Otherwise keep the old harness.
   A rejected edit does not trigger evaluation of the next candidate.
9. Both accepted and rejected transitions are added to the experience set, and the World Model is
   updated. In the paper this is a gradient update (LoRA); in this build it is in-context memory
   plus residual calibration (see §6).
10. Repeat for `T=10` rounds.

Paper results (for context, not our targets): −62.5% scored executions and −44.2% GPU-hours on
AppWorld; it still beat full evaluation on final score. Selection quality is reported with
**regret, Hit@1, Spearman ρ, MAE** (Table 2).

---

## 4. Decision log (frozen)

Two grilling rounds. These decisions are final unless explicitly reopened.

### Round 1

| # | Decision | Answer |
| --- | --- | --- |
| R1-Q1 | Model stack | Hybrid: OpenRouter for complex work, local Ollama for small work (refined in R2-Q3) |
| R1-Q2 | Benchmark | **HumanEval + Spider** (professional evals), not a hand-rolled question set |
| R1-Q3 | Paper → code | Map every paper component to a module; documented in §7 |
| R1-Q4 | World model | **(c)** LLM predictor now, trained model later behind a flag |
| R1-Q5 | Cost accounting | **(a)** full ledger: tokens, USD, executions, prediction error |
| R1-Q6 | Interface | **(b)** dashboard, not CLI-only |
| R1-Q7 | Runtime | Superseded by R2-Q7 (uv + Postgres + FastAPI) |

### Round 2

| # | Decision | Answer |
| --- | --- | --- |
| R2-Q1 | Editable harness surface | **(a)** declarative JSON harness, validated JSON-patch edits |
| R2-Q2 | Online WM learning | **(a)** in-context transitions + residual calibration |
| R2-Q3 | Local model role | **(a)** OpenRouter cheap model for task agent, OpenRouter strong model for proposer/WM, local `gemma2:2b` for small jobs. Hard spend cap **$3** |
| R2-Q4 | Benchmark shape | **(a)** 30 held-in + 20 held-out per benchmark, 1 rollout, `K=4`, `D=2`, 10 rounds |
| R2-Q5 | Grading sandbox | **(a)** Docker container per generated-code task, no network |
| R2-Q6 | Dashboard stack | **(a)** FastAPI + Jinja2 + HTMX + Chart.js |
| R2-Q7 | Postgres hosting | **(a)** Docker Compose Postgres on port **5433** |

### Other settled decisions

- **No LangChain, no LangGraph.** Raw `openai` SDK + our own planner. Reason: the paper's loop is a
  small deterministic state machine with a dynamic tree; a graph framework adds abstraction and
  hides the exact prompts/diffs the experiment is about.
- **One paid model** for all paid roles, with `STRONG_MODEL` as an env-var swap.
- **Prompt cache** table so development reruns are free.
- **`DRY_RUN=1`** mode with fake model + tiny smoke benchmark so the loop can be tested at $0.

### Environment facts discovered

| Fact | Value |
| --- | --- |
| Python | 3.12.10 and 3.14.2 installed |
| `uv` | installed (`C:\Users\Braju\.local\bin\uv.exe`) |
| Docker | installed and daemon running, v29.7.2 |
| Postgres | local Windows service **PostgreSQL 18 running on 5432** (not on PATH) |
| Node / npm | installed (not needed for the chosen dashboard stack) |
| Ollama | running, **only model: `gemma2:2b`** |
| `OPENROUTER_API_KEY` | present |
| `GOOGLE_API_KEY` | present (Gemini, unused for now) |
| OpenAI / Anthropic / DeepSeek keys | absent |

---

## 5. Scope: what we build, what we don't

**In scope**

- Declarative harness JSON with validated edits.
- HumanEval (Python) + Spider (SQL) loaders, fixed 30/20 split per benchmark.
- Docker-sandboxed HumanEval grading; read-only SQLite grading for Spider.
- Task agent, Behavior Descriptor, Proposer, World Model, depth-2 planner.
- Online WM memory + residual calibration.
- Two-split non-regression acceptance and harness retention.
- Full ledger: LLM calls, task runs, predictions, transitions.
- FastAPI + HTMX dashboard with live round progress.
- CLI runner, `report.md` export, dry-run mode, budget guard, prompt cache.
- Tests for harness diff application, split integrity, metrics math, and a dry-run end-to-end loop.

**Out of scope (named so nobody assumes it)**

- Fine-tuning / LoRA training (paper does this; we approximate).
- Model routing evolution and a living component pool (that is Project 2).
- Self-rewriting orchestration scripts (Project 3).
- Auth, multi-user support, cloud deployment.
- Celery/Redis/queues. A single background asyncio task is enough.
- Arbitrary harness *code* rewriting. Phase 2 flag, not MVP.

---

## 6. Deviations from the paper (declared up front)

These go in the final report so the comparison is honest.

| Paper | This build | Why |
| --- | --- | --- |
| World Model updated with LoRA gradients | In-context recent transitions + residual bias calibration | No fine-tuning endpoint for the chosen models; this is the paper's own "In-Context Memory WM" baseline, upgraded with calibration |
| `K=4`, `D=3–4`, `T=10` | `K=4`, `D=2`, `T=10` | Blueprint specifies a 2-step tree; keeps cost and latency low |
| 2 rollouts per task | 1 rollout | Cost; single-attempt pass rate is the metric |
| AppWorld / ScienceWorld (interactive) | HumanEval / Spider (single-shot) | Chosen professional, deterministic benchmarks; the lookahead mechanism is benchmark-agnostic |
| Primary metric: TGC / Mean Final Score | Primary metric: **pass rate (execution accuracy)** | Single-shot tasks do not have multi-step goal completion |
| Held-in 90 / held-out 57 etc. | 30 / 20 per benchmark | Scaled reproduction; still enough for a 10-round signal |
| Regret & Hit@1 on shared candidate pools | Live run logs prediction error per round; optional `--audit` mode evaluates all `K` candidates on held-in to compute regret/Hit@1 | Computing regret live would require exhaustive evaluation, defeating the purpose |

---

## 7. Architecture

### 7.1 Control flow

```
                 ┌─────────────────────────────┐
                 │  Dashboard (FastAPI + HTMX) │
                 └──────────────┬──────────────┘
                                │ reads/writes
                 ┌──────────────▼──────────────┐
                 │        PostgreSQL           │
                 │ runs, rounds, harnesses,    │
                 │ predictions, llm_calls,     │
                 │ task_runs, transitions      │
                 └──────────────▲──────────────┘
                                │ ledger writes
┌──────────────┐    ┌───────────┴────────────┐
│ CLI runner   │───▶│      evolve.py         │
└──────────────┘    │  (round orchestration) │
                    └──┬────┬────┬────┬───────┘
                       │    │    │    │
             ┌─────────▼┐ ┌─▼──┐ ┌▼─────────┐ ┌▼────────────┐
             │task_agent│ │prop│ │world_model│ │  planner    │
             └────┬─────┘ └────┘ └────┬──────┘ └─────────────┘
                  │                   │
        ┌─────────▼────────┐   ┌──────▼──────────┐
        │ benchmarks.py    │   │ transitions     │
        │ HumanEval+Spider │   │ (online memory) │
        └─────────┬────────┘   └─────────────────┘
                  │
        ┌─────────▼─────────┐
        │ Docker grading    │
        │ (no network)      │
        └───────────────────┘
```

### 7.2 Component responsibilities

| Component | File | Responsibility |
| --- | --- | --- |
| Config | `config.py` | env vars, paths, model IDs, budget, round defaults |
| LLM gateway | `llm.py` | OpenRouter + Ollama clients, JSON mode, retries, cache, budget guard, usage ledger |
| Harness | `harness.py` | schema validation, allowed paths, deterministic `apply_diff`, hashing |
| Benchmarks | `benchmarks.py` | load HumanEval/Spider, build 30/20 splits, grade one task |
| Task agent | `task_agent.py` | build prompt from harness, call model, parse answer, retry policy |
| Behavior descriptor | `behavior.py` | summarize traces into `B_t` (local model, template fallback) |
| Proposer | `proposer.py` | propose `K` validated edits; propose follow-ups from predicted states |
| World model | `world_model.py` | predict `(B̂, Ô)`, calibration, transition memory |
| Planner | `planner.py` | build depth-2 paths, score, select root edit |
| Evolve | `evolve.py` | the round loop, acceptance, retention, ledger, live status |
| Metrics | `metrics.py` | pass rate, MAE, Spearman ρ, Hit@1, regret, savings |
| API | `api.py` | FastAPI routes, HTMX fragments, run launcher |
| DB | `db.py` | SQLAlchemy models, session factory, init |

### 7.3 One round, step by step (what the code will do)

1. Read retained harness `H_t` and pre-computed `B_t`, `O_t` from DB.
2. `proposer.propose(K=4)` → validated, deduplicated diffs.
3. `world_model.predict_batch(diffs)` → `(predicted_in, predicted_out, behavior, confidence)` per diff.
4. `proposer.propose_followups(predicted_states)` → one follow-up per candidate (single batched call).
5. `world_model.predict_batch(followups)` → second-step predictions.
6. `planner.score_paths()` with weights `0.7 / 0.3`; pick root edit of the best path.
7. Apply the root edit → candidate harness; store it and the diff.
8. Run the candidate on held-in (30+30) and held-out (20+20) with `task_agent`.
9. Compute actual `q_in`, `q_out`; apply two-split acceptance.
10. Persist round, transition, predictions with realized values, usage rows.
11. Recompute calibration stats and behavior summary for the next round.

---

## 8. Repository layout

Everything lives inside `Cost-Aware Self-Evolving Agent/`.

```
Cost-Aware Self-Evolving Agent/
├─ README.md                      ← overview + quick start
├─ docs/PROJECT.md                ← this document (design + process)
├─ pyproject.toml                 ← uv project, deps, ruff, pytest config
├─ uv.lock
├─ .env.example                   ← keys + tunables, no secrets
├─ .gitignore
├─ docker-compose.yml             ← Postgres 18 on 5433
├─ harnessworld/
│  ├─ __init__.py
│  ├─ config.py
│  ├─ db.py
│  ├─ llm.py
│  ├─ harness.py
│  ├─ benchmarks.py
│  ├─ task_agent.py
│  ├─ behavior.py
│  ├─ proposer.py
│  ├─ world_model.py
│  ├─ planner.py
│  ├─ evolve.py
│  ├─ metrics.py
│  ├─ report.py
│  ├─ cli.py
│  ├─ api.py
│  ├─ harnesses/
│  │  └─ base.json                ← initial harness H_0
│  └─ templates/
│     ├─ base.html
│     ├─ runs.html
│     ├─ run_detail.html
│     ├─ _live.html
│     └─ harness.html
├─ scripts/
│  ├─ fetch_benchmarks.py
│  └─ smoke.py                    ← tiny fake benchmark for dry runs
├─ data/                          ← gitignored: cached benchmarks + sqlite DBs
│  ├─ human_eval/
│  └─ spider/
├─ runs/                          ← gitignored: report exports per run
└─ tests/
   ├─ test_harness.py
   ├─ test_metrics.py
   ├─ test_planner.py
   └─ test_dry_run.py
```

---

## 9. Tech stack (complete)

| Layer | Choice | Notes |
| --- | --- | --- |
| Language | Python 3.12 | Matches the Docker grading image |
| Env / packages | **uv** | `uv sync`, lockfile committed |
| API server | FastAPI + Uvicorn | One app serves API + dashboard |
| Templates | Jinja2 | Server-rendered |
| Frontend interactivity | **HTMX** | Polling fragments, no JS build |
| Charts | **Chart.js** (CDN) | Predicted vs actual, cost, executions |
| Styling | Tailwind via CDN | No build step |
| Validation | Pydantic v2 (with FastAPI) + pydantic-settings | Env + request models |
| DB | **PostgreSQL 18**, Docker container | Port 5433, DB `harnessworld` |
| ORM | SQLAlchemy 2.0 declarative | Sync sessions |
| Driver | psycopg 3 (`psycopg[binary]`) | |
| Migrations | `Base.metadata.create_all()` for MVP; Alembic optional | Keep it lazy |
| LLM client | `openai` Python SDK | OpenAI-compatible endpoints |
| Provider A | OpenRouter (`https://openrouter.ai/api/v1`) | Paid roles |
| Provider B | Ollama (`http://localhost:11434/v1`) | `gemma2:2b`, free roles |
| HTTP client | httpx | Benchmark downloads |
| Retries | tenacity | LLM + download retries |
| Code grading | **Docker** `python:3.12-slim` | `--network none --memory 512m --cpus 1 --pids-limit 64`, 10s timeout |
| SQL grading | stdlib `sqlite3`, read-only URI + `PRAGMA query_only` | No container needed |
| Secrets | `.env` + python-dotenv (read through pydantic-settings) | `.env` gitignored |
| Logging | stdlib `logging`, JSON lines to stdout + file | |
| CLI | stdlib `argparse` | |
| Tests | pytest (+ pytest-asyncio if needed) | |
| Lint / format | ruff | |
| Containers | Docker Compose (db) | App can run locally |
| Reports | `report.md` generated per run | Predicted vs actual, savings, cost |

**Not used:** LangChain, LangGraph, Celery, Redis, Redis Queue, React, Node build, Alembic (MVP),
scipy/statsmodels, pandas.

---

## 10. Models, routing, and cost plan

### 10.1 Prices (pulled live from OpenRouter on 2026-12-14, USD per 1M tokens)

| Model | Input | Output | Context | JSON mode |
| --- | ---: | ---: | ---: | --- |
| `deepseek/deepseek-v4-flash` | 0.09 | 0.18 | 1M | ✅ |
| `qwen/qwen4-35b-a3b` | 0.024 | 0.144 | 1M | ✅ |
| `google/gemini-2.5-flash-lite` | 0.10 | 0.40 | 1M | ✅ |
| `deepseek/deepseek-v4.1-flash` | 0.14 | 0.42 | 1M | ✅ |

Prices change; the app loads a price table from config, never hardcodes cost per call.

### 10.2 Roles

| Role | Provider | Default model | Why |
| --- | --- | --- | --- |
| Task agent | OpenRouter | `deepseek/deepseek-v4-flash` | Highest volume, needs real coding ability |
| Proposer | OpenRouter (`STRONG_MODEL`) | `deepseek/deepseek-v4-flash`, swappable to `deepseek-v4.1-flash` | Writes the edits; quality matters most here |
| World model | OpenRouter | `deepseek/deepseek-v4-flash` | Predictions; same tier, JSON mode required |
| Behavior descriptor | Ollama | `gemma2:2b` | Summarizing traces is small work; free |
| JSON repair | Ollama | `gemma2:2b` | Free fallback; deterministic repair first |

`STRONG_MODEL` and `CHEAP_MODEL` are env vars. Swapping is one line.

### 10.3 Cost estimate for the full run

Volume (30+20 per benchmark × 2 benchmarks = 100 tasks):

- Initial evaluation: 100 task calls.
- 10 rounds × 100 task calls = 1,000.
- Proposer: 2 batched calls/round = 20.
- World model: 2 batched calls/round = 20.
- Behavior: local, $0 (template fallback possible).
- Total paid calls ≈ **1,140**.

At `deepseek-v4-flash` ($0.09 in / $0.18 out), average task call ≈ 900 in + 450 out ≈ $0.00016.
Proposer/WM calls ≈ 3–5k in + 0.6–1.2k out ≈ $0.0005 each.

**Estimated total: $0.15–0.30.** With retries, JSON repair, and dev reruns: **under $0.50**.
Hard cap: **$3.00** (`BUDGET_USD`), enforced before every call.

### 10.4 Cost guards (all required)

1. **Budget guard** — before each request, `SUM(llm_calls.usd)` for the run; abort cleanly at cap.
2. **Prompt cache** — key = `sha256(model + messages + temperature + max_tokens)`; hit = $0.
3. **Role token caps** — task 700, proposal 500, prediction 200, behavior 300.
4. **Batched predictions** — one WM call per lookahead depth, array output.
5. **Compact trace digest** — failures summarized, never raw stdout.
6. **One rollout, 100 tasks** — fixed.
7. **`DRY_RUN=1`** — fake model + 4-task smoke benchmark, $0, runs the whole loop.
8. **Retry budget** — max 2 retries per call, exponential backoff, no retry on 4xx auth errors.

### 10.5 Cost accounting formulas

```
real_executions   = COUNT(task_runs WHERE score IS NOT NULL)
baseline_exec     = 100 (initial) + rounds × K × 100
exec_savings      = 1 - real_executions / baseline_exec

spent_usd         = SUM(llm_calls.usd)
avg_task_cost     = SUM(llm_calls.usd WHERE role='task') / task_calls
baseline_usd      = spent_usd + (baseline_exec - real_executions) × avg_task_cost
usd_savings       = 1 - spent_usd / baseline_usd
```

Both claims come from the ledger, not from assumption.

---

## 11. The harness and the edit contract

### 11.1 Initial harness (`harnesses/base.json`)

```json
{
  "version": 1,
  "system_prompt": "You are a precise coding assistant. Answer with a single fenced code block and nothing else.",
  "hints": [],
  "self_check": false,
  "retry_on_parse_error": true,
  "max_tokens": 700,
  "temperature": 0.2,
  "few_shot": "none"
}
```

### 11.2 Editable paths (everything else is rejected)

| Path | Type | Constraint |
| --- | --- | --- |
| `/system_prompt` | string | 20–2000 chars |
| `/hints` | list[string] | ≤ 5 items, each ≤ 200 chars |
| `/self_check` | bool | adds an internal verification instruction |
| `/retry_on_parse_error` | bool | one retry when parsing fails |
| `/max_tokens` | int | 100–1500 |
| `/temperature` | float | 0.0–1.0 |
| `/few_shot` | enum | `none`, `one`, `compact` |

### 11.3 Diff format

The proposer returns:

```json
{
  "edits": [
    {
      "rationale": "Failures show duplicated logic in edge cases; a checklist should help.",
      "ops": [
        {"op": "replace", "path": "/self_check", "value": true},
        {"op": "add", "path": "/hints/-", "value": "Check empty input, single element, and negative values before answering."}
      ]
    }
  ]
}
```

Rules:

- Only `replace`, `add`, `remove` on the allowed paths.
- `add` to `/hints/-` appends; list length re-validated after every op.
- Any unknown path, wrong type, out-of-range value, or malformed op → **entire edit rejected**.
- Duplicate edits (same canonical JSON after apply) are dropped.
- `version` increments on apply; each harness gets a content hash.

This is the *only* mutation surface in the MVP. No Python code rewriting, no tool registration.

---

## 12. Benchmarks and grading

### 12.1 HumanEval (Python)

- Source: OpenAI HumanEval `HumanEval.jsonl.gz` (public GitHub raw URL, cached in `data/human_eval/`).
- 164 problems; each has a prompt, canonical solution, and `check(candidate)` tests.
- We sample a fixed, seeded subset: **30 held-in + 20 held-out**.
- Grading: write `candidate.py` + `test.py` into a temp dir, run in a fresh container:

```
docker run --rm --network none --memory 512m --cpus 1 --pids-limit 64 \
  -v <tmp>:/work:ro python:3.12-slim python /work/test.py
```

- Score per task: `1.0` if all tests pass, else `0.0`. Timeout 10s → 0.
- The image is pulled once (`docker pull python:3.12-slim`) during setup.

**Why Docker:** the model writes the code; running it on the host hundreds of times is not
acceptable. This is the one place where we do not take the lazy shortcut.

### 12.2 Spider (SQL)

- Source: Spider dataset (question + gold SQL + `db_id`), plus the sqlite database files.
- Acquisition is the main infrastructure risk; see §21. Preferred path: HuggingFace
  `xlangai/spider` files (`train_spider.json`, `database.zip`), cached under `data/spider/`.
- Fixed seed split: **30 held-in + 20 held-out** questions, stratified across databases.
- Grading: execution accuracy — run predicted SQL and gold SQL on a **read-only** sqlite
  connection (`file:...?mode=ro`, `PRAGMA query_only=ON`), compare result multisets.
- Reject non-`SELECT`/`WITH` statements before execution. Timeout 5s. Error → 0.

### 12.3 Split integrity

- Splits are generated once and written to `data/splits.json`, then frozen.
- Every run logs the split hash. The dashboard shows it.
- No held-out task may appear in a prompt, a proposal, or the world-model input.
- A test asserts: `held_in ∩ held_out = ∅` and cardinalities are exactly 30/20 per benchmark.

### 12.4 Score aggregation

```
q_in  = mean(score over 60 held-in tasks)    # 30 HumanEval + 30 Spider
q_out = mean(score over 40 held-out tasks)   # 20 + 20
q_all = (60*q_in + 40*q_out) / 100
```

---

## 13. The evolution round (exact protocol)

Config defaults (env-overridable):

| Parameter | Value |
| --- | --- |
| `ROUNDS` | 10 |
| `K` (candidates/round) | 4 |
| `D` (lookahead depth) | 2 |
| `W1, W2` (path weights) | 0.7, 0.3 |
| `HELD_IN` / `HELD_OUT` per benchmark | 30 / 20 |
| `BUDGET_USD` | 3.00 |
| `TASK_MAX_TOKENS` | 700 |
| Split seed | 20261214 |

Algorithm:

```
H_0 = base harness
evaluate H_0 on held-in -> O_0, B_0 = behavior(traces)

for t in 0..ROUNDS-1:
    edits = proposer(H_t, B_t, O_t)                  # <= K, validated, deduped
    if edits is empty: stop round, keep harness

    pred1 = world_model.predict_batch(H_t, B_t, edits)   # (B̂, Ô)
    followups = proposer.followups(pred1_states)         # one per edit
    pred2 = world_model.predict_batch(predicted states, followups)

    for each candidate k:
        V_k = W1 * pred1[k].in + W2 * pred2[k].in
    k* = argmax V_k
    candidate = apply(H_t, edits[k*])

    q_in_new, q_out_new = evaluate(candidate, held_in, held_out)
    accepted = (q_in_new >= q_in) and (q_out_new >= q_out)
               and (q_in_new > q_in or q_out_new > q_out)

    if accepted: H_{t+1} = candidate; q_in, q_out = new
    else:        H_{t+1} = H_t

    record transition (accepted or not), predictions vs realized
    recompute calibration; B_{t+1} = behavior(latest traces)
```

Details:

- If the proposer returns zero valid edits, the round is recorded as `no_candidate` and the harness
  is retained. This mirrors the paper.
- If a prediction is invalid (unparseable JSON after repair), that path gets value 0 and is
  ineligible; if all are invalid, treat as no candidate.
- A follow-up is not applied to the retained harness; it exists only to value the path.
- The initial harness evaluation counts as executions but not as a round.

---

## 14. World model and online learning

### 14.1 Inputs

```
task domain (benchmark names, task types, answer format)
current harness JSON (canonical)
B_t (<= 120 words)
O_t (q_in, q_out)
candidate diff (canonical JSON)
last N=8 transitions, compact:
  {diff_summary, predicted_in, actual_in, accepted}
```

### 14.2 Output (JSON mode)

```json
{
  "predictions": [
    {
      "predicted_in": 0.63,
      "predicted_out": 0.58,
      "predicted_behavior": "SQL joins fixed; Python edge cases still fail",
      "confidence": 0.55
    }
  ]
}
```

One call returns the array for all candidates at that depth.

### 14.3 Calibration (the "online learning" part)

After each real evaluation, append the transition. Before the next prediction:

```
bias     = mean(actual_in - predicted_in) over all transitions, clipped to [-0.15, 0.15]
calibrated_in = clip(raw_pred_in + bias, 0, 1)
```

- Bias is reported per round; the dashboard shows raw vs calibrated vs actual.
- Out-of-split predictions are recorded and reported, but not used for selection.
- Once **≥ 40 transitions** exist and `WM_MODE=auto`, a tiny ridge regressor may be trained on
  numeric features (round, harness size, diff op counts, last actual) and blended with the LLM
  prediction. This is opt-in, behind a flag, and disabled by default.

### 14.4 Why this is honest

The paper updates the WM with gradients. We cannot. In-context memory is one of the paper's own
baselines; residual calibration is a small, explainable addition. The report will label the
method exactly this way and compare raw vs calibrated error rather than pretending to reproduce
LoRA training.

---

## 15. Metrics and definitions

| Metric | Definition | Where |
| --- | --- | --- |
| `q_in`, `q_out` | pass rate on the held-in / held-out splits | every evaluation |
| Real executions | count of graded task runs | `task_runs` |
| Baseline executions | `100 + rounds*K*100` | computed |
| Execution savings | `1 - real/baseline` | report + dashboard |
| Spent USD | sum of call costs | `llm_calls` |
| Baseline USD | spent + avoided executions × average task cost | report |
| Dollar savings | `1 - spent/baseline` | report |
| MAE | mean absolute error of first-step `predicted_in` vs actual, selected candidates | `predictions` |
| Bias | mean signed prediction error | computed |
| Spearman ρ | rank correlation of predicted vs actual within audit pools | `--audit` only |
| Hit@1 | share of audit pools where the selected edit had the best actual score | `--audit` only |
| Regret | best actual − selected actual, averaged | `--audit` only |
| Acceptance rate | accepted rounds / rounds | `rounds` |
| Round gain | Δ`q_all` per round | `rounds` |

The main run always produces MAE and bias. `--audit K --audit-rounds 1` additionally evaluates all
candidates in one or more rounds to compute Hit@1, ρ, and regret; it is off by default because it
is exactly the cost the project is trying to avoid.

---

## 16. Database schema

Postgres 18, database `harnessworld`, user `harnessworld`, password `harnessworld` (dev only),
port **5433**.

| Table | Key columns |
| --- | --- |
| `runs` | `id`, `created_at`, `status` (`queued/running/done/failed/aborted`), `stage`, `config_json`, `rounds`, `budget_usd`, `spent_usd`, `q_in_start`, `q_out_start`, `q_in_final`, `q_out_final`, `split_hash`, `error` |
| `harnesses` | `id`, `run_id`, `round_idx`, `parent_id`, `json`, `hash`, `diff_json`, `rationale` |
| `rounds` | `id`, `run_id`, `idx`, `parent_harness_id`, `selected_harness_id`, `predicted_in`, `predicted_out`, `actual_in`, `actual_out`, `accepted`, `behavior`, `created_at` |
| `predictions` | `id`, `run_id`, `round_idx`, `candidate_idx`, `depth`, `edit_json`, `predicted_in`, `predicted_out`, `behavior`, `confidence`, `actual_in`, `actual_out` (selected only) |
| `transitions` | `id`, `run_id`, `round_idx`, `diff_json`, `pre_behavior`, `post_behavior`, `predicted_in`, `actual_in`, `predicted_out`, `actual_out`, `accepted` |
| `llm_calls` | `id`, `run_id`, `round_idx`, `role`, `provider`, `model`, `prompt_tokens`, `completion_tokens`, `usd`, `latency_ms`, `cached`, `created_at` |
| `task_runs` | `id`, `run_id`, `round_idx`, `benchmark`, `task_id`, `split`, `score`, `passed`, `error`, `latency_ms` |
| `llm_cache` | `key` (PK), `model`, `response_json`, `created_at` |

Indexes: `(run_id, round_idx)` on rounds/predictions/task_runs/llm_calls; `(run_id, created_at)`.

---

## 17. Dashboard

### 17.1 Pages

| Route | Content |
| --- | --- |
| `GET /` | run list: status, round progress, spend, savings, final score; "New run" form |
| `POST /runs` | start a run in the background (rounds, K, D, budget) |
| `GET /runs/{id}` | run detail: KPI cards, predicted-vs-actual chart, round table, harness timeline, cost breakdown |
| `GET /runs/{id}/live` | HTMX fragment polling every 2s: stage, round x/10, current task progress, spend |
| `GET /runs/{id}/harness/{hid}` | harness JSON + diff + rationale |
| `GET /api/runs/{id}` | JSON status for scripts/tests |
| `GET /runs/{id}/report` | rendered report.md |

### 17.2 KPI cards

- Spent USD / budget
- Real executions vs baseline (savings %)
- Current `q_in` / `q_out` (and delta vs start)
- WM MAE and bias
- Accepted edits count
- Rounds remaining

### 17.3 Charts

1. **Predicted vs actual `q_in`** per round (three lines: raw prediction, calibrated prediction,
   actual).
2. **Cumulative spend** vs the exhaustive baseline estimate.
3. **Executions per round** (real vs baseline).
4. **`q_all` trajectory** with accept/reject markers.

Chart.js with data injected as JSON from the server; HTMX handles refresh. No WebSockets.

### 17.4 Live behavior

`evolve.py` updates `runs.stage` and counters after every meaningful step (`proposing`,
`predicting`, `evaluating in`, `evaluating out`, `accepting`). The live fragment reads those
values; no in-memory state is required, so a page reload always reflects the DB truth.

---

## 18. CLI and planned commands

```
# setup (phase 0)
cd "Cost-Aware Self-Evolving Agent"
uv sync
docker compose up -d db
cp .env.example .env            # add OPENROUTER_API_KEY
uv run python -m harnessworld.cli init-db
uv run python -m harnessworld.cli fetch-data

# zero-cost self-test (phase 5 gate)
uv run python -m harnessworld.cli run --dry-run --rounds 3

# real run (phase 6)
uv run python -m harnessworld.cli run --rounds 10 --k 4 --depth 2 --budget 3

# dashboard
uv run uvicorn harnessworld.api:app --reload

# tests
uv run pytest -q
```

CLI flags: `--rounds`, `--k`, `--depth`, `--budget`, `--dry-run`, `--audit`, `--resume RUN_ID`,
`--seed`.

---

## 19. Build phases and milestones

Each phase ends with something runnable and a check. No phase starts before the previous one is
green.

| Phase | Deliverable | Gate |
| --- | --- | --- |
| **0. Skeleton** | `pyproject.toml`, `uv sync`, compose, `.env.example`, config, DB init | `uv run python -m harnessworld.cli init-db` creates tables; `docker compose ps` healthy |
| **1. Benchmarks** | loaders, frozen splits, HumanEval Docker grading, Spider sqlite grading | 5 known-good HumanEval solutions score 1.0; 5 gold Spider queries score 1.0; a broken solution scores 0 |
| **2. Harness + agent** | `harness.py`, `task_agent.py`, LLM gateway with cache + budget + ledger | one benchmark task runs end-to-end; a fake call is cached and free the second time |
| **3. Proposer + WM + planner** | edit validation, batched predictions, depth-2 paths, scoring | unit tests: invalid edits rejected; planner picks the highest weighted path |
| **4. Evolution loop** | `evolve.py`, acceptance, retention, transitions, metrics | 2-round dry run completes; DB has rounds, transitions, predictions, usage |
| **5. Dashboard** | FastAPI routes, templates, live fragment, charts | start a dry run from the browser; live card advances; charts render |
| **6. Real run + report** | 10 rounds on HumanEval+Spider, `report.md`, README | spend ≤ $3; report shows savings, MAE, trajectory, deviations |

### Estimated effort

| Phase | Time |
| --- | --- |
| 0 | 0.5 day |
| 1 | 1–1.5 days (Spider acquisition is the variable) |
| 2 | 0.5–1 day |
| 3 | 1 day |
| 4 | 1 day |
| 5 | 1 day |
| 6 | 0.5 day + run time |

---

## 20. Definition of done

The project is done when all of these are true:

1. `uv run pytest -q` is green (harness validation, split integrity, metrics, dry-run loop).
2. A 10-round real run completes with `status=done` and spend under $3.
3. The dashboard shows the run live and after completion, with predicted vs actual and cost.
4. `report.md` contains:
   - initial vs final `q_in`, `q_out`, `q_all`;
   - real vs baseline executions and savings %;
   - spent USD vs baseline estimate;
   - WM MAE / bias, raw vs calibrated;
   - round-by-round table (edit rationale, prediction, actual, accepted);
   - the deviation table from §6;
   - the split hash and model IDs.
5. Re-running the same run from cache costs $0 for repeated prompts (cache verified).
6. No generated code was executed outside the Docker sandbox; no held-out task ever entered a
   prompt.

---

## 21. Risks and mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Spider database download is large/unavailable at the expected URL | Blocks benchmark 2 | Verify URLs before phase 1; fall back to a smaller cached Spider subset or a second HumanEval-style SQL set; keep the loader pluggable |
| `python:3.12-slim` not present locally | First grading run slow | Pre-pull in phase 1; fail fast with a clear message |
| Windows Docker volume mounts / path separators | Grading errors | Use absolute Windows paths with forward slashes; test one task before batching |
| `gemma2:2b` is too weak for summaries | Poor `B_t` | Template summary fallback; if still weak, route summaries to the cheap OpenRouter model (cost negligible) |
| Proposer returns invalid JSON or invalid edits | Lost rounds | Strict validation, one repair retry, drop invalid, record `no_candidate`; unit tests cover it |
| Cheap model writes weak edits | No score gain | `STRONG_MODEL` swap; report states which model was used |
| Cost overrun | Budget surprise | Pre-call budget guard, hard abort, per-role token caps, cache, dry run |
| Postgres port conflict | Setup failure | Compose maps host 5433 → container 5432 |
| Model-generated HumanEval code is malicious/buggy | Host compromise | `--network none`, memory/CPU/pids limits, read-only mount, timeout |
| Prediction leakage from held-out | Invalid experiment | Split loader isolates held-out; tests assert disjointness; prompts only receive held-in |
| Wall-clock of a full run | Long feedback loop | Batched calls, 100 tasks, 1 rollout; dry run for development; resume flag |

---

## 22. Open questions (non-blocking)

1. **Exact Spider acquisition path** — HuggingFace files vs. official download. Decide in phase 1
   after a HEAD check; the loader interface stays the same either way.
2. **Pre-pull Docker image** — do it once during setup.
3. **Gemini free tier** — `GOOGLE_API_KEY` exists; could reduce task-agent cost to $0, but free-tier
   rate limits make it a poor default for 1,100 calls. Revisit only if the OpenRouter spend
   becomes a problem.
4. **Audit mode** — optional; adds `K×100` executions for one round to compute Hit@1/regret. Run it
   only if the report needs the paper's Table 2 metrics.

---

## 23. Working agreement

- Build in phase order; each phase ends with a runnable check.
- No new dependency without a one-line reason in the dependency table.
- No code path may write to the DB without a run ID.
- Held-out data never enters a prompt. A test enforces it.
- Every LLM call goes through `llm.py`; nothing else may call the provider directly.
- Every prompt, diff, prediction, and realized score is persisted. If it is not in the ledger, it
  did not happen.
- The dashboard reads only from the DB; no hidden state.
- Report deviations honestly; do not claim paper numbers we did not reproduce.

---

## 24. Glossary

| Term | Meaning |
| --- | --- |
| Harness (`H_t`) | The editable software layer around the model: system prompt, hints, self-check, retry, token budget, temperature, few-shot mode |
| Behavior state (`B_t`) | Short natural-language summary of how the agent behaved on held-in tasks |
| Outcome state (`O_t`) | Scores on held-in tasks |
| Proposer | Model that writes candidate harness edits |
| World Model (`W_θ`) | Model that predicts `(B̂, Ô)` for a candidate edit without executing it |
| Lookahead depth (`D`) | How many hypothetical edits deep each path is scored |
| Path value (`V_k`) | Weighted average of predicted held-in scores along candidate `k`'s path |
| Selective execution | Running only the root edit of the best predicted path |
| Two-split non-regression | Accept only if held-in and held-out scores both do not drop and one improves |
| Transition | `(pre-state, edit, post-state)` recorded from a real evaluation; training data for the WM |
| Regret | Best actual candidate score minus the selected candidate's actual score |
| Hit@1 | Fraction of pools where the selector picked the actually-best edit |
| MAE | Mean absolute error of predicted vs actual held-in score |
| Execution savings | Fraction of exhaustive-search executions avoided |
| Held-in / held-out | Tasks used for evolution and acceptance / tasks used only for acceptance and final reporting |

---

*End of document. No code has been started. Next step after approval: phase 0.*
