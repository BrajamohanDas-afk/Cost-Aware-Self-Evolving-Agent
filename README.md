# Cost-Aware Self-Evolving Agent

> Predict before you pay — a self-improving coding agent that simulates harness edits before running expensive evaluations.

**Status: implemented and run (phases 0–6 complete).** Design, decisions, and build plan: [docs/PROJECT.md](docs/PROJECT.md).

## What this is

An implementation of **HarnessWorld** (*Learning to Look Ahead for Efficient Recursive Self-Improvement of Agent Harnesses*, [arXiv:2612.15249](https://arxiv.org/html/2612.15249v1)):

- The **harness** (system prompt, hints, self-check/retry policy, token budget, temperature, few-shot mode) is edited and evolved; LLM weights stay frozen.
- A **World Model** predicts each candidate edit's behavior and score *without running it*.
- Depth-2 lookahead ranks paths, and only the best root edit is really evaluated.
- Every result — accepted or rejected — updates the World Model, so lookahead costs less than exhaustive evaluation while still improving the harness.

## How it works

```
current harness H_t + behavior summary B_t + score O_t
                │
        ┌───────▼────────┐
        │    Proposer     │  proposes up to 4 validated edits
        └───────┬─────────┘
        ┌───────▼────────┐
        │  World Model    │  predicts (behavior, score) per edit; depth 2
        └───────┬─────────┘  proposes + predicts one follow-up per path
        ┌───────▼────────┐
        │    Planner      │  scores paths, picks the best root edit
        └───────┬─────────┘
        ┌───────▼────────┐
        │  Real eval      │  only this edit runs on held-in + held-out
        └───────┬─────────┘
        ┌───────▼────────┐
        │  Calibration    │  observed result updates the World Model
        └────────────────┘
```

A candidate is accepted only under the **two-split non-regression** rule: held-in and held-out must both not drop, and at least one must improve.

## Benchmarks

| Benchmark | Tasks | Grading |
| --- | --- | --- |
| HumanEval (Python) | 30 held-in + 20 held-out | unit tests in a network-isolated Docker container |
| Spider (SQL) | 30 held-in + 20 held-out | execution accuracy against SQLite, read-only |

Splits are seeded and frozen; a test asserts held-in and held-out never intersect.

## Features

- [x] Declarative harness with validated JSON-patch edits (invalid edits rejected before execution)
- [x] Depth-2 world-model lookahead planner
- [x] Online calibration from accepted **and** rejected transitions
- [x] Full cost ledger: tokens, USD, executions, prediction error
- [x] Budget guard, prompt cache, dry-run mode
- [x] Live FastAPI + HTMX dashboard
- [x] `report.md` with predicted vs actual, savings, and deviations
- [ ] Optional `--audit` mode (not implemented)

## Tech stack

| Layer | Choice |
| --- | --- |
| Language / env | Python 3.12, uv |
| API + dashboard | FastAPI, Uvicorn, Jinja2, HTMX, Chart.js |
| Database | PostgreSQL 18 (Docker), SQLAlchemy 2.0, psycopg 3 |
| LLM client | `openai` SDK → OpenRouter (paid) + Ollama (local, free) |
| Grading sandbox | Docker `python:3.12-slim`, `--network none` |
| Tests / lint | pytest, ruff |

Behavior summaries use Ollama locally (`LOCAL_MODEL`, free) and fall back to a deterministic template on LLM error. JSON-shape repair retries for proposals and world-model predictions are a second `STRONG_MODEL` call via OpenRouter (paid).

## Cost

| Item | Cost |
| --- | --- |
| OpenRouter API, full 10-round run | **~$0.09** observed (pre-run estimate: $0.15–0.30; hard cap $3) |
| Ollama, PostgreSQL, Docker, Python stack, datasets | $0 |

Guards: per-call budget check, prompt cache, role token caps, batched predictions, `DRY_RUN=1`. Actual run costs and quality metrics are in [report.md](report.md).

## Run results (run #5)

- Shape: 10 rounds, K=4, depth 2; 1 accepted edit (round 4: `self_check=true` + two targeted hints; the proposer rationale text misattributed it to `few_shot=one` — the applied diff is authoritative).
- Scores: q_in 0.800 -> 0.867, q_out 0.800 -> 0.900, q_all 0.800 -> 0.880.
- Executions: 1100 vs 4100 baseline (73.2% fewer).
- Spend: $0.090950 vs baseline $0.300101 (69.7% cheaper).
- World Model: raw MAE 0.0640 / bias -0.0100; calibrated MAE 0.0771 / bias -0.0079.
- Cache: 115 cached calls billed $0.
- Models: task `deepseek/deepseek-v4-flash`; proposer + world_model `z-ai/glm-5.3-flash`; behavior summaries used the deterministic template fallback (local Ollama was not running), noted as a deviation.
- Report: [report.md](report.md) at repo root (also `runs/report.md` via `report --run 5`); split hash `2a3875128048c6029a7655a7c88ffd9282ebe68491e747205c08e44afd937b6a`.
- Phase-gate tests: 29 passed.

## Quick start

```bash
uv sync
docker compose up -d db
cp .env.example .env          # add OPENROUTER_API_KEY

uv run python -m harnessworld.cli init-db
uv run python -m harnessworld.cli fetch-data

# zero-cost end-to-end check
uv run python -m harnessworld.cli run --dry-run --rounds 3

# real run
uv run python -m harnessworld.cli run --rounds 10 --k 4 --depth 2 --budget 3

# markdown report from the DB
uv run python -m harnessworld.cli report --run <ID> --out runs/report.md

# dashboard (single worker; do not use --reload for real runs)
uv run uvicorn harnessworld.api:app --host 127.0.0.1 --port 8000

# tests
uv run pytest -q
```

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | — | required for paid roles |
| `CHEAP_MODEL` | `deepseek/deepseek-v4-flash` | task agent |
| `STRONG_MODEL` | `z-ai/glm-5.3-flash` | proposer + world model |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | local model endpoint |
| `LOCAL_MODEL` | `gemma2:2b` | behavior summaries via Ollama (deterministic template fallback on error) |
| `REASONING_MAX_TOKENS` | `300` | reasoning-token cap for the GLM reasoning model |
| `DATABASE_URL` | `postgresql+psycopg://harnessworld:harnessworld@localhost:5433/harnessworld` | Postgres |
| `BUDGET_USD` | `3.00` | hard spend cap per run |
| `ROUNDS` / `K` / `DEPTH` | `10` / `4` / `2` | evolution shape |
| `DRY_RUN` | `0` | fake model, tiny benchmark, $0 |

## Project structure

```
Cost-Aware Self-Evolving Agent/
├─ README.md
├─ docs/PROJECT.md
├─ pyproject.toml
├─ docker-compose.yml
├─ .env.example
├─ harnessworld/
│  ├─ api.py, behavior.py, benchmarks.py, cli.py, config.py, db.py
│  ├─ evolve.py, harness.py, llm.py, metrics.py, planner.py
│  ├─ proposer.py, report.py, task_agent.py, world_model.py
│  ├─ harnesses/base.json
│  └─ templates/
├─ tests/
├─ data/                    # cached benchmarks, gitignored
└─ runs/                    # report exports, gitignored
```

## Roadmap

| Phase | Deliverable | Status |
| --- | --- | --- |
| 0 | Project skeleton, uv, Compose, DB init | ✅ |
| 1 | HumanEval + Spider loaders, frozen splits, grading | ✅ |
| 2 | Harness, task agent, LLM gateway (cache, budget, ledger) | ✅ |
| 3 | Proposer, world model, depth-2 planner | ✅ |
| 4 | Evolution loop, acceptance, transitions, metrics | ✅ |
| 5 | FastAPI dashboard with live progress | ✅ |
| 6 | 10-round run + `report.md` + README finalization | ✅ |

Details and gates: [build plan](docs/PROJECT.md#19-build-phases-and-milestones).

## Deviations from the paper

The project is a scaled, honest reproduction, not a claim of reproducing the paper's numbers:

- World Model updated in-context + residual calibration instead of LoRA gradients.
- Depth 2 instead of 3–4; 30/20 splits instead of the full benchmarks; 1 rollout instead of 2.
- Single-shot pass rate (HumanEval/Spider) instead of interactive TGC/Mean Final Score.
- MAE/bias are reported live; Regret / Hit@1 / Spearman are not computed because optional `--audit` mode (and `--resume`) are not implemented.
- Batched proposer/world-model token caps are raised beyond PROJECT.md §10.4 (1500 / 1200), plus a 300-token reasoning cap for `z-ai/glm-5.3-flash`.
- Spider data comes from the HAL-9001 Hugging Face mirror with a pinned sha256.
- Dry-run uses a 4-task slice of the frozen splits.
- In run #5, local Ollama was not running, so behavior summaries used the deterministic template fallback.

Full table: [docs/PROJECT.md#6-deviations-from-the-paper-declared-up-front](docs/PROJECT.md#6-deviations-from-the-paper-declared-up-front).

## Documentation

- [docs/PROJECT.md](docs/PROJECT.md) — problem, paper mechanism, frozen decisions, architecture, harness contract, benchmark plan, round protocol, world model, metrics, DB schema, dashboard, build phases, risks, glossary.

## Acknowledgements

- **HarnessWorld** — Jiakang Yu, Yun Chen, Jian Yang, Pinyan Lu, Guanhua Chen (arXiv:2612.15249).
- **HumanEval** — OpenAI.
- **Spider** — Yale Semantic Parsing and Text-to-SQL group.
- **OpenRouter** and **Ollama** for model access.
