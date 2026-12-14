# Cost-Aware Self-Evolving Agent

> Predict before you pay — a self-improving coding agent that simulates harness edits before running expensive evaluations.

**Status: design phase.** No code written yet. The full design, decisions, and build plan live in [docs/PROJECT.md](docs/PROJECT.md).

---

## What this is

An implementation of **HarnessWorld** (*Learning to Look Ahead for Efficient Recursive Self-Improvement of Agent Harnesses*, [arXiv:2612.15249](https://arxiv.org/html/2612.15249v1)):

- The agent's **harness** — system prompt, hints, self-check policy, retry policy, token budget, temperature, few-shot mode — is edited and evolved.
- The **LLM weights stay frozen**. Only the harness changes.
- A **World Model** predicts what a candidate edit would do to the agent's behavior and score *without running it*.
- Depth-2 lookahead ranks paths, and only the first edit of the best path is actually evaluated.
- Every real result — accepted or rejected — updates the World Model.

The project's goal is to prove, from its own ledger, that lookahead is cheaper than exhaustive evaluation while still improving the harness.

---

## The problem it solves

Testing one harness edit normally costs a full benchmark run. With 4 candidate edits per round and 10 rounds, exhaustive search burns thousands of task executions on edits that never had a chance.

This project replaces most of those executions with cheap predictions, then measures the savings and the prediction error honestly.

---

## How it works

```
current harness H_t + behavior summary B_t + score O_t
                │
        ┌───────▼────────┐
        │    Proposer     │  proposes up to 4 validated edits
        └───────┬─────────┘
                │
        ┌───────▼────────┐
        │  World Model    │  predicts (behavior, score) for each edit
        └───────┬─────────┘
                │  depth 2: propose + predict one follow-up per path
        ┌───────▼────────┐
        │    Planner      │  scores paths, picks the best root edit
        └───────┬─────────┘
                │
        ┌───────▼────────┐
        │  Real eval      │  only this edit runs on held-in + held-out
        └───────┬─────────┘
                │
        ┌───────▼────────┐
        │  Calibration    │  observed result updates the World Model
        └────────────────┘
```

A candidate is accepted only under the paper's **two-split non-regression** rule: held-in and held-out scores must both not drop, and at least one must improve.

---

## Benchmarks

| Benchmark | Tasks | Grading |
| --- | --- | --- |
| HumanEval (Python) | 30 held-in + 20 held-out | unit tests in a network-isolated Docker container |
| Spider (SQL) | 30 held-in + 20 held-out | execution accuracy against SQLite, read-only |

Splits are seeded and frozen; a test asserts held-in and held-out never intersect.

---

## Planned features

- [ ] Declarative harness with validated JSON-patch edits (invalid edits rejected before execution)
- [ ] Depth-2 world-model lookahead planner
- [ ] Online calibration from accepted **and** rejected transitions
- [ ] Full cost ledger: tokens, USD, executions, prediction error
- [ ] Budget guard, prompt cache, dry-run mode
- [ ] Live FastAPI + HTMX dashboard
- [ ] `report.md` with predicted vs actual, savings, and deviations

---

## Tech stack

| Layer | Choice |
| --- | --- |
| Language | Python 3.12 |
| Packages / env | uv |
| API + dashboard | FastAPI, Uvicorn, Jinja2, HTMX, Chart.js |
| Database | PostgreSQL 18 (Docker), SQLAlchemy 2.0, psycopg 3 |
| LLM client | `openai` SDK → OpenRouter (paid) + Ollama (local, free) |
| Grading sandbox | Docker `python:3.12-slim`, `--network none` |
| Tests / lint | pytest, ruff |

No LangChain, no LangGraph, no Celery, no React. See [the design doc](docs/PROJECT.md#9-tech-stack-complete) for the full table and the reasoning.

---

## Cost

| Item | Cost |
| --- | --- |
| OpenRouter API, full 10-round run | **~$0.15–0.30** (hard cap $3) |
| Ollama, PostgreSQL, Docker, Python stack, datasets | $0 |

Cost guards: per-call budget check, prompt cache, role token caps, batched predictions, `DRY_RUN=1`.

---

## Quick start

> These commands describe the intended workflow. They do not work yet — code starts at phase 0.

```bash
cd "Cost-Aware Self-Evolving Agent"

uv sync
docker compose up -d db
cp .env.example .env          # add OPENROUTER_API_KEY

uv run python -m harnessworld.cli init-db
uv run python -m harnessworld.cli fetch-data

# zero-cost end-to-end check
uv run python -m harnessworld.cli run --dry-run --rounds 3

# real run
uv run python -m harnessworld.cli run --rounds 10 --k 4 --depth 2 --budget 3

# dashboard
uv run uvicorn harnessworld.api:app --reload

# tests
uv run pytest -q
```

---

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | — | required for paid roles |
| `CHEAP_MODEL` | `deepseek/deepseek-v4-flash` | task agent |
| `STRONG_MODEL` | `deepseek/deepseek-v4-flash` | proposer + world model |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | local model endpoint |
| `LOCAL_MODEL` | `gemma2:2b` | behavior summaries, JSON repair |
| `DATABASE_URL` | `postgresql+psycopg://harnessworld:harnessworld@localhost:5433/harnessworld` | Postgres |
| `BUDGET_USD` | `3.00` | hard spend cap per run |
| `ROUNDS` / `K` / `DEPTH` | `10` / `4` / `2` | evolution shape |
| `DRY_RUN` | `0` | fake model, tiny benchmark, $0 |

---

## Project structure

```
Cost-Aware Self-Evolving Agent/
├─ README.md
├─ docs/PROJECT.md          # full design + process document
├─ pyproject.toml           # (phase 0)
├─ docker-compose.yml       # (phase 0)
├─ harnessworld/            # (phases 1–5)
├─ scripts/
├─ data/                    # cached benchmarks, gitignored
├─ runs/                    # report exports, gitignored
└─ tests/
```

---

## Roadmap

| Phase | Deliverable | Status |
| --- | --- | --- |
| 0 | Project skeleton, uv, Compose, DB init | ⬜ |
| 1 | HumanEval + Spider loaders, frozen splits, grading | ⬜ |
| 2 | Harness, task agent, LLM gateway (cache, budget, ledger) | ⬜ |
| 3 | Proposer, world model, depth-2 planner | ⬜ |
| 4 | Evolution loop, acceptance, transitions, metrics | ⬜ |
| 5 | FastAPI dashboard with live progress | ⬜ |
| 6 | 10-round run + `report.md` + README finalization | ⬜ |

Each phase ends with a runnable check; details and gates are in the [build plan](docs/PROJECT.md#19-build-phases-and-milestones).

---

## Deviations from the paper

The project is a scaled, honest reproduction, not a claim of reproducing the paper's numbers:

- World Model updated in-context + residual calibration instead of LoRA gradients.
- Depth 2 instead of 3–4; 30/20 splits instead of the full benchmarks; 1 rollout instead of 2.
- Single-shot pass rate (HumanEval/Spider) instead of interactive TGC/Mean Final Score.
- Regret / Hit@1 / Spearman ρ only in optional `--audit` mode.

Full table: [docs/PROJECT.md#6-deviations-from-the-paper-declared-up-front](docs/PROJECT.md#6-deviations-from-the-paper-declared-up-front).

---

## Documentation

- [docs/PROJECT.md](docs/PROJECT.md) — problem, paper mechanism, frozen decisions, architecture, harness contract, benchmark plan, round protocol, world model, metrics, DB schema, dashboard, build phases, risks, glossary.

---

## Acknowledgements

- **HarnessWorld** — Jiakang Yu, Yun Chen, Jian Yang, Pinyan Lu, Guanhua Chen (arXiv:2612.15249).
- **HumanEval** — OpenAI.
- **Spider** — Yale Semantic Parsing and Text-to-SQL group.
- **OpenRouter** and **Ollama** for model access.
