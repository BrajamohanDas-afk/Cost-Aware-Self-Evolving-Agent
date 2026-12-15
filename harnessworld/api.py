"""FastAPI dashboard for HarnessWorld runs."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import func

from harnessworld import benchmarks, evolve, metrics, report
from harnessworld.config import settings
from harnessworld.db import (
    Harness,
    LlmCall,
    Prediction,
    Round,
    Run,
    SessionLocal,
    TaskRun,
    Transition,
)

app = FastAPI()
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent / "templates"))

# ponytail: single background run at a time; a queue if concurrency matters
_run_lock = asyncio.Lock()
_tasks: set[asyncio.Task] = set()


def _worker(run_id: int, dry: bool) -> None:
    prev = settings.dry_run
    settings.dry_run = dry
    try:
        with SessionLocal() as session:
            evolve.run_evolution(session, run_id)
    except BaseException as exc:  # noqa: BLE001 - must mark cancelled/failed runs
        try:
            with SessionLocal() as s:
                run = s.get(Run, run_id)
                if run is not None and run.status == "running":
                    run.status = "failed"
                    run.error = f"{type(exc).__name__}: {exc}"[:500]
                    s.commit()
        except Exception:  # noqa: BLE001, S110 - best-effort failed-status update
            pass
    finally:
        settings.dry_run = prev


async def _background(run_id: int, dry: bool) -> None:
    async with _run_lock:
        await asyncio.to_thread(_worker, run_id, dry)


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    with SessionLocal() as session:
        rows = session.query(Run).order_by(Run.id.desc()).all()
        runs = [
            {
                "id": r.id,
                "status": r.status,
                "stage": r.stage,
                "created_at": r.created_at,
                "rounds": r.rounds,
                "spent_usd": r.spent_usd,
                "budget_usd": r.budget_usd,
                "q_in_final": r.q_in_final,
                "q_out_final": r.q_out_final,
            }
            for r in rows
        ]
    return templates.TemplateResponse(request, "runs.html", {"runs": runs})


@app.post("/runs")
async def create_run(
    rounds: int = Form(3, ge=1, le=100),
    k: int = Form(4, ge=1, le=10),
    depth: int = Form(2, ge=1, le=3),
    budget: float = Form(3.0, ge=0.001, le=100.0),
    dry_run: bool = Form(False),
):
    with SessionLocal() as session:
        run = Run(
            status="running",
            stage="queued",
            config_json={
                "k": k,
                "depth": depth,
                "dry_run": dry_run,
                "seed": benchmarks.SPLIT_SEED,
            },
            rounds=rounds,
            budget_usd=budget,
            spent_usd=0.0,
        )
        session.add(run)
        session.commit()
        run_id = run.id
    task = asyncio.create_task(_background(run_id, dry_run))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return RedirectResponse(url=f"/runs/{run_id}", status_code=303)


@app.get("/runs/{run_id}", response_class=HTMLResponse)
def run_detail(request: Request, run_id: int):
    with SessionLocal() as session:
        run = session.get(Run, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="run not found")
        m = metrics.compute_run_metrics(session, run_id)
        rounds_total = run.rounds or 0
        k = int((run.config_json or {}).get("k", 4))

        round_rows = session.query(Round).filter(Round.run_id == run_id).order_by(Round.idx).all()
        transitions = (
            session.query(Transition)
            .filter(Transition.run_id == run_id)
            .order_by(Transition.id)
            .all()
        )
        rationale_by_round: dict[int, str] = {}
        for t in transitions:
            if t.round_idx not in rationale_by_round and isinstance(t.diff_json, dict):
                rationale_by_round[t.round_idx] = t.diff_json.get("rationale") or ""

        rounds = [
            {
                "idx": r.idx,
                "accepted": r.accepted,
                "predicted_in": r.predicted_in,
                "actual_in": r.actual_in,
                "actual_out": r.actual_out,
                "rationale": rationale_by_round.get(r.idx, ""),
                "behavior": r.behavior,
            }
            for r in round_rows
        ]

        harness_rows = (
            session.query(Harness).filter(Harness.run_id == run_id).order_by(Harness.id).all()
        )
        harnesses = [
            {
                "id": h.id,
                "round_idx": h.round_idx,
                "rationale": h.rationale,
                "hash8": (h.hash or "")[:8],
            }
            for h in harness_rows
        ]

        q_in = run.q_in_final if run.q_in_final is not None else run.q_in_start
        q_out = run.q_out_final if run.q_out_final is not None else run.q_out_start
        q_in_delta = (
            run.q_in_final - run.q_in_start
            if run.q_in_final is not None and run.q_in_start is not None
            else None
        )
        q_out_delta = (
            run.q_out_final - run.q_out_start
            if run.q_out_final is not None and run.q_out_start is not None
            else None
        )
        kpis = {
            "spent_usd": m["spent_usd"],
            "budget_usd": run.budget_usd,
            "real_executions": m["real_executions"],
            "baseline_executions": m["baseline_executions"],
            "exec_savings": m["exec_savings"],
            "mae": m["raw_mae"],
            "bias": m["raw_bias"],
            "accepted_count": m["accepted_count"],
            "rounds_done": len(round_rows),
            "rounds_total": rounds_total,
            "q_in": q_in,
            "q_out": q_out,
            "q_in_start": run.q_in_start,
            "q_out_start": run.q_out_start,
            "q_in_delta": q_in_delta,
            "q_out_delta": q_out_delta,
        }

        labels = [r["idx"] for r in rounds]

        raw_rows = (
            session.query(Prediction)
            .filter(
                Prediction.run_id == run_id,
                Prediction.depth == 1,
                Prediction.actual_in.isnot(None),
            )
            .order_by(Prediction.round_idx, Prediction.id)
            .all()
        )
        raw_by_round: dict[int, float] = {}
        for p in raw_rows:
            raw_by_round.setdefault(p.round_idx, p.predicted_in)

        pred_chart = {
            "labels": labels,
            "calibrated": [r["predicted_in"] for r in rounds],
            "raw": [raw_by_round.get(idx) for idx in labels],
            "actual": [r["actual_in"] for r in rounds],
        }

        labels_spend = ["init"] + [f"r{i}" for i in range(1, rounds_total + 1)]
        buckets = [0.0] * (rounds_total + 1)
        calls = session.query(LlmCall).filter(LlmCall.run_id == run_id).all()
        for c in calls:
            if c.role in ("proposer", "world_model"):
                b = min((c.round_idx or 0) + 1, rounds_total)
            else:
                b = min(c.round_idx or 0, rounds_total)
            buckets[b] += c.usd or 0.0
        spent_cum: list[float] = []
        acc = 0.0
        for v in buckets:
            acc += v
            spent_cum.append(acc)
        base_cum: list[float] = []
        acc = m["avg_task_cost"] * 100
        base_cum.append(acc)
        for _ in range(rounds_total):
            acc += m["avg_task_cost"] * k * 100
            base_cum.append(acc)
        spend_chart = {"labels": labels_spend, "spent": spent_cum, "baseline": base_cum}

        real = [0] * (rounds_total + 1)
        task_rows = session.query(TaskRun).filter(TaskRun.run_id == run_id).all()
        for t in task_rows:
            b = min(t.round_idx or 0, rounds_total)
            real[b] += 1
        execs_chart = {
            "labels": labels_spend,
            "real": real,
            "baseline": [100] + [k * 100] * rounds_total,
        }

        q_all: list[float | None] = []
        if run.q_in_start is not None and run.q_out_start is not None:
            q_all.append((60 * run.q_in_start + 40 * run.q_out_start) / 100)
        else:
            q_all.append(None)
        for r in rounds:
            if r["actual_in"] is not None and r["actual_out"] is not None:
                q_all.append((60 * r["actual_in"] + 40 * r["actual_out"]) / 100)
            else:
                q_all.append(None)
        traj_chart = {
            "labels": [0] + [r["idx"] + 1 for r in rounds],
            "q_all": q_all,
            "accepted": [None] + [r["accepted"] for r in rounds],
        }

        charts = {
            "pred_vs_actual": pred_chart,
            "spend": spend_chart,
            "execs": execs_chart,
            "trajectory": traj_chart,
        }

        context = {
            "run": run,
            "kpis": kpis,
            "rounds": rounds,
            "harnesses": harnesses,
            "charts": charts,
            "rounds_done": len(round_rows),
            "spent_usd": m["spent_usd"],
            "task_progress": run.stage or "",
        }
    return templates.TemplateResponse(request, "run_detail.html", context)


@app.get("/runs/{run_id}/live", response_class=HTMLResponse)
def run_live(request: Request, run_id: int):
    with SessionLocal() as session:
        run = session.get(Run, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="run not found")
        rounds_done = session.query(Round).filter(Round.run_id == run_id).count()
        total = session.query(func.sum(LlmCall.usd)).filter(LlmCall.run_id == run_id).scalar()
        spent_usd = total if total else (run.spent_usd or 0.0)
        context = {
            "run": run,
            "rounds_done": rounds_done,
            "spent_usd": spent_usd,
            "task_progress": run.stage or "",
        }
    return templates.TemplateResponse(request, "_live.html", context)


@app.get("/runs/{run_id}/harness/{harness_id}", response_class=HTMLResponse)
def harness_detail(request: Request, run_id: int, harness_id: int):
    with SessionLocal() as session:
        run = session.get(Run, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="run not found")
        h = session.get(Harness, harness_id)
        if h is None or h.run_id != run_id:
            raise HTTPException(status_code=404, detail="harness not found")
        harness = {
            "id": h.id,
            "round_idx": h.round_idx,
            "rationale": h.rationale,
            "hash": h.hash,
            "json_pretty": json.dumps(h.json, indent=2),
            "diff_pretty": (
                json.dumps(h.diff_json, indent=2) if h.diff_json is not None else "null"
            ),
        }
    return templates.TemplateResponse(request, "harness.html", {"run": run, "harness": harness})


@app.get("/api/runs/{run_id}")
def api_run(run_id: int):
    with SessionLocal() as session:
        run = session.get(Run, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="run not found")
        rounds_done = session.query(Round).filter(Round.run_id == run_id).count()
        return JSONResponse(
            {
                "id": run.id,
                "status": run.status,
                "stage": run.stage,
                "rounds": run.rounds,
                "rounds_done": rounds_done,
                "spent_usd": run.spent_usd,
                "budget_usd": run.budget_usd,
                "q_in": run.q_in_final if run.q_in_final is not None else run.q_in_start,
                "q_out": run.q_out_final if run.q_out_final is not None else run.q_out_start,
                "error": run.error,
            }
        )


@app.get("/runs/{run_id}/report", response_class=PlainTextResponse)
def run_report(run_id: int):
    with SessionLocal() as session:
        if session.get(Run, run_id) is None:
            raise HTTPException(status_code=404, detail="run not found")
        return PlainTextResponse(report.render(session, run_id))
