import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from harnessworld import behavior, evolve, metrics
from harnessworld.config import settings
from harnessworld.db import (
    Base,
    Harness,
    LlmCall,
    Prediction,
    Round,
    Run,
    TaskRun,
    Transition,
)


def _session() -> Session:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    return Session(engine)


def _tiny_splits():
    def he(task_id):
        return {
            "task_id": task_id,
            "prompt": "p",
            "test": "t",
            "entry_point": "f",
            "canonical_solution": "",
        }

    def sp(task_id):
        return {
            "task_id": task_id,
            "db_id": "d",
            "query": "SELECT 1",
            "question": "q",
            "db_path": "x",
        }

    return {
        "held_in": {"humaneval": [he("he_in")], "spider": [sp("sp_in")]},
        "held_out": {"humaneval": [he("he_out")], "spider": [sp("sp_out")]},
    }


def test_should_accept():
    assert metrics.should_accept(0.6, 0.6, 0.5, 0.5) is True
    assert metrics.should_accept(0.6, 0.5, 0.5, 0.5) is True
    assert metrics.should_accept(0.5, 0.6, 0.5, 0.5) is True
    assert metrics.should_accept(0.5, 0.5, 0.5, 0.5) is False
    assert metrics.should_accept(0.5, 0.4, 0.5, 0.5) is False
    assert metrics.should_accept(0.6, 0.4, 0.5, 0.5) is False
    assert metrics.should_accept(0.4, 0.6, 0.5, 0.5) is False


def test_metrics_math():
    session = _session()
    run = Run(id=1, status="done", config_json={"k": 4}, rounds=1, budget_usd=3.0)
    session.add(run)
    session.add_all(
        [
            TaskRun(run_id=1, round_idx=0, benchmark="humaneval", task_id="a", score=1.0),
            TaskRun(run_id=1, round_idx=0, benchmark="spider", task_id="b", score=0.0),
            LlmCall(run_id=1, role="task", provider="fake", model="m", usd=0.01),
            LlmCall(run_id=1, role="task", provider="fake", model="m", usd=0.02),
            LlmCall(run_id=1, role="proposer", provider="fake", model="m", usd=0.03),
            Prediction(
                run_id=1,
                round_idx=1,
                candidate_idx=0,
                depth=1,
                predicted_in=0.2,
                actual_in=0.4,
            ),
            Transition(
                run_id=1,
                round_idx=0,
                predicted_in=0.2,
                actual_in=0.4,
                accepted=True,
            ),
        ]
    )
    session.commit()

    assert metrics.execution_savings(2, 1, 4) == pytest.approx(1 - 2 / 500)
    assert metrics.mae_bias([(0.2, 0.4)]) == pytest.approx((0.2, 0.2))
    assert metrics.mae_bias([(None, 0.4), (0.2, None)]) == (0.0, 0.0)
    assert metrics.mae_bias([(0.5, 0.5), (0.2, 0.4)]) == pytest.approx((0.1, 0.1))

    m = metrics.compute_run_metrics(session, 1)
    assert m["real_executions"] == 2
    assert m["baseline_executions"] == 500
    assert m["exec_savings"] == pytest.approx(1 - 2 / 500)
    assert m["spent_usd"] == pytest.approx(0.06)
    assert m["task_calls"] == 2
    assert m["avg_task_cost"] == pytest.approx(0.015)
    assert m["baseline_usd"] == pytest.approx(0.06 + 498 * 0.015)
    assert m["usd_savings"] == pytest.approx(1 - 0.06 / (0.06 + 498 * 0.015))
    assert m["raw_mae"] == pytest.approx(0.2)
    assert m["raw_bias"] == pytest.approx(0.2)
    assert m["calibrated_mae"] == pytest.approx(0.05)
    assert m["calibrated_bias"] == pytest.approx(0.05)
    assert m["transitions_count"] == 1
    assert m["accepted_count"] == 1


def test_behavior_template_fallback(monkeypatch):
    session = _session()
    results = [
        {"benchmark": "humaneval", "task_id": "ok_task", "passed": True, "error": None},
        {
            "benchmark": "spider",
            "task_id": "sp_fail",
            "passed": False,
            "error": "bad sql",
        },
    ]

    def boom(*args, **kwargs):
        raise RuntimeError("down")

    monkeypatch.setattr(behavior.llm, "chat", boom)
    text = behavior.summarize(session, run_id=1, round_idx=0, results=results)
    assert "Held-in: 1/2 passed" in text
    assert "humaneval 1/1" in text
    assert "spider 0/1" in text
    assert "sp_fail" in text
    assert len(text.split()) <= 120

    plain = behavior.summarize(session, run_id=1, round_idx=0, results=results, use_llm=False)
    assert plain == behavior._template(results)
    assert behavior.summarize(session, run_id=1, round_idx=0, results=[]) == behavior._template([])


def test_dry_run_two_round_loop(monkeypatch):
    monkeypatch.setattr(settings, "dry_run", True)
    monkeypatch.setattr(evolve.benchmarks, "load_splits", _tiny_splits)
    monkeypatch.setattr(evolve.task_agent, "solve", lambda *a, **k: "x")

    calls = {"n": 0}

    def grade(task, answer):
        calls["n"] += 1
        return 0.0 if calls["n"] <= 4 else 1.0

    monkeypatch.setattr(evolve.benchmarks, "grade_humaneval", grade)
    monkeypatch.setattr(evolve.benchmarks, "grade_spider", grade)

    session = _session()
    session.add(
        Run(
            id=1,
            status="running",
            config_json={"k": 4, "depth": 2},
            rounds=2,
            budget_usd=3.0,
        )
    )
    session.commit()

    evolve.run_evolution(session, 1)

    session.expire_all()
    run = session.get(Run, 1)
    assert run.status == "done"

    rounds = session.scalars(select(Round).order_by(Round.idx)).all()
    assert [r.accepted for r in rounds] == [True, False]

    transitions = session.scalars(select(Transition).order_by(Transition.round_idx)).all()
    assert len(transitions) == 2
    assert transitions[0].accepted is True
    assert transitions[0].predicted_in == pytest.approx(0.5)
    assert transitions[0].actual_in == pytest.approx(1.0)
    assert transitions[1].accepted is False

    preds = session.scalars(select(Prediction)).all()
    assert len(preds) == 4
    pred_r0_d1 = session.scalars(
        select(Prediction).where(Prediction.round_idx == 0, Prediction.depth == 1)
    ).one()
    assert pred_r0_d1.actual_in == pytest.approx(1.0)

    assert session.scalar(select(func.count()).select_from(TaskRun)) == 12
    assert session.scalar(select(func.count()).select_from(Harness)) == 2
    llm_calls = session.scalars(select(LlmCall)).all()
    assert len(llm_calls) > 0
    assert all(call.usd == 0 for call in llm_calls)
    assert run.q_in_final == pytest.approx(1.0)
    assert run.q_out_final == pytest.approx(1.0)
    assert run.spent_usd == pytest.approx(0.0)


def test_no_candidate_round(monkeypatch):
    monkeypatch.setattr(settings, "dry_run", True)
    monkeypatch.setattr(evolve.benchmarks, "load_splits", _tiny_splits)
    monkeypatch.setattr(evolve.task_agent, "solve", lambda *a, **k: "x")
    monkeypatch.setattr(evolve.benchmarks, "grade_humaneval", lambda t, a: 1.0)
    monkeypatch.setattr(evolve.benchmarks, "grade_spider", lambda t, a: 1.0)
    monkeypatch.setattr(evolve.proposer, "propose", lambda *a, **k: [])

    session = _session()
    session.add(
        Run(
            id=1,
            status="running",
            config_json={"k": 4, "depth": 2},
            rounds=1,
            budget_usd=3.0,
        )
    )
    session.commit()

    evolve.run_evolution(session, 1)

    session.expire_all()
    run = session.get(Run, 1)
    assert run.status == "done"
    rounds = session.scalars(select(Round)).all()
    assert len(rounds) == 1
    assert rounds[0].accepted is False
    assert session.scalars(select(Transition)).all() == []
    assert session.scalars(select(Prediction)).all() == []
    assert session.scalar(select(func.count()).select_from(Harness)) == 1
