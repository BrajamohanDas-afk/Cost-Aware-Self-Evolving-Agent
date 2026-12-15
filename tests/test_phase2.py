import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from harnessworld import harness, llm, task_agent
from harnessworld.benchmarks import SPLITS_PATH, load_splits
from harnessworld.db import Base, LlmCache, LlmCall, Run


def _session() -> Session:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    return Session(engine)


def test_harness_diff_validation():
    base = harness.load_base()
    h0 = harness.load_base()
    updated = harness.apply_diff(
        h0,
        [
            {
                "op": "replace",
                "path": "/system_prompt",
                "value": "Answer carefully and return only the requested block.",
            },
            {"op": "add", "path": "/hints/-", "value": "Keep answers short."},
        ],
    )
    assert updated["version"] == base["version"] + 1
    assert updated["hints"][-1] == "Keep answers short."
    assert h0 == harness.load_base()
    assert harness.harness_hash(updated) != harness.harness_hash(h0)

    bad_ops = [
        [{"op": "replace", "path": "/unknown", "value": 1}],
        [{"op": "replace", "path": "/system_prompt"}],
        [{"op": "bogus", "path": "/temperature", "value": 0.5}],
        [{"op": "add", "path": "/hints/-", "value": 123}],
        [{"op": "replace", "path": "/hints/0", "value": "x"}],
        [{"op": "remove", "path": "/max_tokens"}],
        [{"op": "replace", "path": "/system_prompt", "value": "short"}],
        [{"op": "replace", "path": "/few_shot", "value": ["none"]}],
        ["not-a-dict"],
    ]
    for ops in bad_ops:
        with pytest.raises(ValueError):
            harness.apply_diff(h0, ops)


def test_llm_cache_reuse():
    session = _session()
    session.add(Run(id=1, status="running", budget_usd=3.0, config_json={}, rounds=1))
    session.flush()
    messages = [{"role": "user", "content": "hello"}]
    kwargs = {
        "session": session,
        "run_id": 1,
        "role": "task",
        "messages": messages,
        "model": "fake-model",
        "provider": "fake",
    }
    first = llm.chat(**kwargs)
    second = llm.chat(**kwargs)
    assert first == second
    calls = session.scalars(select(LlmCall).order_by(LlmCall.id)).all()
    assert len(calls) == 2
    assert calls[1].cached is True
    assert calls[1].usd == 0.0
    assert session.scalar(select(func.count()).select_from(LlmCache)) == 1
    llm.chat(**{**kwargs, "json_mode": True})
    assert session.scalar(select(func.count()).select_from(LlmCache)) == 2


def test_budget_guard():
    session = _session()
    session.add(Run(id=2, status="running", budget_usd=0.0, config_json={}, rounds=1))
    session.flush()
    with pytest.raises(llm.BudgetExceeded):
        llm.chat(
            session=session,
            run_id=2,
            role="task",
            messages=[{"role": "user", "content": "hi"}],
            model="fake-model",
            provider="fake",
        )


def test_task_agent_dry_run_end_to_end(monkeypatch):
    if not SPLITS_PATH.exists():
        pytest.skip("data/splits.json missing")
    monkeypatch.setattr(task_agent.settings, "dry_run", True)
    task = load_splits()["held_in"]["humaneval"][0]
    h = harness.load_base()
    session = _session()
    session.add(Run(id=3, status="running", budget_usd=3.0, config_json={}, rounds=1))
    session.flush()
    answer = task_agent.solve(session, 3, task, "humaneval", h)
    assert isinstance(answer, str) and answer
    calls = session.scalars(select(LlmCall)).all()
    assert len(calls) == 1 and calls[0].role == "task"

    assert task_agent.parse_answer("```python\nx = 1\n```", "humaneval") == "x = 1"
    assert (
        task_agent.parse_answer("```python\n    x = 1\n    y = 2\n```", "humaneval")
        == "    x = 1\n    y = 2"
    )
    assert task_agent.parse_answer("  plain answer  ", "spider") == "plain answer"
    with pytest.raises(ValueError):
        task_agent.parse_answer("   ", "humaneval")
    with pytest.raises(ValueError):
        task_agent.parse_answer("```python\n    x = 1", "humaneval")
