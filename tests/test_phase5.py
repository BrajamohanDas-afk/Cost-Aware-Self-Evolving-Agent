import json
import re

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from harnessworld import api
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


@pytest.fixture
def db(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    monkeypatch.setattr(api, "SessionLocal", lambda: Session(engine))
    return engine


@pytest.fixture
def client(db):
    with TestClient(api.app) as c:
        yield c


def _seed(db):
    with Session(db) as s:
        s.add(
            Run(
                id=1,
                status="done",
                stage="complete",
                rounds=2,
                budget_usd=3.0,
                spent_usd=0.001,
                q_in_start=0.4,
                q_out_start=0.4,
                q_in_final=0.5,
                q_out_final=0.45,
            )
        )
        s.add_all(
            [
                LlmCall(
                    run_id=1,
                    round_idx=0,
                    role="task",
                    provider="p",
                    model="m",
                    prompt_tokens=10,
                    completion_tokens=5,
                    usd=0.001,
                    latency_ms=10,
                    cached=False,
                ),
                LlmCall(
                    run_id=1,
                    round_idx=1,
                    role="proposer",
                    provider="p",
                    model="m",
                    prompt_tokens=10,
                    completion_tokens=5,
                    usd=0.002,
                    latency_ms=10,
                    cached=False,
                ),
            ]
        )
        s.add_all(
            [
                TaskRun(
                    run_id=1,
                    round_idx=0,
                    benchmark="humaneval",
                    task_id="t0",
                    split="held_in",
                    score=1.0,
                    passed=True,
                ),
                TaskRun(
                    run_id=1,
                    round_idx=1,
                    benchmark="humaneval",
                    task_id="t1",
                    split="held_in",
                    score=0.0,
                    passed=False,
                ),
            ]
        )
        s.add_all(
            [
                Round(
                    run_id=1,
                    idx=0,
                    predicted_in=0.42,
                    predicted_out=0.42,
                    actual_in=0.45,
                    actual_out=0.45,
                    accepted=True,
                    behavior="beh0",
                ),
                Round(
                    run_id=1,
                    idx=1,
                    predicted_in=0.46,
                    predicted_out=0.46,
                    actual_in=0.5,
                    actual_out=0.45,
                    accepted=False,
                    behavior="beh1",
                ),
            ]
        )
        s.add_all(
            [
                Transition(
                    run_id=1,
                    round_idx=0,
                    diff_json={"rationale": "first rationale"},
                    accepted=True,
                ),
                Transition(
                    run_id=1,
                    round_idx=1,
                    diff_json={"rationale": "second rationale"},
                    accepted=False,
                ),
            ]
        )
        s.add_all(
            [
                Prediction(
                    run_id=1,
                    round_idx=0,
                    candidate_idx=0,
                    depth=1,
                    edit_json={},
                    predicted_in=0.42,
                    predicted_out=0.42,
                    actual_in=0.45,
                    actual_out=0.45,
                ),
                Prediction(
                    run_id=1,
                    round_idx=1,
                    candidate_idx=0,
                    depth=1,
                    edit_json={},
                    predicted_in=0.46,
                    predicted_out=0.46,
                    actual_in=0.5,
                    actual_out=0.45,
                ),
            ]
        )
        s.add(
            Harness(
                id=1,
                run_id=1,
                round_idx=0,
                json={"system_prompt": "You are the harness"},
                hash="abcdef1234567890",
                diff_json={"rationale": "first rationale"},
                rationale="first rationale",
            )
        )
        s.commit()


def test_home_lists_runs(db, client):
    with Session(db) as s:
        s.add(Run(id=7, status="done", stage="complete", rounds=1, budget_usd=3.0))
        s.commit()
    r = client.get("/")
    assert r.status_code == 200
    assert 'href="/runs/7"' in r.text
    assert 'action="/runs"' in r.text
    for name in ("rounds", "k", "depth", "budget", "dry_run"):
        assert f'name="{name}"' in r.text


def test_run_detail_and_charts(db, client):
    _seed(db)
    r = client.get("/runs/1")
    assert r.status_code == 200
    text = r.text
    for cid in ("chart-pred", "chart-spend", "chart-execs", "chart-trajectory"):
        assert cid in text
    assert 'id="chart-data"' in text
    assert "first rationale" in text
    assert 'href="/runs/1/harness/1"' in text
    m = re.search(r'<script id="chart-data"[^>]*>(.*?)</script>', text, re.DOTALL)
    assert m is not None
    data = json.loads(m.group(1))
    assert {"pred_vs_actual", "spend", "execs", "trajectory"} <= set(data)
    assert data["pred_vs_actual"]["labels"] == [0, 1]
    for key in ("calibrated", "raw", "actual"):
        assert len(data["pred_vs_actual"][key]) == 2
    assert len(data["spend"]["labels"]) == 3
    assert len(data["spend"]["spent"]) == 3
    assert len(data["spend"]["baseline"]) == 3
    assert len(data["execs"]["labels"]) == 3
    assert len(data["execs"]["real"]) == 3
    assert len(data["execs"]["baseline"]) == 3
    assert len(data["trajectory"]["labels"]) == 3
    assert len(data["trajectory"]["q_all"]) == 3
    assert len(data["trajectory"]["accepted"]) == 3


def test_live_fragment(db, client):
    _seed(db)
    r = client.get("/runs/1/live")
    assert r.status_code == 200
    text = r.text
    assert 'hx-get="/runs/1/live"' in text
    assert 'hx-trigger="every 2s"' in text
    assert "round 2/2" in text
    assert "0.003" in text
    with Session(db) as s:
        s.add(
            Round(
                run_id=1,
                idx=2,
                predicted_in=0.5,
                predicted_out=0.5,
                actual_in=0.5,
                actual_out=0.5,
                accepted=True,
            )
        )
        s.commit()
    r2 = client.get("/runs/1/live")
    assert r2.status_code == 200
    assert "round 3/2" in r2.text


def test_harness_and_api(db, client):
    _seed(db)
    r = client.get("/runs/1/harness/1")
    assert r.status_code == 200
    assert "system_prompt" in r.text
    assert "first rationale" in r.text
    j = client.get("/api/runs/1")
    assert j.status_code == 200
    body = j.json()
    for key in ("id", "status", "rounds_done", "q_in"):
        assert key in body
    assert body["id"] == 1
    assert body["rounds_done"] == 2
    assert client.get("/runs/999").status_code == 404
    assert client.get("/runs/1/harness/999").status_code == 404
    assert client.get("/api/runs/999").status_code == 404


def test_post_runs_creates_run_and_redirects(db, client, monkeypatch):
    async def _noop(*a, **k):
        return None

    monkeypatch.setattr(api, "_background", _noop)
    r = client.post(
        "/runs",
        data={
            "rounds": "1",
            "k": "2",
            "depth": "1",
            "budget": "1.5",
            "dry_run": "1",
        },
        follow_redirects=False,
    )
    assert r.status_code == 303
    with Session(db) as s:
        run = s.query(Run).one()
        assert r.headers["location"] == f"/runs/{run.id}"
        assert run.rounds == 1
        assert run.budget_usd == 1.5
        assert run.config_json["k"] == 2
        assert run.config_json["depth"] == 1
        assert run.config_json["dry_run"] is True
    r = client.post(
        "/runs",
        data={"rounds": "1", "k": "2", "depth": "1", "budget": "1.5"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    with Session(db) as s:
        run = s.query(Run).order_by(Run.id.desc()).first()
        assert run.config_json["dry_run"] is False
