import shutil
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from harnessworld import api, report
from harnessworld.db import (
    Base,
    Harness,
    LlmCall,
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


def _seed(db):
    with Session(db) as s:
        s.add(
            Run(
                id=1,
                status="done",
                rounds=1,
                budget_usd=3.0,
                spent_usd=0.001,
                q_in_start=0.4,
                q_out_start=0.4,
                q_in_final=0.5,
                q_out_final=0.5,
                split_hash="abc123",
                error=None,
            )
        )
        s.add(
            Harness(
                id=1,
                run_id=1,
                round_idx=0,
                json={},
                hash="deadbeef00000000",
                rationale="do thing",
            )
        )
        s.add(
            LlmCall(
                run_id=1,
                round_idx=0,
                role="task",
                provider="p",
                model="m1",
                prompt_tokens=10,
                completion_tokens=5,
                usd=0.001,
                latency_ms=10,
                cached=False,
            )
        )
        s.add(
            Round(
                run_id=1,
                idx=0,
                predicted_in=0.45,
                predicted_out=0.42,
                actual_in=0.5,
                actual_out=0.5,
                accepted=True,
            )
        )
        s.add(
            Transition(
                run_id=1,
                round_idx=0,
                diff_json={"ops": [], "rationale": "do thing"},
                accepted=True,
            )
        )
        s.add_all(
            [
                TaskRun(
                    run_id=1,
                    round_idx=0,
                    benchmark="humaneval",
                    task_id=f"t{i}",
                    split="held_in",
                    score=1.0,
                    passed=True,
                    latency_ms=1,
                )
                for i in range(2)
            ]
        )
        s.commit()


def test_report_render_sections(db):
    _seed(db)
    with Session(db) as s:
        text = report.render(s, 1)

    for heading in (
        "# HarnessWorld Run Report",
        "## Scores",
        "## Cost and executions",
        "## Prediction quality",
        "## Rounds",
        "## Harness timeline",
        "## Deviations from the paper",
    ):
        assert heading in text
    assert "abc123" in text
    assert "task=m1" in text
    assert "do thing" in text
    assert "q_all" in text
    assert "0.5000" in text
    assert "0.420" in text
    assert "%" in text
    assert "accepted_count" in text
    assert "LoRA" in text


def test_report_missing_run_raises(db):
    with Session(db) as s, pytest.raises(ValueError):
        report.render(s, 99)


def test_report_route_and_write(db):
    _seed(db)
    root = Path(__file__).resolve().parents[1] / "data" / "tmp"
    root.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(dir=root))
    try:
        with TestClient(api.app) as client:
            r = client.get("/runs/1/report")
            assert r.status_code == 200
            assert "# HarnessWorld Run Report" in r.text
            assert client.get("/runs/99/report").status_code == 404

        with Session(db) as s:
            rendered = report.render(s, 1)
            out = report.write(s, 1, d / "report.md")
        assert out.exists()
        assert out.read_text(encoding="utf-8") == rendered
    finally:
        shutil.rmtree(d, ignore_errors=True)
