import json

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from harnessworld import harness, llm, planner, proposer, world_model  # noqa: F401
from harnessworld.db import Base, LlmCall, Run, Transition


def _session() -> Session:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    return Session(engine)


def test_proposer_validate_edits():
    base = harness.load_base()
    raw = [
        {
            "rationale": "raise temperature",
            "ops": [{"op": "replace", "path": "/temperature", "value": 0.5}],
        },
        {
            "rationale": "bad path",
            "ops": [{"op": "replace", "path": "/unknown", "value": 1}],
        },
        {
            "rationale": "bad type",
            "ops": [{"op": "replace", "path": "/max_tokens", "value": 50}],
        },
        "not-a-dict",
        {"rationale": "bad ops", "ops": "nope"},
        {"rationale": "no-op", "ops": []},
        {
            "rationale": "duplicate",
            "ops": [{"op": "replace", "path": "/temperature", "value": 0.5}],
        },
        {
            "rationale": 123,
            "ops": [{"op": "replace", "path": "/self_check", "value": True}],
        },
    ]
    edits = proposer.validate_edits(base, raw, 10)
    assert len(edits) == 2
    first = edits[0]
    assert set(first) == {"rationale", "ops", "harness", "hash"}
    assert first["rationale"] == "raise temperature"
    assert first["ops"] == raw[0]["ops"]
    assert first["harness"]["version"] == base["version"] + 1
    assert first["hash"] == harness.harness_hash(first["harness"])
    assert first["hash"] != harness.harness_hash(base)
    assert edits[1]["rationale"] == ""
    assert edits[1]["harness"]["self_check"] is True

    noop = proposer.validate_edits(
        base,
        [
            {
                "ops": [{"op": "replace", "path": "/temperature", "value": 0.2}],
            }
        ],
        2,
    )
    assert noop == []

    capped = proposer.validate_edits(
        base,
        [
            {
                "ops": [{"op": "replace", "path": "/temperature", "value": 0.1}],
            },
            {
                "ops": [{"op": "replace", "path": "/temperature", "value": 0.15}],
            },
            {
                "ops": [{"op": "replace", "path": "/temperature", "value": 0.3}],
            },
        ],
        2,
    )
    assert len(capped) == 2
    assert [e["harness"]["temperature"] for e in capped] == [0.1, 0.15]


def test_proposer_dry_run(monkeypatch):
    monkeypatch.setattr(proposer.settings, "dry_run", True)
    session = _session()
    session.add(Run(id=1, status="running", budget_usd=3.0, config_json={}, rounds=1))
    session.flush()
    base = harness.load_base()
    edits = proposer.propose(
        session,
        run_id=1,
        round_idx=1,
        harness_state=base,
        behavior="behavior",
        q_in=0.5,
        q_out=0.4,
        k=2,
        transitions=[],
    )
    assert len(edits) == 1
    assert edits[0]["harness"]["temperature"] == pytest.approx(0.3)
    assert edits[0]["harness"]["version"] == base["version"] + 1

    prediction = {
        "predicted_in": 0.6,
        "predicted_out": 0.5,
        "predicted_behavior": "better",
        "confidence": 0.7,
    }
    followups = proposer.propose_followups(
        session,
        run_id=1,
        round_idx=1,
        candidates=edits,
        predictions=[prediction],
        behavior="behavior",
        q_in=0.5,
        q_out=0.4,
        transitions=[],
    )
    assert len(followups) == 1
    assert followups[0] is not None
    assert followups[0]["harness"]["temperature"] == pytest.approx(0.2)
    assert followups[0]["harness"]["version"] == base["version"] + 2

    skipped = proposer.propose_followups(
        session,
        run_id=1,
        round_idx=1,
        candidates=edits * 2,
        predictions=[None, None],
        behavior="behavior",
        q_in=0.5,
        q_out=0.4,
        transitions=[],
    )
    assert skipped == [None, None]


def test_world_model_parse_and_bias():
    valid = {
        "predictions": [
            {
                "predicted_in": 0.4,
                "predicted_out": 0.6,
                "predicted_behavior": "improves",
                "confidence": 0.8,
                "extra": "ignored",
            }
        ]
    }
    parsed = world_model.parse_predictions(json.dumps(valid), 2)
    assert parsed[0] == {
        "predicted_in": 0.4,
        "predicted_out": 0.6,
        "predicted_behavior": "improves",
        "confidence": 0.8,
    }
    assert parsed[1] is None

    fenced = "```json\n" + json.dumps(valid) + "\n```"
    assert world_model.parse_predictions(fenced, 1)[0]["predicted_in"] == 0.4

    payload = {
        "predictions": [
            "bad-slot",
            {
                "predicted_in": True,
                "predicted_out": 0.5,
                "predicted_behavior": "x",
                "confidence": 0.5,
            },
            {
                "predicted_in": 1.5,
                "predicted_out": 0.5,
                "predicted_behavior": "x",
                "confidence": 0.5,
            },
            {
                "predicted_in": 0.5,
                "predicted_out": -0.1,
                "predicted_behavior": "x",
                "confidence": 0.5,
            },
            {
                "predicted_in": 0.5,
                "predicted_out": 0.5,
                "predicted_behavior": 123,
                "confidence": 2.0,
            },
        ]
    }
    out = world_model.parse_predictions(json.dumps(payload), 6)
    assert out[:4] == [None, None, None, None]
    assert out[4] == {
        "predicted_in": 0.5,
        "predicted_out": 0.5,
        "predicted_behavior": "",
        "confidence": 0.0,
    }
    assert out[5] is None

    assert world_model.parse_predictions("not json", 2) == [None, None]
    assert world_model.parse_predictions('{"other": []}', 2) == [None, None]
    assert world_model.parse_predictions(json.dumps(valid), 0) == []
    assert len(world_model.parse_predictions(json.dumps(valid), 1)) == 1
    nan_payload = (
        '{"predictions": ['
        '{"predicted_in": NaN, "predicted_out": 0.5, '
        '"predicted_behavior": "x", "confidence": 0.5},'
        '{"predicted_in": Infinity, "predicted_out": 0.5, '
        '"predicted_behavior": "x", "confidence": 0.5}]}'
    )
    assert world_model.parse_predictions(nan_payload, 2) == [None, None]

    session = _session()
    session.add_all(
        [
            Transition(
                run_id=1,
                round_idx=1,
                diff_json={},
                predicted_in=0.4,
                actual_in=0.5,
                accepted=False,
            ),
            Transition(
                run_id=1,
                round_idx=2,
                diff_json={},
                predicted_in=0.3,
                actual_in=0.1,
                accepted=False,
            ),
            Transition(
                run_id=1,
                round_idx=3,
                diff_json={},
                predicted_in=None,
                actual_in=0.9,
                accepted=False,
            ),
            Transition(
                run_id=2,
                round_idx=1,
                diff_json={},
                predicted_in=0.0,
                actual_in=1.0,
                accepted=False,
            ),
        ]
    )
    session.flush()
    assert world_model.compute_bias(session, 1) == pytest.approx(-0.05)
    assert world_model.compute_bias(session, 1, before_round=2) == pytest.approx(0.1)
    assert world_model.compute_bias(session, 2) == pytest.approx(0.15)
    assert world_model.compute_bias(session, 99) == pytest.approx(0.0)

    recent = world_model.recent_transitions(session, 1, n=2)
    assert [row["round"] for row in recent] == [2, 3]
    session.add_all(
        [
            Transition(
                run_id=3,
                round_idx=idx,
                diff_json={},
                predicted_in=0.2,
                actual_in=0.3,
                accepted=False,
            )
            for idx in range(3)
        ]
    )
    session.flush()
    last_two = world_model.recent_transitions(session, 3, n=2)
    assert [row["round"] for row in last_two] == [1, 2]


def test_world_model_predict_dry_run(monkeypatch):
    monkeypatch.setattr(world_model.settings, "dry_run", True)
    session = _session()
    session.add(Run(id=1, status="running", budget_usd=3.0, config_json={}, rounds=1))
    session.flush()
    path = {
        "harness": harness.load_base(),
        "behavior": "behavior",
        "q_in": 0.5,
        "q_out": 0.5,
        "ops": [{"op": "replace", "path": "/temperature", "value": 0.5}],
        "rationale": "test",
    }
    result = world_model.predict_batch(session, run_id=1, round_idx=1, depth=2, paths=[path])
    assert len(result) == 1
    assert result[0] is not None
    assert result[0]["predicted_in"] == pytest.approx(0.5)
    calls = session.scalars(select(LlmCall)).all()
    assert len(calls) == 1
    assert calls[0].role == "world_model"
    assert calls[0].run_id == 1


def test_planner():
    pred1 = [
        {"predicted_in": 0.6},
        {"predicted_in": 0.4},
        None,
    ]
    pred2 = [{"predicted_in": 0.0}, {"predicted_in": 1.0}, None]
    values = planner.path_values(pred1[:2], pred2[:2])
    assert values == pytest.approx([0.7 * 0.6 + 0.3 * 0.0, 0.7 * 0.4 + 0.3 * 1.0])
    assert planner.path_values(pred1, pred2)[2] == pytest.approx(-1.0)
    assert planner.path_values(pred1[:2], None) == pytest.approx([0.7 * 0.6, 0.7 * 0.4])
    assert planner.select(pred1[:2], pred2[:2]) == 1
    assert planner.select(pred1[:2], None) == 0

    tied = [{"predicted_in": 0.5}, {"predicted_in": 0.5}]
    assert planner.select(tied, [None, None]) == 0
    assert planner.select([], []) is None
    assert planner.select([None, None], [None, None]) is None

    pred = {"predicted_in": 0.9, "predicted_out": 0.2}
    calibrated = planner.calibrate(pred, 0.3)
    assert calibrated is not pred
    assert calibrated["predicted_in"] == pytest.approx(1.0)
    assert calibrated["predicted_out"] == 0.2
    assert pred["predicted_in"] == pytest.approx(0.9)
    low = planner.calibrate({"predicted_in": 0.1}, -0.3)
    assert low["predicted_in"] == pytest.approx(0.0)
    assert planner.calibrate(None, 0.1) is None


def test_validate_followups():
    base = harness.load_base()
    candidates = proposer.validate_edits(
        base,
        [
            {
                "rationale": "temp",
                "ops": [{"op": "replace", "path": "/temperature", "value": 0.5}],
            },
            {
                "rationale": "check",
                "ops": [{"op": "replace", "path": "/self_check", "value": True}],
            },
        ],
        2,
    )
    raw = [
        {
            "rationale": "follow up",
            "ops": [{"op": "add", "path": "/hints/-", "value": "Be concise."}],
        },
        {
            "rationale": "invalid",
            "ops": [{"op": "replace", "path": "/unknown", "value": 1}],
        },
    ]
    out = proposer.validate_followups(candidates, raw)
    assert len(out) == 2
    first = out[0]
    assert first is not None
    assert first["rationale"] == "follow up"
    assert first["ops"] == raw[0]["ops"]
    assert first["harness"]["version"] == base["version"] + 2
    assert first["hash"] == harness.harness_hash(first["harness"])
    assert out[1] is None

    assert proposer.validate_followups([candidates[1]], [{"ops": []}]) == [None]
    noop_ops = [{"op": "replace", "path": "/self_check", "value": True}]
    assert proposer.validate_followups([candidates[1]], [{"ops": noop_ops}]) == [None]
    dup_candidates = [
        candidates[0],
        {
            "rationale": "",
            "ops": candidates[0]["ops"],
            "harness": candidates[0]["harness"],
            "hash": candidates[0]["hash"],
        },
    ]
    dup_raw = [{"ops": [{"op": "replace", "path": "/few_shot", "value": "one"}]}] * 2
    dup_out = proposer.validate_followups(dup_candidates, dup_raw)
    assert dup_out[0] is not None
    assert dup_out[1] is None

    missing = proposer.validate_followups(candidates, [])
    assert missing == [None, None]


def test_propose_followups_alignment(monkeypatch):
    session = _session()
    base = harness.load_base()
    candidates = proposer.validate_edits(
        base,
        [
            {
                "rationale": "temp",
                "ops": [{"op": "replace", "path": "/temperature", "value": 0.5}],
            },
            {
                "rationale": "check",
                "ops": [{"op": "replace", "path": "/self_check", "value": True}],
            },
            {
                "rationale": "tokens",
                "ops": [{"op": "replace", "path": "/max_tokens", "value": 800}],
            },
        ],
        3,
    )
    edits = [
        {
            "rationale": "hint",
            "ops": [{"op": "add", "path": "/hints/-", "value": "Be concise."}],
        },
        {
            "rationale": "few shot",
            "ops": [{"op": "replace", "path": "/few_shot", "value": "one"}],
        },
    ]

    def fake_chat(*args, **kwargs):
        return json.dumps({"edits": edits})

    monkeypatch.setattr(proposer.llm, "chat", fake_chat)
    prediction = {
        "predicted_in": 0.6,
        "predicted_out": 0.5,
        "predicted_behavior": "better",
        "confidence": 0.7,
    }
    out = proposer.propose_followups(
        session,
        run_id=1,
        round_idx=1,
        candidates=candidates,
        predictions=[prediction, None, prediction],
        behavior="behavior",
        q_in=0.5,
        q_out=0.4,
        transitions=[],
    )
    assert len(out) == 3
    assert out[0] is not None
    assert out[0]["harness"]["version"] == base["version"] + 2
    assert out[1] is None
    assert out[2] is not None
    assert out[2]["harness"]["version"] == base["version"] + 2
    assert out[0]["ops"] == edits[0]["ops"]
    assert out[2]["ops"] == edits[1]["ops"]
