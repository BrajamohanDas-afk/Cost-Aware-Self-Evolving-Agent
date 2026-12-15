import json
import re

from harnessworld import llm
from harnessworld.config import settings
from harnessworld.db import Transition

DOMAIN = "HumanEval (Python function body completion) and Spider (SQLite text-to-SQL)"

_SYSTEM = (
    "You are a World Model predicting benchmark outcomes of harness edits without "
    "executing them. Respond ONLY with strict JSON matching "
    '{"predictions": [{"predicted_in": 0-1 float, "predicted_out": 0-1 float, '
    '"predicted_behavior": "<=10 words", "confidence": 0-1 float}]}, one entry per '
    "path in the same order."
)


def _loads_json(text: str) -> object:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[A-Za-z0-9_+-]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end > start:
            return json.loads(raw[start : end + 1])
        raise ValueError("invalid JSON") from None


def _is_num(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def parse_predictions(text: str, n: int) -> list[dict | None]:
    try:
        parsed = _loads_json(text)
    except ValueError:
        return [None] * n
    if not isinstance(parsed, dict) or not isinstance(parsed.get("predictions"), list):
        return [None] * n
    out: list[dict | None] = []
    for entry in parsed["predictions"][:n]:
        if (
            not isinstance(entry, dict)
            or not _is_num(entry.get("predicted_in"))
            or not _is_num(entry.get("predicted_out"))
            or not 0 <= entry["predicted_in"] <= 1
            or not 0 <= entry["predicted_out"] <= 1
        ):
            out.append(None)
            continue
        behavior = entry.get("predicted_behavior")
        confidence = entry.get("confidence")
        out.append(
            {
                "predicted_in": float(entry["predicted_in"]),
                "predicted_out": float(entry["predicted_out"]),
                "predicted_behavior": behavior if isinstance(behavior, str) else "",
                "confidence": (
                    float(confidence) if _is_num(confidence) and 0 <= confidence <= 1 else 0.0
                ),
            }
        )
    out.extend([None] * (n - len(out)))
    return out


def compute_bias(session, run_id: int, before_round: int | None = None) -> float:
    query = session.query(Transition).filter(Transition.run_id == run_id)
    if before_round is not None:
        query = query.filter(Transition.round_idx < before_round)
    deltas = [
        actual - predicted
        for predicted, actual in query.with_entities(
            Transition.predicted_in, Transition.actual_in
        ).all()
        if predicted is not None and actual is not None
    ]
    if not deltas:
        return 0.0
    return max(-0.15, min(0.15, sum(deltas) / len(deltas)))


def recent_transitions(session, run_id: int, n: int = 8) -> list[dict]:
    rows = (
        session.query(Transition)
        .filter(Transition.run_id == run_id)
        .order_by(Transition.round_idx.desc(), Transition.id.desc())
        .limit(n)
        .all()
    )
    return [
        {
            "round": row.round_idx,
            "diff": row.diff_json,
            "predicted_in": row.predicted_in,
            "actual_in": row.actual_in,
            "accepted": row.accepted,
        }
        for row in reversed(rows)
    ]


def predict_batch(
    session,
    *,
    run_id: int,
    round_idx: int,
    depth: int,
    paths: list[dict],
    transitions: list[dict] | None = None,
) -> list[dict | None]:
    if not paths:
        return []
    payload = {
        "domain": DOMAIN,
        "depth": depth,
        "paths": [
            {
                "harness": p["harness"],
                "behavior": p["behavior"],
                "q_in": p["q_in"],
                "q_out": p["q_out"],
                "edit": {"ops": p["ops"], "rationale": p["rationale"]},
            }
            for p in paths
        ],
        "recent_transitions": transitions or [],
    }
    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": json.dumps(payload)},
    ]
    content = llm.chat(
        session,
        run_id=run_id,
        role="world_model",
        messages=messages,
        model=settings.strong_model,
        max_tokens=1200,
        json_mode=True,
        temperature=0.2,
        round_idx=round_idx,
    )
    preds = parse_predictions(content, len(paths))
    if all(p is None for p in preds):
        messages = [
            *messages,
            {"role": "assistant", "content": content},
            {"role": "user", "content": "Return only valid JSON matching the schema."},
        ]
        content = llm.chat(
            session,
            run_id=run_id,
            role="world_model",
            messages=messages,
            model=settings.strong_model,
            max_tokens=1200,
            json_mode=True,
            temperature=0.2,
            round_idx=round_idx,
        )
        return parse_predictions(content, len(paths))
    return preds
