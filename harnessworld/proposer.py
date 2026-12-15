import json

from harnessworld import harness, llm
from harnessworld.config import settings

_DOMAIN = (
    "HumanEval: Python function completion (answer = remaining indented body in a fenced python block); "
    "Spider: SQLite text-to-SQL (answer = SELECT in a fenced sql block)"
)

_ALLOWED = (
    "/system_prompt (str 20-2000), /hints (list of <=5 str <=200, append via add /hints/-, "
    "or replace /hints with the full updated list), /self_check (bool), "
    "/retry_on_parse_error (bool), /max_tokens (int 100-1500), /temperature (float 0-1), "
    "/few_shot (none|one|compact)"
)

_OPS = 'Ops are {"op": "replace"|"add", "path": ..., "value": ...}.'

_SYSTEM = f"""You are the HarnessWorld proposer editing a declarative JSON harness.
Allowed paths: {_ALLOWED}.
{_OPS}
Respond ONLY strict JSON {{"edits": [{{"rationale": "short reason tied to observed failures", "ops": [...]}}]}}
with at most k edits, each a meaningfully different behavior change."""

_FOLLOWUP_SYSTEM = f"""You are the HarnessWorld proposer. For each listed candidate, propose ONE follow-up edit
conditioned on its predicted successor state. Allowed paths: {_ALLOWED}.
{_OPS}
Respond ONLY strict JSON {{"edits": [{{"rationale": "...", "ops": [...]}}, ...]}} in the same order as listed."""


def _loads_json(text: str):
    s = text.strip()
    if s.startswith("```"):
        end = s.find("\n")
        if end != -1:
            s = s[end + 1 :]
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3].rstrip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        i, j = s.find("{"), s.rfind("}")
        if i != -1 and j > i:
            try:
                return json.loads(s[i : j + 1])
            except json.JSONDecodeError:
                pass
    raise ValueError("invalid JSON")


def validate_edits(harness_state: dict, raw: list, k: int) -> list[dict]:
    base_hash = harness.harness_hash(harness_state)
    seen: set[str] = set()
    out: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        ops = item.get("ops")
        if not isinstance(ops, list) or not ops:
            continue
        rationale = item.get("rationale") if isinstance(item.get("rationale"), str) else ""
        try:
            new = harness.apply_diff(harness_state, ops)
        except ValueError:
            continue
        if {k: v for k, v in new.items() if k != "version"} == {
            k: v for k, v in harness_state.items() if k != "version"
        }:
            continue
        h = harness.harness_hash(new)
        if h == base_hash or h in seen:
            continue
        seen.add(h)
        out.append({"rationale": rationale, "ops": ops, "harness": new, "hash": h})
        if len(out) == k:
            break
    return out


def _valid_shape(parsed) -> bool:
    return isinstance(parsed, dict) and isinstance(parsed.get("edits"), list)


def _parse_with_retry(session, *, run_id, round_idx, messages) -> dict | None:
    content = llm.chat(
        session,
        run_id=run_id,
        role="proposer",
        messages=messages,
        model=settings.strong_model,
        temperature=0.2,
        max_tokens=1500,
        json_mode=True,
        round_idx=round_idx,
    )
    try:
        parsed = _loads_json(content)
        if _valid_shape(parsed):
            return parsed
    except ValueError:
        pass
    messages2 = messages + [
        {"role": "assistant", "content": content},
        {"role": "user", "content": "Return only valid JSON matching the schema."},
    ]
    content = llm.chat(
        session,
        run_id=run_id,
        role="proposer",
        messages=messages2,
        model=settings.strong_model,
        temperature=0.2,
        max_tokens=1500,
        json_mode=True,
        round_idx=round_idx,
    )
    try:
        parsed = _loads_json(content)
    except ValueError:
        return None
    return parsed if _valid_shape(parsed) else None


def propose(
    session,
    *,
    run_id: int,
    round_idx: int,
    harness_state: dict,
    behavior: str,
    q_in: float,
    q_out: float,
    k: int,
    transitions: list[dict] | None = None,
) -> list[dict]:
    payload = {
        "domain": _DOMAIN,
        "harness": harness_state,
        "behavior": behavior,
        "q_in": q_in,
        "q_out": q_out,
        "recent_transitions": transitions or [],
        "k": k,
    }
    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": json.dumps(payload, sort_keys=True)},
    ]
    parsed = _parse_with_retry(session, run_id=run_id, round_idx=round_idx, messages=messages)
    if parsed is None:
        return []
    return validate_edits(harness_state, parsed["edits"], k)


def validate_followups(candidates: list[dict], raw: list) -> list[dict | None]:
    seen: set[str] = set()
    out: list[dict | None] = []
    for i in range(len(candidates)):
        item = raw[i] if i < len(raw) else None
        ops = item.get("ops") if isinstance(item, dict) else None
        if not isinstance(ops, list) or not ops:
            out.append(None)
            continue
        rationale = item.get("rationale") if isinstance(item.get("rationale"), str) else ""
        base = candidates[i]["harness"]
        try:
            new = harness.apply_diff(base, ops)
        except ValueError:
            out.append(None)
            continue
        if {k: v for k, v in new.items() if k != "version"} == {
            k: v for k, v in base.items() if k != "version"
        }:
            out.append(None)
            continue
        h = harness.harness_hash(new)
        if h in seen:
            out.append(None)
            continue
        seen.add(h)
        out.append({"rationale": rationale, "ops": ops, "harness": new, "hash": h})
    return out


def propose_followups(
    session,
    *,
    run_id: int,
    round_idx: int,
    candidates: list[dict],
    predictions: list[dict | None],
    behavior: str,
    q_in: float,
    q_out: float,
    transitions: list[dict] | None = None,
) -> list[dict | None]:
    valid = [
        i for i in range(len(candidates)) if i < len(predictions) and predictions[i] is not None
    ]
    if not valid:
        return [None] * len(candidates)
    listed = [
        {
            "candidate_idx": i,
            "harness": candidates[i]["harness"],
            "ops": candidates[i]["ops"],
            "rationale": candidates[i]["rationale"],
            "predicted_behavior": predictions[i]["predicted_behavior"],
            "predicted_in": predictions[i]["predicted_in"],
            "predicted_out": predictions[i]["predicted_out"],
        }
        for i in valid
    ]
    payload = {
        "domain": _DOMAIN,
        "candidates": listed,
        "behavior": behavior,
        "q_in": q_in,
        "q_out": q_out,
        "recent_transitions": transitions or [],
    }
    messages = [
        {"role": "system", "content": _FOLLOWUP_SYSTEM},
        {"role": "user", "content": json.dumps(payload, sort_keys=True)},
    ]
    parsed = _parse_with_retry(session, run_id=run_id, round_idx=round_idx, messages=messages)
    raw: list = [None] * len(candidates)
    if parsed is not None:
        edits = parsed["edits"]
        for pos, i in enumerate(valid):
            if pos < len(edits):
                raw[i] = edits[pos]
    return validate_followups(candidates, raw)
