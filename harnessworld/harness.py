import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_PATH = ROOT / "harnessworld" / "harnesses" / "base.json"

_KEYS = {
    "version",
    "system_prompt",
    "hints",
    "self_check",
    "retry_on_parse_error",
    "max_tokens",
    "temperature",
    "few_shot",
}
_ALLOWED = {
    "system_prompt",
    "hints",
    "self_check",
    "retry_on_parse_error",
    "max_tokens",
    "temperature",
    "few_shot",
}


def load_base() -> dict:
    return json.loads(BASE_PATH.read_text(encoding="utf-8"))


def validate(h: dict) -> None:
    if not isinstance(h, dict):
        raise ValueError("harness must be an object")
    if set(h) != _KEYS:
        raise ValueError("harness keys mismatch")
    v = h["version"]
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise ValueError("invalid version")
    p = h["system_prompt"]
    if not isinstance(p, str) or not 20 <= len(p) <= 2000:
        raise ValueError("invalid system_prompt")
    hints = h["hints"]
    if not isinstance(hints, list) or len(hints) > 5:
        raise ValueError("invalid hints")
    for item in hints:
        if not isinstance(item, str) or len(item) > 200:
            raise ValueError("invalid hint")
    for key in ("self_check", "retry_on_parse_error"):
        if not isinstance(h[key], bool):
            raise ValueError(f"invalid {key}")
    mt = h["max_tokens"]
    if isinstance(mt, bool) or not isinstance(mt, int) or not 100 <= mt <= 1500:
        raise ValueError("invalid max_tokens")
    t = h["temperature"]
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0.0 <= t <= 1.0:
        raise ValueError("invalid temperature")
    fs = h["few_shot"]
    if not isinstance(fs, str) or fs not in {"none", "one", "compact"}:
        raise ValueError("invalid few_shot")


def apply_diff(h: dict, ops: list[dict]) -> dict:
    d = copy.deepcopy(h)
    if not isinstance(ops, list):
        raise ValueError("ops must be a list")
    for op in ops:
        if not isinstance(op, dict):
            raise ValueError("op must be an object")
        kind = op.get("op")
        path = op.get("path")
        if not isinstance(path, str):
            raise ValueError("missing path")
        if kind == "add" and path == "/hints/-":
            if not isinstance(op.get("value"), str):
                raise ValueError("hint must be a string")
            if not isinstance(d.get("hints"), list):
                raise ValueError("invalid hints")
            d["hints"].append(op["value"])
            continue
        if not path.startswith("/") or path[1:] not in _ALLOWED:
            raise ValueError(f"disallowed path: {path}")
        key = path[1:]
        if kind == "replace":
            if key not in d or "value" not in op:
                raise ValueError("invalid replace")
            d[key] = copy.deepcopy(op["value"])
        elif kind == "add":
            if "value" not in op:
                raise ValueError("missing value")
            d[key] = copy.deepcopy(op["value"])
        elif kind == "remove":
            if key not in d:
                raise ValueError("missing key")
            del d[key]
        else:
            raise ValueError(f"unknown op: {kind}")
    v = d.get("version")
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError("invalid version")
    d["version"] = v + 1
    validate(d)
    return d


def harness_hash(h: dict) -> str:
    canonical = json.dumps(h, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
