import hashlib
import json
import time

import openai
from openai import OpenAI
from sqlalchemy import func

from harnessworld.config import PRICES, REASONING_MODELS, settings
from harnessworld.db import LlmCache, LlmCall, Run


class BudgetExceeded(RuntimeError):
    pass


_NO_RETRY_STATUS = (400, 401, 403)


def _fake(role: str, messages: list[dict] | None = None) -> str:
    if role == "task":
        return "```python\ndef solution():\n    return 0\n```"
    if role == "proposer":
        h = {}
        for m in messages or []:
            if m.get("role") != "user":
                continue
            try:
                payload = json.loads(m.get("content", ""))
            except (TypeError, ValueError):
                payload = {}
            if isinstance(payload, dict):
                if isinstance(payload.get("harness"), dict):
                    h = payload["harness"]
                elif (
                    isinstance(payload.get("candidates"), list)
                    and payload["candidates"]
                    and isinstance(payload["candidates"][0], dict)
                    and isinstance(payload["candidates"][0].get("harness"), dict)
                ):
                    h = payload["candidates"][0]["harness"]
            break
        current = float(h.get("temperature", 0.2))
        new = 0.3 if abs(current - 0.2) < 1e-9 else 0.2
        return json.dumps(
            {
                "edits": [
                    {
                        "rationale": "Fake dry-run edit: adjust temperature.",
                        "ops": [{"op": "replace", "path": "/temperature", "value": new}],
                    }
                ]
            }
        )
    if role == "world_model":
        return (
            '{"predictions": [{"predicted_in": 0.5, "predicted_out": 0.5, '
            '"predicted_behavior": "Fake prediction.", "confidence": 0.5}]}'
        )
    if role == "behavior":
        return "The agent answered tasks without errors."
    return "ok"


def _cache_key(
    provider: str,
    model: str,
    temperature: float,
    max_tokens: int,
    json_mode: bool,
    messages: list[dict],
) -> str:
    raw = f"{provider}|{model}|{temperature}|{max_tokens}|{int(json_mode)}|" + json.dumps(
        messages, sort_keys=True
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def _complete(
    *,
    model: str,
    provider: str,
    messages: list[dict],
    temperature: float,
    max_tokens: int,
    json_mode: bool,
) -> tuple[str, int, int, int]:
    if provider == "openrouter":
        if not settings.openrouter_api_key:
            raise RuntimeError("OPENROUTER_API_KEY is required for openrouter")
        client = OpenAI(
            api_key=settings.openrouter_api_key,
            base_url="https://openrouter.ai/api/v1",
        )
    elif provider == "ollama":
        client = OpenAI(api_key="ollama", base_url=settings.ollama_base_url)
    else:
        raise ValueError(f"unknown provider: {provider}")

    fmt = {"type": "json_object"} if json_mode else openai.NOT_GIVEN
    extra = (
        {"extra_body": {"reasoning": {"max_tokens": settings.reasoning_max_tokens}}}
        if model in REASONING_MODELS
        else {}
    )
    start = time.perf_counter()
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=fmt,
                **extra,
            )
            break
        except openai.APIStatusError as exc:
            if exc.status_code in _NO_RETRY_STATUS:
                raise
            if attempt == 2:
                raise
            time.sleep(1 if attempt == 0 else 2)
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1 if attempt == 0 else 2)
    ms = int((time.perf_counter() - start) * 1000)
    content = resp.choices[0].message.content or ""
    usage = resp.usage
    if usage is None:
        raise RuntimeError("provider returned no usage")
    p = int(usage.prompt_tokens or 0)
    c = int(usage.completion_tokens or 0)
    return content, p, c, ms


def chat(
    session,
    *,
    run_id: int,
    role: str,
    messages: list[dict],
    model: str,
    provider: str = "openrouter",
    temperature: float = 0.2,
    max_tokens: int = 700,
    json_mode: bool = False,
    round_idx: int | None = None,
) -> str:
    run = session.get(Run, run_id)
    if run is None:
        raise ValueError(f"run {run_id} not found")
    if run.budget_usd is None:
        raise ValueError("run has no budget")

    eff = "fake" if (provider == "fake" or settings.dry_run) else provider
    if eff not in ("fake", "openrouter", "ollama"):
        raise ValueError(f"unknown provider: {provider}")

    key = _cache_key(eff, model, temperature, max_tokens, json_mode, messages)

    cached = session.get(LlmCache, key)
    if cached is not None:
        payload = cached.response_json or {}
        session.add(
            LlmCall(
                run_id=run_id,
                round_idx=round_idx,
                role=role,
                provider=eff,
                model=model,
                prompt_tokens=payload.get("prompt_tokens", 0),
                completion_tokens=payload.get("completion_tokens", 0),
                usd=0.0,
                latency_ms=0,
                cached=True,
            )
        )
        session.flush()
        session.commit()
        return payload.get("content", "")

    spent = (
        session.query(func.coalesce(func.sum(LlmCall.usd), 0.0))
        .filter(LlmCall.run_id == run_id)
        .scalar()
    )
    if spent >= run.budget_usd:
        raise BudgetExceeded(f"spent {spent} >= budget {run.budget_usd}")

    if eff == "fake":
        content = _fake(role, messages)
        p = c = 0
        usd = 0.0
        ms = 0
    else:
        content, p, c, ms = _complete(
            model=model,
            provider=eff,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        if eff == "ollama":
            usd = 0.0
        else:
            if model not in PRICES:
                raise ValueError(f"no price for model: {model}")
            in_price, out_price = PRICES[model]
            usd = p / 1e6 * in_price + c / 1e6 * out_price

    session.add(
        LlmCache(
            key=key,
            model=model,
            response_json={
                "content": content,
                "prompt_tokens": p,
                "completion_tokens": c,
            },
        )
    )
    session.add(
        LlmCall(
            run_id=run_id,
            round_idx=round_idx,
            role=role,
            provider=eff,
            model=model,
            prompt_tokens=p,
            completion_tokens=c,
            usd=usd,
            latency_ms=ms,
            cached=False,
        )
    )
    session.flush()
    session.commit()
    return content
