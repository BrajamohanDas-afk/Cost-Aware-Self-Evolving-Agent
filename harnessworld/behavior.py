from harnessworld import llm
from harnessworld.config import settings


def _template(results: list[dict]) -> str:
    total = len(results)
    passed = sum(1 for r in results if r.get("passed"))
    lines = [f"Held-in: {passed}/{total} passed"]
    for bench in ("humaneval", "spider"):
        rows = [r for r in results if r.get("benchmark") == bench]
        lines.append(f"{bench} {sum(1 for r in rows if r.get('passed'))}/{len(rows)}")
    failing = [str(r["task_id"]) for r in results if not r.get("passed")]
    if failing:
        lines.append("Failing: " + ", ".join(failing[:5]))
    errors = sum(1 for r in results if r.get("error"))
    if errors:
        lines.append(f"Errors: {errors}")
    return "\n".join(lines)


def summarize(
    session, *, run_id: int, round_idx: int, results: list[dict], use_llm: bool = True
) -> str:
    if not results or not use_llm:
        return _template(results)
    total = len(results)
    passed = sum(1 for r in results if r.get("passed"))
    lines = [f"passed {passed}/{total}"]
    for bench in ("humaneval", "spider"):
        rows = [r for r in results if r.get("benchmark") == bench]
        lines.append(f"{bench} {sum(1 for r in rows if r.get('passed'))}/{len(rows)}")
    failing = [r for r in results if not r.get("passed")][:30]
    for r in failing:
        err = str(r.get("error") or "")[:80]
        lines.append(f"{r.get('benchmark')}/{r.get('task_id')}: {err}")
    digest = "\n".join(lines[:40])
    messages = [
        {
            "role": "system",
            "content": (
                "Summarize the agent's held-in benchmark behavior in at most 100 "
                "words: what works, what fails, likely causes. Plain text, no markdown."
            ),
        },
        {"role": "user", "content": digest},
    ]
    try:
        content = llm.chat(
            session,
            run_id=run_id,
            role="behavior",
            messages=messages,
            model=settings.local_model,
            provider="ollama",
            max_tokens=300,
            temperature=0.2,
            round_idx=round_idx,
        )
    except llm.BudgetExceeded:
        raise
    except Exception:  # noqa: BLE001 - deliberate fallback to template summary
        return _template(results)
    return content.strip() or _template(results)
