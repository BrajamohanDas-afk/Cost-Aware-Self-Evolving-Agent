"""Prompt construction and answer parsing for the task-solving agent."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from harnessworld import llm
from harnessworld.benchmarks import SPIDER_DIR
from harnessworld.config import settings

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

FEW_SHOT: dict[str, str] = {
    "human": (
        'Example:\n```python\ndef double(x):\n    """Return x doubled."""\n    return x * 2\n```'
    ),
    "sql": ("Example:\n```sql\nSELECT name FROM students WHERE age > 18;\n```"),
}

FEW_SHOT_COMPACT: dict[str, str] = {
    "human": "Example:\n```python\ndef double(x): return x * 2\n```",
    "sql": "Example:\n```sql\nSELECT name FROM students WHERE age > 18;\n```",
}

_TABLES: dict[str, str] | None = None
_FENCE = re.compile(r"```[ \t]*[A-Za-z0-9_+-]*[ \t]*\n(.*?)```", re.DOTALL)


def schema_for(db_id: str) -> str:
    global _TABLES
    if _TABLES is None:
        raw = json.loads((SPIDER_DIR / "tables.json").read_text(encoding="utf-8"))
        _TABLES = {}
        for db in raw:
            idx_by_table: dict[int, list[int]] = {}
            for (table_idx, _), col_type in zip(db["column_names_original"], db["column_types"]):
                if table_idx == -1:
                    continue
                idx_by_table.setdefault(table_idx, []).append(col_type)
            cols_by_table: dict[int, list[str]] = {}
            for table_idx, col_name in db["column_names_original"]:
                if table_idx == -1:
                    continue
                cols_by_table.setdefault(table_idx, []).append(col_name)
            lines = []
            for table_idx, table_name in enumerate(db["table_names_original"]):
                cols = [
                    f"{col} {col_type}"
                    for col, col_type in zip(
                        cols_by_table.get(table_idx, []),
                        idx_by_table.get(table_idx, []),
                    )
                ]
                lines.append(f"{table_name}({', '.join(cols)})")
            _TABLES[db["db_id"]] = "\n".join(lines)
    return _TABLES[db_id]


def _exemplar(benchmark: str, mode: str) -> str:
    key = "sql" if benchmark == "spider" else "human"
    if mode == "compact":
        return FEW_SHOT_COMPACT[key]
    return FEW_SHOT[key]


def build_messages(task: dict, harness: dict, benchmark: str) -> list[dict]:
    if benchmark not in ("humaneval", "spider"):
        raise ValueError(f"unknown benchmark: {benchmark}")
    parts = [harness["system_prompt"]]
    if harness.get("hints"):
        parts.append("Hints:\n" + "\n".join(f"- {h}" for h in harness["hints"]))
    if harness.get("self_check"):
        parts.append("Check your answer against all requirements before replying.")
    mode = harness.get("few_shot", "none")
    if mode != "none":
        parts.append(_exemplar(benchmark, mode))
    if benchmark == "humaneval":
        user = (
            task["prompt"] + "\nReturn only the remaining indented function body in one fenced "
            "python block. Do not repeat the def line or docstring."
        )
    else:
        user = (
            f"Schema:\n{schema_for(task['db_id'])}\n\n"
            f"Question: {task['question']}\n"
            "Return one SQLite SELECT query in a fenced sql block."
        )
    return [
        {"role": "system", "content": "\n\n".join(parts)},
        {"role": "user", "content": user},
    ]


def parse_answer(text: str, benchmark: str) -> str:
    match = _FENCE.search(text or "")
    if match is None and "```" in (text or ""):
        raise ValueError("unclosed fence")
    content = match.group(1) if match else (text or "")
    if benchmark == "spider":
        content = content.strip()
    else:
        content = content.strip("\n").rstrip()
    if not content.strip():
        raise ValueError("empty answer")
    return content


def solve(
    session: Session,
    run_id: int,
    task: dict,
    benchmark: str,
    harness: dict,
    round_idx: int | None = None,
) -> str:
    messages = build_messages(task, harness, benchmark)
    # task role cap 700 per PROJECT.md §10.4
    max_tokens = min(harness["max_tokens"], 700)
    content = llm.chat(
        session,
        run_id=run_id,
        role="task",
        messages=messages,
        model=settings.cheap_model,
        temperature=harness["temperature"],
        max_tokens=max_tokens,
        round_idx=round_idx,
    )
    try:
        return parse_answer(content, benchmark)
    except ValueError:
        if not harness.get("retry_on_parse_error"):
            raise
        block = "python" if benchmark == "humaneval" else "sql"
        messages.append({"role": "assistant", "content": content})
        messages.append(
            {"role": "user", "content": f"Return only a non-empty fenced {block} block."}
        )
        content = llm.chat(
            session,
            run_id=run_id,
            role="task",
            messages=messages,
            model=settings.cheap_model,
            temperature=harness["temperature"],
            max_tokens=max_tokens,
            round_idx=round_idx,
        )
        return parse_answer(content, benchmark)
