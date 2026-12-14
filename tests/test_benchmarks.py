import json
from pathlib import Path

import pytest

from harnessworld import benchmarks

ROOT = Path(__file__).resolve().parents[1]
SPLITS_PATH = ROOT / "data" / "splits.json"


def _splits() -> dict:
    if not SPLITS_PATH.exists():
        pytest.skip("data/splits.json missing; run fetch-data first")
    return json.loads(SPLITS_PATH.read_text(encoding="utf-8"))


def test_splits_disjoint_and_sized() -> None:
    splits = _splits()
    for name in ("humaneval", "spider"):
        held_in = splits["held_in"][name]
        held_out = splits["held_out"][name]
        assert len(held_in) == 30
        assert len(held_out) == 20
        in_ids = {task["task_id"] for task in held_in}
        out_ids = {task["task_id"] for task in held_out}
        assert len(in_ids) == 30
        assert len(out_ids) == 20
        assert in_ids.isdisjoint(out_ids)
    assert benchmarks.split_hash(benchmarks.build_splits()) == benchmarks.split_hash(splits)


def test_spider_rejects_non_select() -> None:
    task = {"db_path": "nope", "query": "SELECT 1"}
    assert benchmarks.grade_spider(task, "DROP TABLE t") == 0.0
    assert benchmarks.grade_spider(task, "delete from t") == 0.0
    assert benchmarks.grade_spider(task, "select 1; select 2") == 0.0
    assert benchmarks.grade_spider(task, "select 1; DROP TABLE t") == 0.0


def test_spider_gold_scores_one() -> None:
    task = _splits()["held_in"]["spider"][0]
    assert benchmarks.grade_spider(task, task["query"]) == 1.0


def test_spider_accepts_leading_comment() -> None:
    task = _splits()["held_in"]["spider"][0]
    assert benchmarks.grade_spider(task, "-- note\n" + task["query"]) == 1.0
