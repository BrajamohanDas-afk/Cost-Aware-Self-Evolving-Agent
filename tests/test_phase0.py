from sqlalchemy import create_engine, inspect

from harnessworld.db import Base

EXPECTED_TABLES = {
    "runs",
    "harnesses",
    "rounds",
    "predictions",
    "transitions",
    "llm_calls",
    "task_runs",
    "llm_cache",
}


def test_schema_creates_all_tables():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    assert set(inspect(engine).get_table_names()) == EXPECTED_TABLES
    assert inspect(engine).get_pk_constraint("llm_cache")["constrained_columns"] == ["key"]
