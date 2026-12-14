from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    func,
)
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from harnessworld.config import settings


class Base(DeclarativeBase):
    pass


engine = create_engine(settings.database_url, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


class Run(Base):
    __tablename__ = "runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    status = Column(String)
    stage = Column(String, nullable=True)
    config_json = Column(JSON)
    rounds = Column(Integer)
    budget_usd = Column(Float)
    spent_usd = Column(Float, default=0)
    q_in_start = Column(Float, nullable=True)
    q_out_start = Column(Float, nullable=True)
    q_in_final = Column(Float, nullable=True)
    q_out_final = Column(Float, nullable=True)
    split_hash = Column(String, nullable=True)
    error = Column(Text, nullable=True)


class Harness(Base):
    __tablename__ = "harnesses"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(Integer)
    round_idx = Column(Integer)
    parent_id = Column(Integer, nullable=True)
    json = Column(JSON)
    hash = Column(String)
    diff_json = Column(JSON, nullable=True)
    rationale = Column(Text, nullable=True)


class Round(Base):
    __tablename__ = "rounds"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(Integer)
    idx = Column(Integer)
    parent_harness_id = Column(Integer, nullable=True)
    selected_harness_id = Column(Integer, nullable=True)
    predicted_in = Column(Float, nullable=True)
    predicted_out = Column(Float, nullable=True)
    actual_in = Column(Float, nullable=True)
    actual_out = Column(Float, nullable=True)
    accepted = Column(Boolean, nullable=True)
    behavior = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(Integer)
    round_idx = Column(Integer)
    candidate_idx = Column(Integer)
    depth = Column(Integer)
    edit_json = Column(JSON)
    predicted_in = Column(Float)
    predicted_out = Column(Float)
    behavior = Column(Text, nullable=True)
    confidence = Column(Float, nullable=True)
    actual_in = Column(Float, nullable=True)
    actual_out = Column(Float, nullable=True)


class Transition(Base):
    __tablename__ = "transitions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(Integer)
    round_idx = Column(Integer)
    diff_json = Column(JSON)
    pre_behavior = Column(Text, nullable=True)
    post_behavior = Column(Text, nullable=True)
    predicted_in = Column(Float, nullable=True)
    actual_in = Column(Float, nullable=True)
    predicted_out = Column(Float, nullable=True)
    actual_out = Column(Float, nullable=True)
    accepted = Column(Boolean)


class LlmCall(Base):
    __tablename__ = "llm_calls"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(Integer)
    round_idx = Column(Integer, nullable=True)
    role = Column(String)
    provider = Column(String)
    model = Column(String)
    prompt_tokens = Column(Integer)
    completion_tokens = Column(Integer)
    usd = Column(Float)
    latency_ms = Column(Integer, nullable=True)
    cached = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class TaskRun(Base):
    __tablename__ = "task_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(Integer)
    round_idx = Column(Integer)
    benchmark = Column(String)
    task_id = Column(String)
    split = Column(String)
    score = Column(Float, nullable=True)
    passed = Column(Boolean, nullable=True)
    error = Column(Text, nullable=True)
    latency_ms = Column(Integer, nullable=True)


class LlmCache(Base):
    __tablename__ = "llm_cache"

    key = Column(String, primary_key=True)
    model = Column(String)
    response_json = Column(JSON)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


Index("ix_rounds_run_round", Round.run_id, Round.idx)
Index("ix_predictions_run_round", Prediction.run_id, Prediction.round_idx)
Index("ix_task_runs_run_round", TaskRun.run_id, TaskRun.round_idx)
Index("ix_llm_calls_run_round", LlmCall.run_id, LlmCall.round_idx)
Index("ix_runs_created_at", Run.created_at)
Index("ix_harnesses_run_round", Harness.run_id, Harness.round_idx)


def init_db() -> None:
    Base.metadata.create_all(engine)
