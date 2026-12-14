"""Dataset fetching, frozen splits, and answer grading for HumanEval and Spider."""

from __future__ import annotations

import collections
import gzip
import hashlib
import json
import random
import shutil
import sqlite3
import subprocess
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SPLITS_PATH = DATA / "splits.json"
HUMANEVAL_PATH = DATA / "human_eval" / "HumanEval.jsonl.gz"
SPIDER_ZIP = DATA / "spider" / "spider_data.zip"
SPIDER_DIR = DATA / "spider" / "spider_data"

SPLIT_SEED = 20261214
HELD_IN = 30
HELD_OUT = 20
WANTED = HELD_IN + HELD_OUT

HUMANEVAL_URL = "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz"
SPIDER_URL = (
    "https://huggingface.co/datasets/HAL-9001/spider-databases/resolve/main/spider_data.zip"
)
SPIDER_SHA = "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"
TMP_DIR = DATA / "tmp"
DOCKER_IMAGE = "python:3.12-slim"
TIMEOUT_S = 10
SPIDER_TIMEOUT_S = 5


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _humaneval_tasks() -> list[dict]:
    with gzip.open(HUMANEVAL_PATH, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _spider_rows() -> list[dict]:
    return json.loads((SPIDER_DIR / "train_spider.json").read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _ensure_image() -> None:
    try:
        probe = subprocess.run(
            ["docker", "image", "inspect", DOCKER_IMAGE], check=False, capture_output=True
        )
        if probe.returncode != 0:
            subprocess.run(["docker", "pull", DOCKER_IMAGE], check=True, capture_output=True)
    except FileNotFoundError as exc:
        msg = "docker is not installed or on PATH; it is required to grade HumanEval"
        raise RuntimeError(msg) from exc


def fetch_data() -> dict:
    """Download/extract datasets and build splits if absent; return example counts."""
    if not HUMANEVAL_PATH.exists():
        HUMANEVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HUMANEVAL_URL, HUMANEVAL_PATH)
    if not SPIDER_ZIP.exists():
        SPIDER_ZIP.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SPIDER_URL, SPIDER_ZIP)
        digest = _sha256(SPIDER_ZIP)
        if digest != SPIDER_SHA:
            raise RuntimeError(f"spider_data.zip sha256 mismatch: {digest}")
    if not (SPIDER_DIR / "train_spider.json").exists():
        SPIDER_ZIP.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(SPIDER_ZIP) as zf:
            for info in zf.infolist():
                if "__MACOSX" not in info.filename:
                    zf.extract(info, SPIDER_ZIP.parent)
    _ensure_image()
    if not SPLITS_PATH.exists():
        build_splits()
    return {"humaneval": len(_humaneval_tasks()), "spider": len(_spider_rows())}


def _spider_task(index: int, row: dict) -> dict:
    db = SPIDER_DIR / "database" / row["db_id"] / f"{row['db_id']}.sqlite"
    return {
        "task_id": f"spider_{index}",
        "question": row["question"],
        "query": row["query"],
        "db_id": row["db_id"],
        "db_path": db.relative_to(ROOT).as_posix(),
    }


def build_splits() -> dict:
    """Write and return the frozen 30/20 held-in/held-out splits."""
    rng = random.Random(SPLIT_SEED)
    humaneval = _humaneval_tasks()
    rng.shuffle(humaneval)

    rows = _spider_rows()
    by_db: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        by_db.setdefault(row["db_id"], []).append(index)
    db_ids = sorted(by_db)
    for db_id in db_ids:
        rng.shuffle(by_db[db_id])
    rng.shuffle(db_ids)
    picked: list[int] = []
    while len(picked) < WANTED:
        for db_id in db_ids:
            if len(picked) < WANTED and by_db[db_id]:
                picked.append(by_db[db_id].pop())
    rng.shuffle(picked)
    spider = [_spider_task(i, rows[i]) for i in picked]

    splits = {
        "seed": SPLIT_SEED,
        "held_in": {"humaneval": humaneval[:HELD_IN], "spider": spider[:HELD_IN]},
        "held_out": {"humaneval": humaneval[HELD_IN:WANTED], "spider": spider[HELD_IN:WANTED]},
    }
    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLITS_PATH.write_text(_canonical(splits), encoding="utf-8")
    return splits


def load_splits() -> dict:
    if not SPLITS_PATH.exists():
        return build_splits()
    return json.loads(SPLITS_PATH.read_text(encoding="utf-8"))


def split_hash(splits: dict | None = None) -> str:
    blob = _canonical(splits if splits is not None else load_splits())
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def grade_humaneval(task: dict, code: str) -> float:
    """Run the HumanEval check inside a sandboxed container; 1.0 iff it exits 0."""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    host_dir = Path(tempfile.mkdtemp(dir=TMP_DIR))
    name = f"he_{host_dir.name}"
    try:
        check = "\ncheck(" + task["entry_point"] + ")\n"
        program = task["prompt"] + code + "\n" + task["test"] + check
        (host_dir / "main.py").write_text(program, encoding="utf-8")
        args = [
            "docker",
            "run",
            "--rm",
            "--name",
            name,
            "--network",
            "none",
            "--memory",
            "512m",
            "--cpus",
            "1",
            "--pids-limit",
            "64",
            "-v",
            f"{host_dir.resolve().as_posix()}:/work:ro",
            DOCKER_IMAGE,
            "python",
            "/work/main.py",
        ]
        try:
            result = subprocess.run(args, check=False, capture_output=True, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            _remove_container(name)
            return 0.0
        except FileNotFoundError as exc:
            msg = "docker is not installed or on PATH; it is required to grade HumanEval"
            raise RuntimeError(msg) from exc
        if result.returncode in (125, 126, 127):
            msg = f"docker could not run the grader container (rc={result.returncode}): "
            raise RuntimeError(msg + result.stderr.decode(errors="replace").strip())
        return 1.0 if result.returncode == 0 else 0.0
    finally:
        shutil.rmtree(host_dir, ignore_errors=True)


def _remove_container(name: str) -> None:
    subprocess.run(["docker", "rm", "-f", name], check=False, capture_output=True)


def _norm_cell(value: object) -> object:
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value


def _run_query(db_path: str, sql: str) -> list[tuple]:
    path = Path(db_path)
    if not path.is_absolute():
        path = ROOT / path
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        conn.execute("PRAGMA query_only=ON")
        deadline = time.monotonic() + SPIDER_TIMEOUT_S
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 1000)
        return [tuple(_norm_cell(cell) for cell in row) for row in conn.execute(sql).fetchall()]
    finally:
        conn.close()


def _strip_leading_comments(text: str) -> str:
    while True:
        text = text.lstrip()
        if text.startswith("--"):
            end = text.find("\n")
            text = "" if end < 0 else text[end + 1 :]
        elif text.startswith("/*"):
            end = text.find("*/", 2)
            if end < 0:
                return ""
            text = text[end + 2 :]
        else:
            return text


def grade_spider(task: dict, sql: str) -> float:
    """Compare a read-only SELECT result multiset to the gold query's; 1.0 iff equal."""
    try:
        text = sql.strip()
        if text.endswith(";"):
            text = text[:-1].rstrip()
        text = _strip_leading_comments(text)
        if not (text.lower().startswith("select") or text.lower().startswith("with")):
            return 0.0
        predicted = _run_query(task["db_path"], text)
        gold = _run_query(task["db_path"], task["query"])
        return 1.0 if collections.Counter(predicted) == collections.Counter(gold) else 0.0
    except Exception:  # noqa: BLE001 - a grader maps any failure to 0
        return 0.0
