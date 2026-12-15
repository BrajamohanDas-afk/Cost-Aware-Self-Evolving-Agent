"""Markdown run report (PROJECT.md §20.4)."""

from __future__ import annotations

from pathlib import Path

from harnessworld.db import Harness, LlmCall, Round, Run, Transition
from harnessworld.metrics import compute_run_metrics

DEVIATIONS = [
    (
        "World Model updated with LoRA gradients",
        "In-context recent transitions + residual bias calibration",
        "no fine-tuning endpoint",
    ),
    ("K=4, D=3-4, T=10", "K=4, D=2, T=10", "blueprint 2-step tree; keeps cost and latency low"),
    ("2 rollouts per task", "1 rollout", "cost / single-attempt pass rate"),
    (
        "AppWorld/ScienceWorld interactive",
        "HumanEval + Spider single-shot",
        "deterministic professional benchmarks",
    ),
    (
        "Primary metric TGC / Mean Final Score",
        "pass rate (execution accuracy)",
        "single-shot tasks",
    ),
    (
        "Held-in 90 / held-out 57 etc",
        "30 held-in + 20 held-out per benchmark",
        "scaled reproduction",
    ),
    (
        "Regret & Hit@1 on shared candidate pools",
        "optional `--audit` mode not implemented; MAE/bias reported live",
        "avoidance of exhaustive audit cost",
    ),
]


def _f(value: float | None, fmt: str = "%.4f") -> str:
    return "n/a" if value is None else fmt % value


def _q_all(q_in: float | None, q_out: float | None) -> float | None:
    if q_in is None or q_out is None:
        return None
    return (60 * q_in + 40 * q_out) / 100


def _delta(final: float | None, start: float | None) -> str:
    if final is None or start is None:
        return "n/a"
    return "%+.4f" % (final - start)


def _ops_summary(ops) -> str:
    if not isinstance(ops, list):
        return ""
    parts = []
    for op in ops:
        if not isinstance(op, dict):
            continue
        kind = op.get("op")
        path = str(op.get("path", ""))
        if path == "/hints/-" and kind == "add":
            parts.append("+hint")
        elif kind == "remove":
            parts.append("-" + path.lstrip("/"))
        elif kind in ("replace", "add"):
            parts.append(f"{path.lstrip('/')}={op.get('value')}")
        else:
            parts.append(str(op))
    text = "; ".join(parts)
    return text[:79] + "…" if len(text) > 80 else text


def _cell(value) -> str:
    text = str(value or "")
    return text.replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").replace("\r", " ")


def render(session, run_id: int) -> str:
    run = session.get(Run, run_id)
    if run is None:
        raise ValueError("run not found")
    m = compute_run_metrics(session, run_id)
    pairs = (
        session.query(LlmCall.role, LlmCall.model)
        .filter(
            LlmCall.run_id == run_id,
            LlmCall.role.isnot(None),
            LlmCall.model.isnot(None),
        )
        .distinct()
        .all()
    )
    models = "; ".join(f"{role}={model}" for role, model in sorted(pairs)) or "n/a"
    lines = [
        f"# HarnessWorld Run Report — Run {run_id}",
        "",
        f"- Status: {run.status}",
        f"- Split hash: {run.split_hash or 'n/a'}",
        f"- Models: {models}",
        f"- Created: {run.created_at}",
        "",
        "## Scores",
        "",
        "| metric | Start | Final | Delta |",
        "| --- | --- | --- | --- |",
    ]
    for name, start, final in (
        ("q_in", run.q_in_start, run.q_in_final),
        ("q_out", run.q_out_start, run.q_out_final),
        ("q_all", _q_all(run.q_in_start, run.q_out_start), _q_all(run.q_in_final, run.q_out_final)),
    ):
        lines.append(f"| {name} | {_f(start)} | {_f(final)} | {_delta(final, start)} |")
    lines += [
        "",
        "## Cost and executions",
        "",
        f"- real_executions: {m['real_executions']}",
        f"- baseline_executions: {m['baseline_executions']}",
        f"- exec_savings: {100 * m['exec_savings']:.1f}%",
        f"- spent_usd: ${m['spent_usd']:.6f}",
        f"- baseline_usd: ${m['baseline_usd']:.6f}",
        f"- usd_savings: {100 * m['usd_savings']:.1f}%",
        f"- task_calls: {m['task_calls']}",
        f"- avg_task_cost: ${m['avg_task_cost']:.6f}",
        "",
        "## Prediction quality",
        "",
        f"- raw_mae: {m['raw_mae']:.4f}",
        f"- raw_bias: {m['raw_bias']:.4f}",
        f"- calibrated_mae: {m['calibrated_mae']:.4f}",
        f"- calibrated_bias: {m['calibrated_bias']:.4f}",
        f"- transitions_count: {m['transitions_count']}",
        f"- accepted_count: {m['accepted_count']}",
        "",
        "## Rounds",
        "",
    ]
    transitions = (
        session.query(Transition).filter(Transition.run_id == run_id).order_by(Transition.id).all()
    )
    diff_by_round: dict[int, dict] = {}
    for t in transitions:
        if t.round_idx not in diff_by_round and isinstance(t.diff_json, dict):
            diff_by_round[t.round_idx] = t.diff_json
    rounds = session.query(Round).filter(Round.run_id == run_id).order_by(Round.idx).all()
    if not rounds:
        lines.append("No rounds.")
    else:
        lines.append(
            "| idx | key_ops | rationale | predicted_in | predicted_out | actual_in | actual_out | accepted |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in rounds:
            accepted = "—" if r.accepted is None else ("yes" if r.accepted else "no")
            diff = diff_by_round.get(r.idx, {})
            key_ops = _cell(_ops_summary(diff.get("ops")))
            rationale = _cell(diff.get("rationale") or "")
            lines.append(
                f"| {r.idx} | {key_ops} | {rationale} | "
                f"{_f(r.predicted_in, '%.3f') if r.predicted_in is not None else '—'} | "
                f"{_f(r.predicted_out, '%.3f') if r.predicted_out is not None else '—'} | "
                f"{_f(r.actual_in, '%.3f') if r.actual_in is not None else '—'} | "
                f"{_f(r.actual_out, '%.3f') if r.actual_out is not None else '—'} | {accepted} |"
            )
    lines += ["", "## Harness timeline", ""]
    harnesses = session.query(Harness).filter(Harness.run_id == run_id).order_by(Harness.id).all()
    if not harnesses:
        lines.append("No harnesses.")
    else:
        for h in harnesses:
            lines.append(
                f"- #{h.id} round {h.round_idx} `{(h.hash or '')[:8]}` {h.rationale or ''}".rstrip()
            )
    lines += [
        "",
        "## Deviations from the paper",
        "",
        "| Paper | This implementation | Reason |",
        "| --- | --- | --- |",
    ]
    lines += [f"| {a} | {b} | {c} |" for a, b, c in DEVIATIONS]
    lines += [
        "",
        (
            "Implementation caps: batched proposer/world-model token caps raised beyond PROJECT.md §10.4 "
            "(1500 / 1200), plus a 300-token reasoning cap for `z-ai/glm-5.3-flash` (reasoning model); "
            "dry-run uses a 4-task slice of the frozen splits."
        ),
    ]
    return "\n".join(lines) + "\n"


def write(session, run_id: int, out_path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(session, run_id), encoding="utf-8")
    return path
