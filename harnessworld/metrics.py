from harnessworld.db import LlmCall, Prediction, Run, TaskRun, Transition
from harnessworld.world_model import compute_bias


def should_accept(q_in_new: float, q_out_new: float, q_in_old: float, q_out_old: float) -> bool:
    return (
        q_in_new >= q_in_old
        and q_out_new >= q_out_old
        and (q_in_new > q_in_old or q_out_new > q_out_old)
    )


def execution_savings(
    real_executions: int, rounds: int, k: int, tasks_per_round: int = 100
) -> float:
    baseline = 100 + rounds * k * tasks_per_round
    return 1 - real_executions / baseline


def mae_bias(
    pairs: list[tuple[float | None, float | None]],
) -> tuple[float, float]:
    usable = [(p, a) for p, a in pairs if p is not None and a is not None]
    if not usable:
        return (0.0, 0.0)
    n = len(usable)
    mae = sum(abs(p - a) for p, a in usable) / n
    bias = sum(a - p for p, a in usable) / n
    return (mae, bias)


def compute_run_metrics(session, run_id: int) -> dict:
    run = session.get(Run, run_id)
    rounds = run.rounds if run and run.rounds is not None else 0
    k = int((run.config_json or {}).get("k", 4)) if run else 4
    real_executions = (
        session.query(TaskRun).filter(TaskRun.run_id == run_id, TaskRun.score.isnot(None)).count()
    )
    baseline_executions = 100 + rounds * k * 100
    spent_usd = (
        session.query(LlmCall).filter(LlmCall.run_id == run_id).with_entities(LlmCall.usd).all()
    )
    spent_usd = sum(row[0] or 0.0 for row in spent_usd)
    task_rows = (
        session.query(LlmCall.usd).filter(LlmCall.run_id == run_id, LlmCall.role == "task").all()
    )
    task_calls = len(task_rows)
    task_spent = sum(row[0] or 0.0 for row in task_rows)
    avg_task_cost = task_spent / task_calls if task_calls else 0.0
    baseline_usd = spent_usd + max(0, baseline_executions - real_executions) * avg_task_cost
    usd_savings = 1 - spent_usd / baseline_usd if baseline_usd > 0 else 0.0

    preds = (
        session.query(Prediction)
        .filter(
            Prediction.run_id == run_id,
            Prediction.depth == 1,
            Prediction.actual_in.isnot(None),
        )
        .order_by(Prediction.id)
        .all()
    )
    raw_mae, raw_bias = mae_bias([(p.predicted_in, p.actual_in) for p in preds])
    cal_pairs = []
    for p in preds:
        bias_before = compute_bias(session, run_id, before_round=p.round_idx)
        if p.predicted_in is None:
            cal_pairs.append((None, p.actual_in))
        else:
            cal = min(1.0, max(0.0, p.predicted_in + bias_before))
            cal_pairs.append((cal, p.actual_in))
    calibrated_mae, calibrated_bias = mae_bias(cal_pairs)

    transitions_count = session.query(Transition).filter(Transition.run_id == run_id).count()
    accepted_count = (
        session.query(Transition)
        .filter(Transition.run_id == run_id, Transition.accepted.is_(True))
        .count()
    )
    return {
        "q_in_start": run.q_in_start if run else None,
        "q_out_start": run.q_out_start if run else None,
        "q_in_final": run.q_in_final if run else None,
        "q_out_final": run.q_out_final if run else None,
        "rounds": rounds,
        "k": k,
        "real_executions": real_executions,
        "baseline_executions": baseline_executions,
        "exec_savings": execution_savings(real_executions, rounds, k),
        "spent_usd": spent_usd,
        "task_calls": task_calls,
        "avg_task_cost": avg_task_cost,
        "baseline_usd": baseline_usd,
        "usd_savings": usd_savings,
        "raw_mae": raw_mae,
        "raw_bias": raw_bias,
        "calibrated_mae": calibrated_mae,
        "calibrated_bias": calibrated_bias,
        "transitions_count": transitions_count,
        "accepted_count": accepted_count,
    }
