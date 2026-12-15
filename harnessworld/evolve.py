"""Evaluation and the self-evolution round loop."""

from __future__ import annotations

import time

from harnessworld import (
    behavior,
    benchmarks,
    llm,
    metrics,
    planner,
    proposer,
    task_agent,
    world_model,
)
from harnessworld import (
    harness as harness_mod,
)
from harnessworld.config import settings
from harnessworld.db import (
    Harness,
    LlmCall,
    Prediction,
    Round,
    Run,
    TaskRun,
    Transition,
)


def _total_usd(session, run_id: int) -> float:
    return sum(call.usd or 0.0 for call in session.query(LlmCall).filter(LlmCall.run_id == run_id))


def evaluate(
    session,
    *,
    run_id: int,
    harness: dict,
    benchmark: str,
    tasks: list[dict],
    split: str,
    round_idx: int,
) -> tuple[float, list[dict]]:
    total_score = 0.0
    results: list[dict] = []
    for idx, task in enumerate(tasks):
        t0 = time.perf_counter()
        error = None
        try:
            answer = task_agent.solve(
                session, run_id, task, benchmark, harness, round_idx=round_idx
            )
        except ValueError as exc:
            answer, error = None, str(exc)[:200]
        if answer is None:
            score = 0.0
        elif benchmark == "humaneval":
            score = benchmarks.grade_humaneval(task, answer)
        else:
            score = benchmarks.grade_spider(task, answer)
        passed = score == 1.0
        total_score += score
        session.add(
            TaskRun(
                run_id=run_id,
                round_idx=round_idx,
                benchmark=benchmark,
                task_id=task["task_id"],
                split=split,
                score=score,
                passed=passed,
                error=error,
                latency_ms=int((time.perf_counter() - t0) * 1000),
            )
        )
        run = session.get(Run, run_id)
        label = "in" if split == "held_in" else "out"
        run.stage = f"evaluating {label} {benchmark} {idx + 1}/{len(tasks)}"
        run.spent_usd = _total_usd(session, run_id)
        session.commit()
        results.append(
            {
                "benchmark": benchmark,
                "task_id": task["task_id"],
                "passed": passed,
                "error": error,
            }
        )
    return (total_score / len(tasks) if tasks else 0.0, results)


def _eval_split(session, run_id, splits, eval_harness, split_name, round_idx):
    total_score = 0.0
    total_tasks = 0
    results: list[dict] = []
    for benchmark in ("humaneval", "spider"):
        tasks = splits[split_name][benchmark]
        score, rows = evaluate(
            session,
            run_id=run_id,
            harness=eval_harness,
            benchmark=benchmark,
            tasks=tasks,
            split=split_name,
            round_idx=round_idx,
        )
        total_score += score * len(tasks)
        total_tasks += len(tasks)
        results.extend(rows)
    return (total_score / total_tasks if total_tasks else 0.0, results)


def run_evolution(session, run_id: int) -> None:
    run = session.get(Run, run_id)
    k = int((run.config_json or {}).get("k", 4))
    depth = int((run.config_json or {}).get("depth", 2))
    rounds = run.rounds or settings.rounds
    q_in = q_out = None
    try:
        splits = benchmarks.load_splits()
        full_hash = benchmarks.split_hash(splits)
        if settings.dry_run:
            splits = {
                "seed": splits.get("seed"),
                "held_in": {b: splits["held_in"][b][:1] for b in ("humaneval", "spider")},
                "held_out": {b: splits["held_out"][b][:1] for b in ("humaneval", "spider")},
            }
        run.split_hash = full_hash
        session.commit()

        H = harness_mod.load_base()
        initial = Harness(
            run_id=run_id,
            round_idx=0,
            parent_id=None,
            json=H,
            hash=harness_mod.harness_hash(H),
            diff_json=None,
            rationale="initial base harness",
        )
        session.add(initial)
        session.flush()
        cur_id = initial.id

        q_in, in_results = _eval_split(session, run_id, splits, H, "held_in", 0)
        q_out, _ = _eval_split(session, run_id, splits, H, "held_out", 0)
        run.q_in_start, run.q_out_start = q_in, q_out
        run.q_in_final, run.q_out_final = q_in, q_out
        run.spent_usd = _total_usd(session, run_id)
        session.commit()
        B = behavior.summarize(session, run_id=run_id, round_idx=0, results=in_results)

        # ponytail: sync per-task commits; a background worker would batch if write volume matters
        for t in range(rounds):
            transitions = world_model.recent_transitions(session, run_id)
            run.stage = "proposing"
            run.spent_usd = _total_usd(session, run_id)
            session.commit()
            edits = proposer.propose(
                session,
                run_id=run_id,
                round_idx=t,
                harness_state=H,
                behavior=B,
                q_in=q_in,
                q_out=q_out,
                k=k,
                transitions=transitions,
            )
            if not edits:
                session.add(
                    Round(
                        run_id=run_id,
                        idx=t,
                        parent_harness_id=cur_id,
                        selected_harness_id=cur_id,
                        accepted=False,
                        behavior=B,
                        actual_in=q_in,
                        actual_out=q_out,
                    )
                )
                run.q_in_final, run.q_out_final = q_in, q_out
                run.spent_usd = _total_usd(session, run_id)
                session.commit()
                continue

            run.stage = "predicting"
            run.spent_usd = _total_usd(session, run_id)
            session.commit()
            paths1 = [
                {
                    "harness": H,
                    "behavior": B,
                    "q_in": q_in,
                    "q_out": q_out,
                    "ops": e["ops"],
                    "rationale": e["rationale"],
                }
                for e in edits
            ]
            raw1 = world_model.predict_batch(
                session,
                run_id=run_id,
                round_idx=t,
                depth=1,
                paths=paths1,
                transitions=transitions,
            )
            bias = world_model.compute_bias(session, run_id, before_round=t)
            cal1 = [planner.calibrate(p, bias) for p in raw1]

            raw2: list[dict | None] = [None] * len(edits)
            followups: list[dict | None] = [None] * len(edits)
            if depth >= 2:
                followups = proposer.propose_followups(
                    session,
                    run_id=run_id,
                    round_idx=t,
                    candidates=edits,
                    predictions=cal1,
                    behavior=B,
                    q_in=q_in,
                    q_out=q_out,
                    transitions=transitions,
                )
                valid2 = [
                    i for i in range(len(edits)) if cal1[i] is not None and followups[i] is not None
                ]
                if valid2:
                    paths2 = [
                        {
                            "harness": edits[i]["harness"],
                            "behavior": cal1[i]["predicted_behavior"],
                            "q_in": cal1[i]["predicted_in"],
                            "q_out": cal1[i]["predicted_out"],
                            "ops": followups[i]["ops"],
                            "rationale": followups[i]["rationale"],
                        }
                        for i in valid2
                    ]
                    res2 = world_model.predict_batch(
                        session,
                        run_id=run_id,
                        round_idx=t,
                        depth=2,
                        paths=paths2,
                        transitions=transitions,
                    )
                    for pos, i in enumerate(valid2):
                        raw2[i] = res2[pos]

            cal2 = [planner.calibrate(p, bias) for p in raw2]
            k_star = planner.select(cal1, cal2)

            pred1_rows: list[Prediction] = []
            for i in range(len(edits)):
                for d, raw, edit in ((1, raw1[i], edits[i]), (2, raw2[i], followups[i])):
                    row = Prediction(
                        run_id=run_id,
                        round_idx=t,
                        candidate_idx=i,
                        depth=d,
                        edit_json=(
                            {"ops": edit["ops"], "rationale": edit["rationale"]}
                            if edit is not None
                            else None
                        ),
                        predicted_in=raw["predicted_in"] if raw else None,
                        predicted_out=raw["predicted_out"] if raw else None,
                        behavior=(raw["predicted_behavior"] or None) if raw else None,
                        confidence=(raw["confidence"] if raw else None),
                    )
                    session.add(row)
                    if d == 1:
                        pred1_rows.append(row)
            run.spent_usd = _total_usd(session, run_id)
            session.commit()

            if k_star is None:
                session.add(
                    Round(
                        run_id=run_id,
                        idx=t,
                        parent_harness_id=cur_id,
                        selected_harness_id=cur_id,
                        accepted=False,
                        behavior=B,
                        actual_in=q_in,
                        actual_out=q_out,
                    )
                )
                run.q_in_final, run.q_out_final = q_in, q_out
                run.spent_usd = _total_usd(session, run_id)
                session.commit()
                continue

            selected = edits[k_star]
            cur_before, prev_B = cur_id, B
            candidate_H = selected["harness"]
            diff = {"ops": selected["ops"], "rationale": selected["rationale"]}

            q_in_new, in_results_new = _eval_split(
                session, run_id, splits, candidate_H, "held_in", t + 1
            )
            q_out_new, _ = _eval_split(session, run_id, splits, candidate_H, "held_out", t + 1)
            run.stage = "accepting"
            run.spent_usd = _total_usd(session, run_id)
            session.commit()
            accepted = metrics.should_accept(q_in_new, q_out_new, q_in, q_out)
            B_new = behavior.summarize(
                session, run_id=run_id, round_idx=t + 1, results=in_results_new
            )

            if accepted:
                new_row = Harness(
                    run_id=run_id,
                    round_idx=t + 1,
                    parent_id=cur_id,
                    json=candidate_H,
                    hash=harness_mod.harness_hash(candidate_H),
                    diff_json=diff,
                    rationale=selected["rationale"],
                )
                session.add(new_row)
                session.flush()
                new_id = new_row.id
                cur_id, H = new_id, candidate_H
                q_in, q_out = q_in_new, q_out_new
                B = B_new
            else:
                new_id = None

            raw_selected = raw1[k_star]
            session.add(
                Transition(
                    run_id=run_id,
                    round_idx=t,
                    diff_json=diff,
                    pre_behavior=prev_B,
                    post_behavior=B_new,
                    predicted_in=raw_selected["predicted_in"] if raw_selected else None,
                    actual_in=q_in_new,
                    predicted_out=raw_selected["predicted_out"] if raw_selected else None,
                    actual_out=q_out_new,
                    accepted=accepted,
                )
            )
            pred1_rows[k_star].actual_in = q_in_new
            pred1_rows[k_star].actual_out = q_out_new
            session.add(
                Round(
                    run_id=run_id,
                    idx=t,
                    parent_harness_id=cur_before,
                    selected_harness_id=(new_id if accepted else cur_before),
                    predicted_in=cal1[k_star]["predicted_in"],
                    predicted_out=cal1[k_star]["predicted_out"],
                    actual_in=q_in_new,
                    actual_out=q_out_new,
                    accepted=accepted,
                    behavior=B_new,
                )
            )
            run.q_in_final, run.q_out_final = q_in, q_out
            run.spent_usd = _total_usd(session, run_id)
            session.commit()

        run.status, run.stage = "done", "done"
        run.q_in_final, run.q_out_final = q_in, q_out
        run.spent_usd = _total_usd(session, run_id)
        session.commit()
    except llm.BudgetExceeded as exc:
        session.rollback()
        run = session.get(Run, run_id)
        run.status, run.error = "aborted", str(exc)[:500]
        run.spent_usd = _total_usd(session, run_id)
        if q_in is not None:
            run.q_in_final = q_in
        if q_out is not None:
            run.q_out_final = q_out
        session.commit()
        return
    except BaseException as exc:
        session.rollback()
        run = session.get(Run, run_id)
        run.status = "failed"
        run.error = f"{type(exc).__name__}: {exc}"[:500]
        run.spent_usd = _total_usd(session, run_id)
        if q_in is not None:
            run.q_in_final = q_in
        if q_out is not None:
            run.q_out_final = q_out
        session.commit()
        raise
