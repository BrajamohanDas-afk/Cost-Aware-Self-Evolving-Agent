# HarnessWorld Run Report — Run 5

- Status: done
- Split hash: 2a3875128048c6029a7655a7c88ffd9282ebe68491e747205c08e44afd937b6a
- Models: proposer=z-ai/glm-5.3-flash; task=deepseek/deepseek-v4-flash; world_model=z-ai/glm-5.3-flash
- Created: 2026-12-15 12:31:30.626503+00:00

## Scores

| metric | Start | Final | Delta |
| --- | --- | --- | --- |
| q_in | 0.8000 | 0.8667 | +0.0667 |
| q_out | 0.8000 | 0.9000 | +0.1000 |
| q_all | 0.8000 | 0.8800 | +0.0800 |

## Cost and executions

- real_executions: 1100
- baseline_executions: 4100
- exec_savings: 73.2%
- spent_usd: $0.090950
- baseline_usd: $0.300101
- usd_savings: 69.7%
- task_calls: 1250
- avg_task_cost: $0.000070

## Prediction quality

- raw_mae: 0.0640
- raw_bias: -0.0100
- calibrated_mae: 0.0771
- calibrated_bias: -0.0079
- transitions_count: 10
- accepted_count: 1

## Rounds

| idx | key_ops | rationale | predicted_in | predicted_out | actual_in | actual_out | accepted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | +hint; +hint | 5 parse/format errors and HumanEval edge-case failures (147, 106, 124) suggest the model needs explicit guidance on completing full bodies with edge-case handling and emitting SQLite-valid SQL for spider_45/6645. | 0.750 | 0.850 | 0.733 | 0.825 | no |
| 1 | +hint; +hint; self_check=True; few_shot=one | 5 parse/format errors plus HumanEval edge-case failures (147, 106, 124) and Spider errors (45, 6645) suggest adding explicit format and edge-case guidance; enabling self_check and one-shot examples should reduce format errors and improve correctness. | 0.803 | 0.820 | 0.767 | 0.850 | no |
| 2 | +hint; +hint; self_check=True | Prior hint additions were rejected; failures span HumanEval edge cases (147/106/124) and Spider SQL errors (45/6645). Add concise domain hints plus self_check to catch format/edge-case slips before finalizing. | 0.745 | 0.820 | 0.783 | 0.775 | no |
| 3 | few_shot=one | Prior multi-op hint edits were rejected three times; try a single structural change instead. One-shot examples anchor both the fenced-block format (fixing parse errors) and edge-case handling patterns in HumanEval, without relying on hints that keep getting rejected. | 0.828 | 0.830 | 0.850 | 0.750 | no |
| 4 | self_check=True; +hint; +hint | few_shot=one was accepted and improved to 0.85; build on it with self_check to catch remaining edge-case/format failures (HumanEval 147/106/124, spider_45/6645) without risky multi-op changes. | 0.583 | 0.860 | 0.867 | 0.900 | yes |
| 5 | few_shot=compact | few_shot=one was accepted and improved accuracy; escalating to compact examples may better anchor edge-case handling for HumanEval/110 and 124 and SQLite syntax for spider_45/6645/711, a low-risk single structural change. | 0.890 | 0.870 | 0.817 | 0.850 | no |
| 6 | +hint; +hint; max_tokens=900 | few_shot=one is accepted and stable; remaining failures are specific (HumanEval 110/124, spider 45/6645/711). Add targeted hints for those patterns and raise max_tokens to avoid truncation on longer SQL. | 0.908 | 0.900 | 0.800 | 0.825 | no |
| 7 | temperature=0.0 | few_shot=one is stable; remaining failures (HumanEval 110/124, spider 45/6645/711) look like subtle logic slips, not format errors. Lowering temperature to 0 removes sampling noise on near-correct solutions, a single low-risk change unlike the rejected multi-hint edits. | 0.892 | 0.900 | 0.750 | 0.825 | no |
| 8 | max_tokens=1000 | few_shot=one and self_check are accepted and stable; remaining failures (spider_45/6645/711, HumanEval/110) may involve longer SQL or bodies getting truncated. A single low-risk change raising max_tokens mirrors the pattern of accepted single-op edits, unlike rejected multi-hint or few_shot changes. | 0.865 | 0.900 | 0.867 | 0.900 | no |
| 9 | +hint; +hint | The accepted edit (round 4) combined self_check with two concise hints; single-op and small-hint changes are accepted while few_shot/temperature/max_tokens changes were rejected. Add two targeted hints addressing the remaining failure patterns (HumanEval 110/124 logic slips, spider 45/6645/711 SQL issues) without touching accepted structural settings. | 0.865 | 0.880 | 0.817 | 0.875 | no |

## Harness timeline

- #5 round 0 `c94028e6` initial base harness
- #6 round 5 `57bf184b` few_shot=one was accepted and improved to 0.85; build on it with self_check to catch remaining edge-case/format failures (HumanEval 147/106/124, spider_45/6645) without risky multi-op changes.

## Deviations from the paper

| Paper | This implementation | Reason |
| --- | --- | --- |
| World Model updated with LoRA gradients | In-context recent transitions + residual bias calibration | no fine-tuning endpoint |
| K=4, D=3-4, T=10 | K=4, D=2, T=10 | blueprint 2-step tree; keeps cost and latency low |
| 2 rollouts per task | 1 rollout | cost / single-attempt pass rate |
| AppWorld/ScienceWorld interactive | HumanEval + Spider single-shot | deterministic professional benchmarks |
| Primary metric TGC / Mean Final Score | pass rate (execution accuracy) | single-shot tasks |
| Held-in 90 / held-out 57 etc | 30 held-in + 20 held-out per benchmark | scaled reproduction |
| Regret & Hit@1 on shared candidate pools | optional `--audit` mode not implemented; MAE/bias reported live | avoidance of exhaustive audit cost |

Implementation caps: batched proposer/world-model token caps raised beyond PROJECT.md §10.4 (1500 / 1200), plus a 300-token reasoning cap for `z-ai/glm-5.3-flash` (reasoning model); dry-run uses a 4-task slice of the frozen splits.
