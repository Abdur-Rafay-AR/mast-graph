# Live Runtime Guardrail Evaluation Logs (Supplementary Extension)

This directory stores the exact JSON summaries and JSONL turn-by-turn conversation traces produced by [`../scripts/run_live_guardrail_eval.py`](../scripts/run_live_guardrail_eval.py) as an optional supplementary runtime guardrail extension in the MAST-Graph repository.

## Committed Runs

| Directory | Evidence Scope | Configuration | Headline Outcome |
|---|---|---|---|
| `dormancy_30/` | `evidence_1_live_dormancy_audit` | `gemini-2.5-flash`, `temperature=0.0`, `max_turns=16`, `min_turn=4`, `R_dyad > 0.70`, `rho_adj < -0.25`, `V_sink_late < 0.15`, `cooldown=3`, 30 HumanEval tasks | Dormant on 29/30 runs (`96.6%` vs `93.1%` non-triggered sampling variance); triggered once (`HumanEval/132`, both conditions failed due to truncated code generation); mean check latency `1.239 ms`. |
| `stress_5_fresh/` | `evidence_2_live_stress_test` | Loosened thresholds (`min_turn=2`, `R_dyad > 0.30`) on 5 HumanEval tasks (`42, 61, 104, 105, 145`) | Triggered on 5/5 runs (`100%`) without runaway turn cascades (`3.20` mean turns in both conditions); pass rate unchanged (`5/5` vs `5/5`); mean check latency `1.563 ms`. |
| `stress_hard5/` | `evidence_2_live_stress_test` | Loosened thresholds (`min_turn=2`, `R_dyad > 0.30`) on 5 HumanEval tasks (`109, 123, 124, 130, 132`) | Triggered on 5/5 runs (`100%`) without runaway turn cascades (`3.20` vs `3.80` mean turns); pass rate unchanged (`4/5` vs `4/5`); mean check latency `2.061 ms`. |

> **Note:** Additional local runs written to `results/<other_dir>/` (including default `results/live_guardrail/`) are ignored by `.gitignore` so local experiments do not dirty the working tree.
