# Pancreas E4 boundary-weight sweep

This is a three-seed dose comparison against the existing C1 E4 λ=0.03 runs. Dice/JC are shown in percent; HD95/ASD are in voxels. The primary outcome is test-list nms0 Dice of each run's best-validation Student.

| λ | seeds | best test nms0 Dice, mean ± seed SD | Δ vs .03 (pp) | HD95 mean ± SD | ASD mean ± SD | last-5 validation Dice mean |
|---:|---|---:|---:|---:|---:|---:|
| 0.030 | 42 / 500 / 1337 | 80.47 ± 0.13 | +0.00 | 6.14 ± 0.13 | 1.73 ± 0.12 | 79.26 |
| 0.015 | 42 / 500 / 1337 | 80.88 ± 0.25 | +0.41 | 6.07 ± 0.32 | 1.70 ± 0.22 | 79.20 |
| 0.060 | 42 / 500 / 1337 | 80.89 ± 0.36 | +0.42 | 5.81 ± 0.42 | 1.49 ± 0.01 | 79.50 |

λ=0.015 vs λ=0.030: seed-matched, case-paired Dice difference averaged over the three seeds is +0.41 pp (95% t interval -0.36 to +1.18; 20 cases). Predeclared rule (>0.4 pp and interval excludes zero): **not passed**.

λ=0.060 vs λ=0.030: seed-matched, case-paired Dice difference averaged over the three seeds is +0.42 pp (95% t interval -0.04 to +0.88; 20 cases). Predeclared rule (>0.4 pp and interval excludes zero): **not passed**.

Last-five validation Dice is secondary and descriptive. It was measured at the five latest validation checkpoints, not used to redefine the primary result.

**Protocol limitation:** this C1 training protocol selects checkpoints on `test.list` and evaluates the selected best model on that same list. Therefore these comparisons inherit adaptive selection bias and are internal comparisons, not independent held-out test estimates. The 20 case-paired differences are descriptive case-level uncertainty; they are not 20 independent training replicates.

Run artifacts: `Results_weight_sweep/`; launch state: `queue_status.json`; source snapshot and per-run logs are under `launch_logs/`.
