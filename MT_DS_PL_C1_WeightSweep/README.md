# Pancreas E4 boundary-loss weight comparison

## Question and predeclared matrix

This round checks whether the C1 E4 boundary probe's effect on Pancreas changes when only its loss weight changes. It adds six formal 15,000-iteration trainings:

| Dataset | Probe | Boundary weight | Seeds | Count |
|---|---|---:|---|---:|
| Pancreas, 6 labels | E4 | 0.015 | 42, 500, 1337 | 3 |
| Pancreas, 6 labels | E4 | 0.060 | 42, 500, 1337 | 3 |

The existing C1 E4 runs at λ=0.030 for the same three seeds are the matched reference. The data split, labeled cases, initialization seed, batch composition, optimizer, boundary target/loss, and all other C1 settings stay fixed. No C1 training source is edited; its Python files are hashed into the launch manifest and rechecked while queued.

The primary outcome is best-validation Student test nms0 Dice, using the already established C1 protocol. An alternate weight passes the predeclared improvement rule only when its mean over the three seeds exceeds λ=0.030 by more than 0.4 percentage points and the paired per-case 95% t interval excludes zero. The per-case comparison first averages each case's seed-matched differences over the three seeds; it does not treat 60 seed-case observations as independent. Last-five validation Dice, HD95, ASD, and boundary/gradient diagnostics are secondary and will be reported without replacing the primary rule.

As in the earlier C1 runs, `test.list` is used both for checkpoint selection and the reported test metrics. This comparison is therefore internal and inherits adaptive selection bias; it is not an independent held-out test estimate.

## Queue and outputs

- Environment: SSL29; Python: `/aita_data/home/aita_duanxuelong/.conda/envs/SSL29/bin/python`.
- Outputs: `Results_weight_sweep/weight_0p015/seed_<seed>/Pancreas_6l/` and `weight_0p060/...`.
- Scheduler waits for all C3 launcher/training processes to exit, then requires at least 9,000 MiB free before starting a run. At most two runs can be active, on separate GPUs.
- Live status: `queue_status.json`; per-run commands, source hashes, GPU/PID, exit state, and logs: `launch_logs/<timestamp>/manifest.json`.
- The scheduler validates each run's config, seed, weight, 15,000-step training log, best metrics, and test metrics. Only after all six validate will it write `summary/weight_sweep_report.md` / `.json` and update the canonical whole-project README plus `Exp_E4Probe/TASK_STATE.md`.

Historical launch snapshot (2026-11-23 Asia/Shanghai): C3 has completed. λ=0.015 / seed 42, 500, and 1337 plus λ=0.060 / seed 42 have completed 15,000 iterations and passed artifact validation. The remaining λ=0.060 / seeds 500 and 1337 have started attempt 4 on GPUs 4 and 3 after attempts 1–3 hit shared-GPU CUDA OOM; prior logs and partial outputs remain preserved. By user request, the scheduler launches on any GPU with at least 1 MiB free, up to five runs at once on separate GPUs. The current queue has 4 finished, 2 running, 0 pending, and 0 terminal failures. These counts are progress only; no full-round conclusion is available until all six jobs validate. The live queue and supervisor PID are in `queue_status.json` and `schedule.pid`; the manifest and attempt logs are under `launch_logs/20261118_161110_681487/`.


Completed state (verified 2026-11-25): all six formal runs finished 15,000 iterations and 72 validations. The final run ended on 2026-11-23 at 23:12 Asia/Shanghai. No jobs remain pending or running. Both alternate weights failed the predeclared paired-case improvement rule. See [the final report](summary/weight_sweep_report.md).
