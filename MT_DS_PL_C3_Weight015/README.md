# C3 follow-up: Pancreas E4 transfer at boundary weight 0.015

This is a separate, single-seed follow-up to the completed C3 matrix.  It fixes the
Pancreas E4 boundary-probe coefficient at `lambda=0.015` and seed `42`, then runs
the same four C3 routing conditions: `sham`, `cbcd`, `random`, and `bottom`.

The C3 code is not modified.  The scheduler calls the frozen
`../MT_DS_PL_C3/code/train.py` with `--boundary_weight 0.015`, writes results below
`Results_transfer_weight_0p015/`, and records the C3 source SHA256 manifest before
launching.  Outputs from the original C3 24-run matrix are never reused or
overwritten.

This four-run, one-seed matrix is an exploratory follow-up.  It can test whether the
Pancreas ranking changes at the lower weight, but it cannot replace C3's predeclared
three-seed, two-dataset inference.  Its results will be kept separate until a
three-seed follow-up is explicitly requested.

On 2026-11-23 the user requested restoring and starting every registered experiment.
The scheduler now launches immediately, without waiting for the weight sweep, on
GPUs with any positive free memory. It polls every 15 seconds and permits four
concurrent runs on distinct GPUs, excluding GPUs occupied by other E4Probe
trainings. The original scheduling policy is preserved in the manifest history.

The user service `c3-weight015-pancreas-transfer.service` monitors the queue and can
adopt existing workers after a supervisor restart. Failed attempts retain their
logs and archived partial outputs before a fresh attempt, up to five attempts per
route. After a GPU OOM, that GPU is retried only when its free memory increases by
at least 256 MiB relative to the failed launch, preventing repeated launches under
the same resource conditions. An individual failure does not stop other jobs.

Live state is in `queue_status.json`; commands, logs, source hashes, scheduling
history, and attempt outcomes are recorded in `launch_logs/20261123_163604_684323.json`
and adjacent per-attempt log files. The round remains in progress until every
formal run finishes and its artifacts are checked.


## Completed and verified (2026-11-25)

All four routes finished 15,000 iterations and 72 validations, with the final run ending at 2026-11-24 07:10 Asia/Shanghai. Configurations, test outputs, model files, and the 17 source snapshot hashes per run have been verified. There are no pending, running, or terminally failed jobs. Earlier OOM attempts remain archived.

The single-seed test nms0 Dice values are sham 80.818%, CBCD 80.514%, Random 80.893%, and Bottom 80.764%. This exploratory round does not establish a CBCD advantage. See the [completed report](summary/transfer_weight015_report.md) and [artifact verification data](summary/transfer_weight015_report.json).
