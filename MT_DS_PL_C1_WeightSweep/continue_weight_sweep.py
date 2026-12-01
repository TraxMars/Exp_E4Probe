#!/usr/bin/env python3
"""Resume the authorized weight sweep after its first OOM, preserving the failed attempt."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import schedule_weight_sweep as sweep  # noqa: E402

POLL_SECONDS = 15
MIN_FREE_MIB = 1
STABLE_POLLS = 1
MAX_ACTIVE = 5
MAX_ATTEMPTS = 5


def now() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def save(path: Path, value: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def counts(jobs: list[dict[str, object]]) -> dict[str, int]:
    return {key: sum(job["status"] == key for job in jobs)
            for key in ("pending", "running", "finished", "failed")}


def training_process_alive(job: dict[str, object]) -> bool:
    """Confirm a persisted worker PID still belongs to this exact training run."""
    try:
        pid = int(job["pid"])
        command = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace")
    except (KeyError, TypeError, ValueError, OSError):
        return False
    return "code/train.py" in command and str(job["output_dir"]) in command


def retry_or_fail(job: dict[str, object], reason: str) -> None:
    attempt = int(job.get("attempt", 1))
    archive = None
    output = Path(job["output_dir"])
    if attempt < MAX_ATTEMPTS:
        if output.exists():
            stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
            archive = output.with_name(f"{output.name}_attempt{attempt}_{stamp}")
            output.rename(archive)
        job.setdefault("attempt_history", []).append({
            "attempt": attempt, "status": "failed", "reason": reason,
            "exit_code": job.get("exit_code"), "log": job.get("log"),
            "archived_partial_output": str(archive) if archive is not None else None,
            "recorded_at": now(),
        })
        job.update(status="pending", attempt=attempt + 1)
        for key in ("exit_code", "finished_at", "error", "gpu", "pid", "log", "started_at"):
            job.pop(key, None)
        job.pop("deferred_until_active_drained", None)
    else:
        job.update(status="failed", error=reason, finished_at=now())


def main() -> int:
    state = json.loads(sweep.STATE.read_text())
    manifest_path = Path(state["manifest"])
    manifest = json.loads(manifest_path.read_text())
    c3 = json.loads(sweep.C3_STATUS.read_text())
    c3_manifest = json.loads(Path(c3["manifest"]).read_text())
    if c3.get("phase") != "reported" or c3.get("counts", {}).get("finished") != 24:
        raise SystemExit("C3 has not reached its reported 24/24 terminal state")
    if sweep.code_hashes() != manifest["source_sha256"]:
        raise SystemExit("C1 training source changed since the original weight-sweep launch")
    running_workers = sum(job.get("status") == "running" and training_process_alive(job)
                          for job in manifest["jobs"])
    # Preserve failed attempts and requeue without disrupting workers already making progress.
    for job in manifest["jobs"]:
        if job.get("status") == "running" and not training_process_alive(job):
            if sweep.completed(job):
                job.update(status="finished", finished_at=now())
            else:
                job.update(status="failed", error="worker exited before supervisor recovery")
        if job.get("status") == "finished" and sweep.completed(job):
            continue
        if job.get("status") == "failed":
            if int(job.get("attempt", 1)) >= MAX_ATTEMPTS:
                continue
            retry_or_fail(job, str(job.get("error", "previous worker failed")))
            if running_workers:
                job["deferred_until_active_drained"] = True
        elif job.get("status") == "pending":
            output = Path(job["output_dir"])
            if output.exists():
                raise SystemExit(f"Unexpected pending output exists; inspect before resuming: {output}")
            job.setdefault("attempt", 1)

    protocol = manifest.setdefault("protocol", {})
    protocol.update({"min_free_mib": MIN_FREE_MIB, "max_active": MAX_ACTIVE,
                     "max_per_gpu": 1, "stable_gpu_polls": STABLE_POLLS,
                     "poll_seconds": POLL_SECONDS, "retry_after_oom": "restart from scratch; preserve prior output",
                     "continue_after_failed_job": True, "max_attempts_per_job": MAX_ATTEMPTS})
    manifest["continued_at"] = now()
    manifest["continuation_reason"] = (
        "user requested launching whenever any GPU has free memory; the first λ=.015 seed 500 attempt "
        "hit CUDA OOM on shared GPU3 before a checkpoint, so its partial output is archived and retried; "
        "continue dispatching after individual failures, retry deferred cells after active workers finish, "
        "with up to five attempts per cell"
    )
    manifest["c3_terminal_manifest"] = str(c3["manifest"])
    save(manifest_path, manifest)
    status = {"manifest": str(manifest_path), "phase": "waiting_for_gpu", "counts": counts(manifest["jobs"]),
              "updated_at": now(), "min_free_mib": MIN_FREE_MIB, "max_active": MAX_ACTIVE,
              "stable_gpu_polls": STABLE_POLLS, "poll_seconds": POLL_SECONDS}
    save(sweep.STATE, status)
    (HERE / "schedule.pid").write_text(f"{os.getpid()}\n")
    print(f"Resuming {status['counts']}; require {STABLE_POLLS} stable polls at {MIN_FREE_MIB} MiB.", flush=True)

    active: dict[int, tuple[subprocess.Popen | None, dict[str, object], object | None]] = {}
    stable: dict[int, int] = {}
    log_dir = manifest_path.parent
    for job in manifest["jobs"]:
        if job.get("status") == "running":
            gpu = int(job["gpu"])
            active[gpu] = (None, job, None)
            print(f"{now()} adopted λ={job['weight']} seed={job['seed']} GPU{gpu} pid={job['pid']}",
                  flush=True)
    while any(job["status"] == "pending" for job in manifest["jobs"]) or active:
        for gpu, (process, job, handle) in list(active.items()):
            if process is None:
                if training_process_alive(job):
                    continue
                code = None  # The prior supervisor exited; validate artifacts after the worker exits.
            else:
                code = process.poll()
                if code is None:
                    continue
            if handle is not None:
                handle.close()
            active.pop(gpu)
            job["exit_code"] = code
            job["finished_at"] = now()
            if (code == 0 or process is None) and sweep.completed(job):
                job["status"] = "finished"
                print(f"{now()} finished λ={job['weight']} seed={job['seed']} GPU{gpu}", flush=True)
            else:
                reason = "worker exited or final artifact/config validation failed"
                retry_or_fail(job, reason)
                if job["status"] == "pending":
                    if active:
                        job["deferred_until_active_drained"] = True
                    print(f"{now()} retry queued λ={job['weight']} seed={job['seed']} "
                          f"after attempt={int(job['attempt']) - 1} failed on GPU{gpu}; "
                          f"deferred={bool(job.get('deferred_until_active_drained'))}", flush=True)
                else:
                    print(f"{now()} failed λ={job['weight']} seed={job['seed']} GPU{gpu} exit={code}", flush=True)
            save(manifest_path, manifest)

        c3_now = sweep.active_c3_processes()
        if c3_now:
            status.update(phase="waiting_for_c3", c3_processes=c3_now)
        else:
            if not active:
                for job in manifest["jobs"]:
                    if job.get("status") == "pending":
                        job.pop("deferred_until_active_drained", None)
            try:
                free = sweep.gpu_memory()
            except (subprocess.CalledProcessError, FileNotFoundError) as error:
                print(f"{now()} GPU query unavailable: {error}", flush=True)
                free = {}
            for gpu in list(stable):
                if free.get(gpu, -1) < MIN_FREE_MIB:
                    stable.pop(gpu, None)
            for gpu, memory in free.items():
                if memory >= MIN_FREE_MIB:
                    stable[gpu] = stable.get(gpu, 0) + 1
            candidates = sorted((gpu for gpu, polls in stable.items()
                                 if polls >= STABLE_POLLS and gpu not in active),
                                key=lambda gpu: free.get(gpu, 0), reverse=True)
            if len(active) < MAX_ACTIVE:
                for gpu in candidates:
                    pending = next((job for job in manifest["jobs"]
                                    if job["status"] == "pending"
                                    and not job.get("deferred_until_active_drained")), None)
                    if pending is None or len(active) >= MAX_ACTIVE:
                        break
                    if sweep.code_hashes() != manifest["source_sha256"]:
                        status.update(phase="failed", error="C1 source changed while queued", updated_at=now())
                        save(sweep.STATE, status)
                        return 1
                    attempt = int(pending.get("attempt", 1))
                    logfile = log_dir / f"weight_{pending['weight']}_seed{pending['seed']}_attempt{attempt}.log"
                    handle = logfile.open("x")
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="4",
                               MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
                    process = subprocess.Popen(pending["command"], cwd=sweep.PROJECT,
                                               stdin=subprocess.DEVNULL, stdout=handle,
                                               stderr=subprocess.STDOUT, start_new_session=True, env=env)
                    pending.update(status="running", gpu=gpu, pid=process.pid, log=str(logfile),
                                   started_at=now(), attempt=attempt)
                    active[gpu] = (process, pending, handle)
                    stable.pop(gpu, None)
                    print(f"{now()} started λ={pending['weight']} seed={pending['seed']} "
                          f"GPU{gpu}, free={free[gpu]} MiB, attempt={attempt}", flush=True)
                    save(manifest_path, manifest)
            status.pop("c3_processes", None)

        phase = "running" if active else "waiting_for_gpu"
        if c3_now:
            phase = "waiting_for_c3"
        status.update(phase=phase,
                      counts=counts(manifest["jobs"]), updated_at=now(), active_gpus=sorted(active),
                      gpu_free_mib=free if 'free' in locals() else {})
        save(sweep.STATE, status)
        time.sleep(POLL_SECONDS)

    if any(job["status"] == "failed" for job in manifest["jobs"]):
        status.update(phase="failed", counts=counts(manifest["jobs"]), updated_at=now())
        save(sweep.STATE, status)
        save(manifest_path, manifest)
        return 1

    sweep.finalize(manifest, log_dir)
    status.update(phase="reported", counts=counts(manifest["jobs"]), updated_at=now(),
                  report=str(HERE / "summary/weight_sweep_report.md"))
    save(sweep.STATE, status)
    print(f"All six runs validated and summarized: {HERE / 'summary/weight_sweep_report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
