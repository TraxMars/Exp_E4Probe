#!/usr/bin/env python3
"""Queue the four Pancreas C3 transfer modes at boundary weight 0.015."""
from __future__ import annotations

import json
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
C3 = ROOT / "MT_DS_PL_C3"
WEIGHT_STATE = ROOT / "MT_DS_PL_C1_WeightSweep" / "queue_status.json"
OUTPUT_ROOT = HERE / "Results_transfer_weight_0p015"
LOG_ROOT = HERE / "launch_logs"
STATE = HERE / "queue_status.json"
WEIGHT = 0.015
SEED = 42
MODES = ("sham", "cbcd", "random", "bottom")
MIN_FREE_MIB = 1
STABLE_POLLS = 1
POLL_SECONDS = 15
MAX_ACTIVE = 4
MAX_ATTEMPTS = 5

sys.path.insert(0, str(C3 / "code"))
from provenance import source_manifest  # noqa: E402


def now() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def gpu_memory() -> dict[int, int]:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    return {int(index): int(memory) for index, memory in
            (line.split(",") for line in output.splitlines())}


def count(jobs: list[dict]) -> dict[str, int]:
    return {state: sum(job["status"] == state for job in jobs)
            for state in ("pending", "running", "finished", "failed")}


def complete(job: dict) -> bool:
    output = Path(job["output_dir"])
    expected = {"dataset": "Pancreas", "seed": SEED, "probe_level": "e4",
                "transfer_mode": job["mode"], "boundary_weight": WEIGHT,
                "max_iterations": 15000}
    try:
        config = json.loads((output / "config.json").read_text())["args"]
        best = json.loads((output / "best_metrics.json").read_text())
        test = json.loads((output / "test_metrics.json").read_text())
        log = (output / "log.txt").read_text(errors="replace")
    except (OSError, ValueError, KeyError):
        return False
    return (all(config.get(key) == value for key, value in expected.items())
            and best.get("iteration", 0) <= 15000 and "finished at iteration 15000" in log
            and all(key in best for key in ("dice", "hd95", "asd"))
            and all(key in test for key in ("dice", "hd95", "asd")))


def weights_finished() -> bool:
    try:
        state = json.loads(WEIGHT_STATE.read_text())
    except (OSError, ValueError):
        return False
    return state.get("phase") == "reported" and state.get("counts", {}).get("finished") == 6


def worker_alive(job: dict) -> bool:
    try:
        command = Path(f"/proc/{int(job['pid'])}/cmdline").read_bytes().split(b"\0")
        return str(C3 / "code/train.py").encode() in command and str(job["output_dir"]).encode() in command
    except (OSError, KeyError, ValueError, TypeError):
        return False


def other_training_gpus() -> set[int]:
    occupied: set[int] = set()
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            command = path.read_bytes().split(b"\0")
            if not any(arg.endswith(b"/code/train.py") and str(ROOT).encode() in arg for arg in command):
                continue
            for variable in path.with_name("environ").read_bytes().split(b"\0"):
                if variable.startswith(b"CUDA_VISIBLE_DEVICES="):
                    occupied.update(int(gpu) for gpu in variable.split(b"=", 1)[1].split(b",") if gpu.isdigit())
        except (OSError, ValueError):
            continue
    return occupied


def record_failure(job: dict, reason: str) -> None:
    attempt = int(job.get("attempt", 1))
    output = Path(job["output_dir"])
    archive = None
    if output.exists():
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
        archive = output.with_name(f"{output.name}_attempt{attempt}_{stamp}")
        output.rename(archive)
    job.setdefault("attempt_history", []).append({
        "attempt": attempt, "reason": reason, "gpu": job.get("gpu"),
        "log": job.get("log"), "exit_code": job.get("exit_code"),
        "archived_partial_output": str(archive) if archive else None, "recorded_at": now(),
    })
    job.update(status="pending" if attempt < MAX_ATTEMPTS else "failed", error=reason)
    if attempt < MAX_ATTEMPTS:
        job["attempt"] = attempt + 1
        for key in ("pid", "gpu", "log", "started_at", "finished_at", "exit_code"):
            job.pop(key, None)


def main() -> int:
    lock = (HERE / "schedule.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another C3 low-weight supervisor holds the queue lock")
    if STATE.exists():
        # A detached shell can end while the scheduler is waiting.  Resuming a
        # registered all-pending manifest is safe; any started run needs review.
        state = json.loads(STATE.read_text())
        manifest_path = Path(state["manifest"])
        manifest = json.loads(manifest_path.read_text())
        jobs = manifest["jobs"]
        sources = manifest["source_sha256"]
        if source_manifest(C3) != sources:
            raise SystemExit("C3 source changed after the manifest was registered")
        for job in jobs:
            if job["status"] == "running" and not worker_alive(job):
                if complete(job):
                    job.update(status="finished", finished_at=now())
                else:
                    record_failure(job, "worker exited before supervisor recovery")
        state.update(phase="waiting_for_gpu", counts=count(jobs), updated_at=now(), active_gpus=[])
        atomic_json(STATE, state)
    else:
        if OUTPUT_ROOT.exists() or LOG_ROOT.exists():
            raise SystemExit("Results or logs directory already exists; inspect it before launching")
        sources = source_manifest(C3)
        jobs: list[dict] = []
        for mode in MODES:
            output = OUTPUT_ROOT / f"{mode}_e4" / f"seed_{SEED}" / "Pancreas_6l"
            command = [sys.executable, "-u", str(C3 / "code" / "train.py"),
                       "--dataset", "Pancreas", "--probe_level", "e4",
                       "--transfer_mode", mode, "--boundary_weight", str(WEIGHT),
                       "--seed", str(SEED), "--output_dir", str(output)]
            jobs.append({"mode": mode, "seed": SEED, "dataset": "Pancreas", "weight": WEIGHT,
                         "probe_level": "e4", "output_dir": str(output), "command": command,
                         "status": "pending"})
        LOG_ROOT.mkdir(parents=True)
        manifest_path = LOG_ROOT / (datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f") + ".json")
        manifest = {"experiment": "C3 Pancreas E4 transfer at lambda=0.015, seed=42",
                    "created_at": now(), "source_project": str(C3), "source_sha256": sources,
                    "protocol": {"modes": list(MODES), "dataset": "Pancreas", "probe_level": "e4",
                                 "seed": SEED, "boundary_weight": WEIGHT, "max_iterations": 15000,
                                 "wait_for_weight_sweep": False, "min_free_mib": MIN_FREE_MIB,
                                 "stable_polls": STABLE_POLLS, "poll_seconds": POLL_SECONDS,
                                 "max_active": MAX_ACTIVE}, "jobs": jobs}
        atomic_json(manifest_path, manifest)
        state = {"manifest": str(manifest_path), "phase": "waiting_for_weight_sweep",
                 "counts": count(jobs), "updated_at": now(), "active_gpus": []}
        atomic_json(STATE, state)
    manifest.setdefault("scheduling_history", []).append({
        "recorded_at": now(), "previous_protocol": dict(manifest["protocol"]),
        "reason": "User requested restoring and starting all registered experiments immediately",
    })
    manifest["protocol"].update(wait_for_weight_sweep=False, min_free_mib=MIN_FREE_MIB,
                                stable_polls=STABLE_POLLS, poll_seconds=POLL_SECONDS,
                                max_active=MAX_ACTIVE, max_attempts=MAX_ATTEMPTS,
                                exclude_other_project_training_gpus=True,
                                retry_after_oom="wait for GPU free memory to increase by 256 MiB since failed launch")
    atomic_json(manifest_path, manifest)
    (HERE / "schedule.pid").write_text(f"{os.getpid()}\n")
    active: dict[int, tuple[subprocess.Popen | None, dict, object | None]] = {}
    for job in jobs:
        if job["status"] == "running":
            active[int(job["gpu"])] = (None, job, None)
    oom_free = {int(gpu): int(memory) for gpu, memory in manifest.get("gpu_oom_free_mib", {}).items()}
    stable: dict[int, int] = {}
    while any(job["status"] == "pending" for job in jobs) or active:
        for gpu, (process, job, handle) in list(active.items()):
            if process is None:
                if worker_alive(job):
                    continue
                exit_code = None
            else:
                exit_code = process.poll()
                if exit_code is None:
                    continue
            if handle is not None:
                handle.close()
            del active[gpu]
            job.update(exit_code=exit_code, finished_at=now(),
                       status="finished" if (exit_code == 0 or process is None) and complete(job) else "failed")
            if job["status"] == "failed":
                log = Path(job["log"]).read_text(errors="replace") if job.get("log") else ""
                if "out of memory" in log.lower():
                    oom_free[gpu] = int(job.get("launch_free_mib", 0))
                    manifest["gpu_oom_free_mib"] = {str(g): m for g, m in oom_free.items()}
                record_failure(job, "CUDA OOM" if "out of memory" in log.lower()
                               else "worker exited or final artifact validation failed")
            atomic_json(manifest_path, manifest)
        if source_manifest(C3) != sources:
            state.update(phase="failed", error="C3 source changed while queued", updated_at=now())
            atomic_json(STATE, state)
            return 1
        try:
            free = gpu_memory()
        except (subprocess.CalledProcessError, FileNotFoundError) as error:
            free = {}
            state["gpu_query_error"] = str(error)
        occupied = other_training_gpus()
        for gpu in list(stable):
            if (free.get(gpu, -1) < MIN_FREE_MIB or gpu in active or gpu in occupied
                    or free.get(gpu, 0) < oom_free.get(gpu, -256) + 256):
                stable.pop(gpu, None)
        for gpu, memory in free.items():
            if (memory >= MIN_FREE_MIB and gpu not in active and gpu not in occupied
                    and memory >= oom_free.get(gpu, -256) + 256):
                stable[gpu] = stable.get(gpu, 0) + 1
        for gpu in sorted((g for g, polls in stable.items() if polls >= STABLE_POLLS and g not in active),
                          key=lambda g: free[g], reverse=True):
            if len(active) >= MAX_ACTIVE:
                break
            job = next((item for item in jobs if item["status"] == "pending"), None)
            if job is None:
                break
            attempt = int(job.get("attempt", 1))
            logfile = manifest_path.with_name(f"{manifest_path.stem}_{job['mode']}_attempt{attempt}.log")
            handle = logfile.open("x")
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="4",
                               MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
            process = subprocess.Popen(job["command"], cwd=C3, stdin=subprocess.DEVNULL,
                                       stdout=handle, stderr=subprocess.STDOUT,
                                       start_new_session=True, env=environment)
            job.update(status="running", gpu=gpu, pid=process.pid, log=str(logfile), started_at=now(),
                       attempt=attempt, launch_free_mib=free[gpu])
            print(f"{now()} started {job['mode']} GPU{gpu} pid={process.pid} attempt={attempt}", flush=True)
            active[gpu] = (process, job, handle)
            stable.pop(gpu, None)
            atomic_json(manifest_path, manifest)
        state.update(phase="running" if active else "waiting_for_gpu", counts=count(jobs),
                     updated_at=now(), active_gpus=sorted(active), gpu_free_mib=free,
                     min_free_mib=MIN_FREE_MIB, stable_gpu_polls=STABLE_POLLS,
                     max_active=MAX_ACTIVE, poll_seconds=POLL_SECONDS, wait_for_weight_sweep=False,
                     occupied_project_gpus=sorted(occupied), gpu_oom_free_mib=manifest.get("gpu_oom_free_mib", {}))
        atomic_json(STATE, state)
        time.sleep(POLL_SECONDS)
    failed = any(job["status"] == "failed" for job in jobs)
    state.update(phase="failed" if failed else "reported", counts=count(jobs), updated_at=now(), active_gpus=[])
    atomic_json(STATE, state)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
