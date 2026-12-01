#!/usr/bin/env python3
"""Queue the predeclared Pancreas E4 boundary-weight comparison on SSL29 GPUs."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo


HERE = Path(__file__).resolve().parent
HOME = HERE.parents[1]
PROJECT = HOME / "Exp_E4Probe/MT_DS_PL_C1"
PYTHON = HOME / ".conda/envs/SSL29/bin/python"
RESULTS = HERE / "Results_weight_sweep"
LOG_ROOT = HERE / "launch_logs"
STATE = HERE / "queue_status.json"
MASTER = HOME / "README_全部实验总结.md"
TASK_STATE = HOME / "Exp_E4Probe/TASK_STATE.md"
C3_CONTROL = HOME / "Exp_E4Probe/MT_DS_PL_C3/queue_control.json"
C3_STATUS = HOME / "Exp_E4Probe/MT_DS_PL_C3/queue_status.json"
SEEDS = (42, 500, 1337)
WEIGHTS = (0.015, 0.06)
MIN_FREE_MIB = 9000
MAX_ACTIVE = 2
POLL_SECONDS = 30
LABELS = 6


def now() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def code_hashes() -> dict[str, str]:
    files = sorted((PROJECT / "code").rglob("*.py"))
    return {str(path.relative_to(PROJECT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files}


def active_c3_processes() -> list[dict[str, object]]:
    """Find C3 launchers/trainers from /proc, so stale queue JSON cannot block or race us."""
    matches = ("continue_c3_remaining.py", "MT_DS_PL_C3/code/train.py",
               "MT_DS_PL_C3/scripts/launch_transfer.py", "finalize_c3.py")
    found = []
    for command_file in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            raw = command_file.read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
        except (OSError, PermissionError):
            continue
        if raw and any(match in raw for match in matches):
            pid = int(command_file.parent.name)
            if pid != os.getpid():
                found.append({"pid": pid, "command": raw[:500]})
    return found


def gpu_memory() -> dict[int, int]:
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    return {int(index.strip()): int(memory.strip()) for index, memory in
            (line.split(",", 1) for line in raw.splitlines())}


def completed(job: dict[str, object]) -> bool:
    output = Path(str(job["output_dir"]))
    try:
        with (output / "training_metrics.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        config = json.loads((output / "config.json").read_text())
        best = json.loads((output / "best_metrics.json").read_text())
        test = json.loads((output / "test_metrics.json").read_text())
    except (OSError, ValueError, KeyError, TypeError):
        return False
    args = config.get("args", {})
    return bool(rows and int(float(rows[-1]["iteration"])) >= 15000
                and args.get("probe_level") == "e4"
                and math.isclose(float(args.get("boundary_weight", -1)), float(job["weight"]), abs_tol=1e-10)
                and int(args.get("seed", -1)) == int(job["seed"])
                and args.get("dataset") == "Pancreas"
                and best.get("dice") is not None and test.get("dice") is not None)


def make_jobs() -> list[dict[str, object]]:
    jobs = []
    for weight in WEIGHTS:
        tag = f"weight_{weight:.3f}".replace(".", "p")
        for seed in SEEDS:
            output = RESULTS / tag / f"seed_{seed}" / "Pancreas_6l"
            jobs.append({
                "weight": weight,
                "seed": seed,
                "dataset": "Pancreas",
                "probe_level": "e4",
                "status": "pending",
                "output_dir": str(output),
                "command": [str(PYTHON), "-u", str(PROJECT / "code/train.py"),
                            "--dataset", "Pancreas", "--labelnum", str(LABELS),
                            "--probe_level", "e4", "--boundary_weight", str(weight),
                            "--seed", str(seed), "--output_dir", str(output)],
            })
    return jobs


def metrics_summary() -> tuple[str, dict[str, object]]:
    """Summarize only after strict artifact, configuration, and 15000-step checks."""
    baselines: dict[int, dict[str, object]] = {}
    for seed in SEEDS:
        path = PROJECT / f"Results_C1_E4/seed_{seed}/Pancreas_6l"
        config = json.loads((path / "config.json").read_text())
        metrics = json.loads((path / "test_metrics.json").read_text())
        if config.get("args", {}).get("probe_level") != "e4" or not math.isclose(
                float(config.get("args", {}).get("boundary_weight", -1)), 0.03, abs_tol=1e-10):
            raise RuntimeError(f"Invalid λ=0.03 reference configuration: {path}")
        baselines[seed] = metrics

    rows: dict[float, list[dict[str, object]]] = {weight: [] for weight in WEIGHTS}
    validation: dict[float, list[float]] = {weight: [] for weight in (0.03, *WEIGHTS)}
    for weight in WEIGHTS:
        for seed in SEEDS:
            job = next(j for j in make_jobs() if j["weight"] == weight and j["seed"] == seed)
            if not completed(job):
                raise RuntimeError(f"Incomplete or invalid run: {job['output_dir']}")
            output = Path(str(job["output_dir"]))
            test = json.loads((output / "test_metrics.json").read_text())
            rows[weight].append(test)
            validations = [json.loads(line) for line in (output / "validation_metrics.jsonl").read_text().splitlines()
                           if line.strip()]
            validations.sort(key=lambda item: int(item["iteration"]))
            if len(validations) < 5:
                raise RuntimeError(f"Fewer than five validation records: {output}")
            validation[weight].append(sum(float(v["dice"]) for v in validations[-5:]) / 5.0)
    for seed in SEEDS:
        validations = [json.loads(line) for line in (
            PROJECT / f"Results_C1_E4/seed_{seed}/Pancreas_6l/validation_metrics.jsonl"
        ).read_text().splitlines() if line.strip()]
        validations.sort(key=lambda item: int(item["iteration"]))
        validation[0.03].append(sum(float(v["dice"]) for v in validations[-5:]) / 5.0)

    def mean_sd(values: list[float]) -> tuple[float, float]:
        mean = sum(values) / len(values)
        sd = math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))
        return mean, sd

    report_lines = [
        "# Pancreas E4 boundary-weight sweep",
        "",
        "This is a three-seed dose comparison against the existing C1 E4 λ=0.03 runs. Dice/JC are shown in percent; HD95/ASD are in voxels. The primary outcome is test-list nms0 Dice of each run's best-validation Student.",
        "",
        "| λ | seeds | best test nms0 Dice, mean ± seed SD | Δ vs .03 (pp) | HD95 mean ± SD | ASD mean ± SD | last-5 validation Dice mean |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    report_data: dict[str, object] = {"baseline_weight": 0.03, "seeds": list(SEEDS), "weights": {}}
    baseline_dice = {seed: float(baselines[seed]["dice"]) for seed in SEEDS}
    base_mean, base_sd = mean_sd(list(baseline_dice.values()))
    all_rows = {0.03: [baselines[seed] for seed in SEEDS], **rows}
    for weight in (0.03, *WEIGHTS):
        values = [float(metric["dice"]) for metric in all_rows[weight]]
        m, sd = mean_sd(values)
        hd, hdsd = mean_sd([float(metric["hd95"]) for metric in all_rows[weight]])
        asd, asdsd = mean_sd([float(metric["asd"]) for metric in all_rows[weight]])
        vm, _ = mean_sd(validation[weight])
        delta = m - base_mean
        report_lines.append(f"| {weight:.3f} | 42 / 500 / 1337 | {m*100:.2f} ± {sd*100:.2f} | "
                            f"{delta*100:+.2f} | {hd:.2f} ± {hdsd:.2f} | {asd:.2f} ± {asdsd:.2f} | {vm*100:.2f} |")
        report_data["weights"][str(weight)] = {
            "dice_by_seed": {str(seed): float(metric["dice"]) for seed, metric in zip(SEEDS, all_rows[weight])},
            "dice_mean": m, "dice_seed_sample_sd": sd, "delta_vs_0.03_pp": delta * 100,
            "hd95_mean": hd, "hd95_seed_sample_sd": hdsd,
            "asd_mean": asd, "asd_seed_sample_sd": asdsd,
            "last5_validation_dice_by_seed": validation[weight],
            "last5_validation_dice_mean": vm,
        }
    report_data["weights"]["0.03"].update({"dice_mean": base_mean, "dice_seed_sample_sd": base_sd})

    case_maps: dict[float, dict[str, dict[int, float]]] = {}
    for weight in (0.03, *WEIGHTS):
        case_maps[weight] = {}
        for seed, metrics in zip(SEEDS, all_rows[weight]):
            for item in metrics["per_case"]:
                case_maps[weight].setdefault(str(item["case"]), {})[seed] = float(item["dice"])
    for weight in WEIGHTS:
        weight_cases, baseline_cases = set(case_maps[weight]), set(case_maps[0.03])
        if weight_cases != baseline_cases or len(baseline_cases) != 20:
            raise RuntimeError(f"Expected the same 20 test cases at each weight; got λ={weight}: "
                               f"{len(weight_cases)} vs baseline {len(baseline_cases)}")
        common = sorted(baseline_cases)
        if not common or any(len(case_maps[weight][case]) != 3 or len(case_maps[0.03][case]) != 3 for case in common):
            raise RuntimeError(f"Case/seed mismatch in paired Dice comparison for λ={weight}")
        deltas = [sum(case_maps[weight][case][seed] - case_maps[0.03][case][seed] for seed in SEEDS)
                  / len(SEEDS) for case in common]
        delta_mean, delta_sd = mean_sd(deltas)
        # t_(0.975,19)=2.093; current protocol has 20 Pancreas test.list cases.
        t_crit = 2.093
        half = t_crit * delta_sd / math.sqrt(len(common))
        passed = delta_mean * 100 > 0.4 and (delta_mean - half) > 0
        report_data["weights"][str(weight)].update({
            "paired_case_count": len(common), "paired_case_mean_delta_pp": delta_mean * 100,
            "paired_case_95pct_t_interval_pp": [(delta_mean-half)*100, (delta_mean+half)*100],
            "predeclared_rule_passed": passed,
        })
        report_lines.extend(["", f"λ={weight:.3f} vs λ=0.030: seed-matched, case-paired Dice difference averaged over the three seeds is "
                            f"{delta_mean*100:+.2f} pp (95% t interval {((delta_mean-half)*100):+.2f} to "
                            f"{((delta_mean+half)*100):+.2f}; {len(common)} cases). "
                            f"Predeclared rule (>0.4 pp and interval excludes zero): **{'pass' if passed else 'not passed'}**."])
    report_lines.extend([
        "",
        "Last-five validation Dice is secondary and descriptive. It was measured at the five latest validation checkpoints, not used to redefine the primary result.",
        "",
        "**Protocol limitation:** this C1 training protocol selects checkpoints on `test.list` and evaluates the selected best model on that same list. Therefore these comparisons inherit adaptive selection bias and are internal comparisons, not independent held-out test estimates. The 20 case-paired differences are descriptive case-level uncertainty; they are not 20 independent training replicates.",
        "",
        "Run artifacts: `Results_weight_sweep/`; launch state: `queue_status.json`; source snapshot and per-run logs are under `launch_logs/`.",
    ])
    return "\n".join(report_lines) + "\n", report_data


def update_docs(report_path: str, summary_data: dict[str, object]) -> None:
    master = MASTER.read_text()
    start = "### 19.2 当前轮次：Pancreas E4 边界损失权重对照（进行中）"
    end = "### 19.3 后续轮次"
    if start in master and end in master:
        weights = summary_data["weights"]
        table = [
            "### 19.2 已完成轮次：Pancreas E4 边界损失权重对照",
            "",
            "- 设计：C1 E4 probe，Pancreas 6-label；λ=.015/.060 各 seed 42/500/1337，六组均完成15000步并通过训练配置、日志和指标核验。匹配参照是既有 C1 E4 λ=.030 同seed结果。",
            "- 主指标：best-validation Student 的 test nms0 Dice。判据为相对 λ=.030 三seed均值提升 >.4 pp 且逐病例配对95% t区间不跨0；病例差先在同seed间平均。",
            "",
            "| λ | Dice mean ± seed SD | Δ vs .030 (pp) | 配对病例95%区间 (pp) | 预设判据 |",
            "|---:|---:|---:|---:|---|",
        ]
        for weight in (0.03, *WEIGHTS):
            result = weights[str(weight)]
            if weight == 0.03:
                table.append(f"| {weight:.3f} | {result['dice_mean']*100:.2f} ± {result['dice_seed_sample_sd']*100:.2f} | — | — | 参照 |")
            else:
                interval = result["paired_case_95pct_t_interval_pp"]
                passed = "通过" if result["predeclared_rule_passed"] else "未通过"
                table.append(f"| {weight:.3f} | {result['dice_mean']*100:.2f} ± {result['dice_seed_sample_sd']*100:.2f} | "
                             f"{result['delta_vs_0.03_pp']:+.2f} | [{interval[0]:+.2f}, {interval[1]:+.2f}] | {passed} |")
        table.extend([
            "",
            f"- 逐seed结果、HD95/ASD、末5次验证、判据计算和运行来源见[权重对照报告]({report_path})。",
            "- 限制：C1 用 `test.list` 在线选模并在同一列表报告指标，故存在自适应选模偏倚；此轮只回答 Pancreas/E4 的权重剂量比较，不能外推至 E3 或 LA。",
            "",
        ])
        block = "\n".join(table)
        master = master.replace(start, block).replace(end, end)
    # Update the top-level status snapshot while preserving all earlier findings.
    master = re.sub(r"最近更新：\d{4}-\d{2}-\d{2}（Asia/Shanghai）",
                    f"最近更新：{datetime.now(ZoneInfo('Asia/Shanghai')).date()}（Asia/Shanghai）", master, count=1)
    marker = "| **C3 边界特征迁移首轮** |"
    marker_pos = master.find(marker)
    weights = summary_data["weights"]
    row = ("| **Pancreas E4 λ 权重对照** | "
           f"λ=.015 Δ{weights['0.015']['delta_vs_0.03_pp']:+.2f} pp、"
           f"λ=.060 Δ{weights['0.06']['delta_vs_0.03_pp']:+.2f} pp（各3 seed）；完整判断见第19.2节 | "
           "不能外推到 E3 或 LA；test.list 同时用于选模和报告 |")
    row_pattern = r"^\| \*\*Pancreas E4 λ 权重对照\*\* \|.*$"
    if re.search(row_pattern, master, flags=re.MULTILINE):
        master = re.sub(row_pattern, lambda _: row, master, count=1, flags=re.MULTILINE)
    elif marker_pos >= 0:
        line_end = master.find("\n", marker_pos)
        if line_end >= 0:
            master = master[:line_end+1] + row + "\n" + master[line_end+1:]
    MASTER.write_text(master)

    state = TASK_STATE.read_text()
    note = (f"\n\n## Pancreas E4 边界权重对照完成（{now()}）\n\n"
            f"- λ=0.015、0.060 × seed 42/500/1337 六组均完成15000步；全部训练配置与最终指标通过自动核验。\n"
            f"- 正式报告：`{report_path}`；逐seed输出位于 `MT_DS_PL_C1_WeightSweep/Results_weight_sweep/`。\n"
            f"- 与 C1 E4 λ=0.030 同seed对照；本轮仅覆盖 Pancreas、E4。\n")
    if "## Pancreas E4 边界权重对照完成" not in state:
        TASK_STATE.write_text(state + note)


def finalize(manifest: dict[str, object], log_dir: Path) -> None:
    if len([job for job in manifest["jobs"] if completed(job)]) != 6:
        raise RuntimeError("Not all six jobs passed final artifact validation")
    report, summary = metrics_summary()
    report_path = HERE / "summary/weight_sweep_report.md"
    summary_path = HERE / "summary/weight_sweep_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report)
    write_json(summary_path, summary)
    manifest["phase"] = "reported"
    manifest["reported_at"] = now()
    manifest["report"] = str(report_path)
    manifest["summary_json"] = str(summary_path)
    write_json(log_dir / "manifest.json", manifest)
    update_docs(str(report_path.relative_to(HOME)), summary)


def main() -> int:
    if not PYTHON.is_file():
        raise SystemExit(f"SSL29 Python is missing: {PYTHON}")
    if not (PROJECT / "code/train.py").is_file():
        raise SystemExit(f"C1 training source is missing: {PROJECT}")
    if not MASTER.is_file() or not TASK_STATE.is_file():
        raise SystemExit("Canonical summary/state file is missing")
    source = code_hashes()
    if not source:
        raise SystemExit("No C1 Python source found")
    jobs = make_jobs()
    if any(Path(str(job["output_dir"])).exists() for job in jobs):
        raise SystemExit("Refusing to overwrite a weight-sweep output directory")
    for seed in SEEDS:
        baseline = PROJECT / f"Results_C1_E4/seed_{seed}/Pancreas_6l"
        if not (baseline / "test_metrics.json").is_file() or not (baseline / "best_metrics.json").is_file():
            raise SystemExit(f"Missing λ=0.03 reference results: {baseline}")

    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    log_dir = LOG_ROOT / stamp
    log_dir.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, object] = {
        "experiment": "Pancreas C1 E4 boundary-weight dose comparison",
        "created_at": now(), "environment": "SSL29", "source_project": str(PROJECT),
        "source_sha256": source, "baseline_weight": 0.03, "weights": list(WEIGHTS),
        "seeds": list(SEEDS), "dataset": "Pancreas", "probe_level": "e4",
        "protocol": {"max_iterations": 15000, "min_free_mib": MIN_FREE_MIB,
                     "max_active": MAX_ACTIVE, "max_per_gpu": 1,
                     "start_after_c3_processes_exit": True},
        "jobs": jobs,
    }
    write_json(log_dir / "manifest.json", manifest)
    status = {"manifest": str(log_dir / "manifest.json"), "phase": "waiting_for_c3",
              "counts": {"pending": 6, "running": 0, "finished": 0, "failed": 0},
              "updated_at": now(), "min_free_mib": MIN_FREE_MIB, "max_active": MAX_ACTIVE}
    write_json(STATE, status)
    (HERE / "schedule.pid").write_text(f"{os.getpid()}\n")
    print(f"Registered six runs. C1 source SHA256 entries={len(source)}; manifest={log_dir / 'manifest.json'}",
          flush=True)

    while True:
        busy = active_c3_processes()
        if not busy:
            break
        status.update(phase="waiting_for_c3", updated_at=now(), c3_processes=busy)
        write_json(STATE, status)
        time.sleep(POLL_SECONDS)
    status.update(phase="waiting_for_gpu", updated_at=now(), c3_processes=[])
    write_json(STATE, status)
    print(f"C3 launch/train processes exited at {now()}; waiting for GPU capacity.", flush=True)

    active: dict[int, tuple[subprocess.Popen[bytes], dict[str, object], object, Path]] = {}
    failed = False
    while any(job["status"] == "pending" for job in jobs) or active:
        for gpu, (process, job, log_handle, logfile) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            log_handle.close()
            active.pop(gpu)
            job["exit_code"] = code
            job["finished_at"] = now()
            if code == 0 and completed(job):
                job["status"] = "finished"
                print(f"{now()} finished λ={job['weight']} seed={job['seed']} GPU{gpu}", flush=True)
            else:
                job["status"] = "failed"
                job["error"] = "nonzero exit or final artifact/config validation failed"
                failed = True
                print(f"{now()} failed λ={job['weight']} seed={job['seed']} GPU{gpu} exit={code}", flush=True)
            write_json(log_dir / "manifest.json", manifest)

        counts = {state_name: sum(job["status"] == state_name for job in jobs)
                  for state_name in ("pending", "running", "finished", "failed")}
        status.update(phase="failed" if failed else "running", counts=counts, updated_at=now(),
                      active_gpus=sorted(active))
        write_json(STATE, status)
        if failed and not active:
            break
        if not failed and len(active) < MAX_ACTIVE:
            source_now = code_hashes()
            if source_now != source:
                failed = True
                status.update(phase="failed", error="C1 source changed while jobs were queued", updated_at=now())
                write_json(STATE, status)
                break
            free = gpu_memory()
            occupied = set(active)
            candidates = [gpu for gpu, memory in free.items()
                          if memory >= MIN_FREE_MIB and gpu not in occupied]
            pending = next((job for job in jobs if job["status"] == "pending"), None)
            if pending is not None and candidates:
                gpu = max(candidates, key=free.get)
                logs = log_dir / f"weight_{pending['weight']}_seed{pending['seed']}.log"
                handle = logs.open("x")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="4",
                           MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
                process = subprocess.Popen(pending["command"], cwd=PROJECT, stdin=subprocess.DEVNULL,
                                           stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
                                           env=env)
                pending.update(status="running", gpu=gpu, pid=process.pid, log=str(logs), started_at=now())
                active[gpu] = (process, pending, handle, logs)
                write_json(log_dir / "manifest.json", manifest)
                print(f"{now()} started λ={pending['weight']} seed={pending['seed']} "
                      f"GPU{gpu} free={free[gpu]} MiB pid={process.pid}", flush=True)
        time.sleep(POLL_SECONDS)

    if failed:
        counts = {state_name: sum(job["status"] == state_name for job in jobs)
                  for state_name in ("pending", "running", "finished", "failed")}
        status.update(phase="failed", counts=counts, updated_at=now())
        write_json(STATE, status)
        write_json(log_dir / "manifest.json", manifest)
        return 1
    finalize(manifest, log_dir)
    status.update(phase="reported", counts={"pending": 0, "running": 0, "finished": 6, "failed": 0},
                  updated_at=now(), report=str(HERE / "summary/weight_sweep_report.md"))
    write_json(STATE, status)
    print(f"All six runs validated and summarized: {HERE / 'summary/weight_sweep_report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
