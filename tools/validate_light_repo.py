#!/usr/bin/env python3
"""Validate this small repository without torch, a GPU, or the omitted training logs."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / "LIGHT_MANIFEST.json").read_text())
    for entry in manifest["files"]:
        path = ROOT / entry["path"]
        assert path.is_file(), entry["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], entry["path"]
    runs = json.loads((ROOT / "research_review/summary/all_runs.json").read_text())["runs"]
    assert len(runs) == 52
    identities = set()
    for row in runs:
        run = ROOT / row["evidence_path"]
        config = json.loads((run / "config.json").read_text())["args"]
        test = json.loads((run / "test_metrics.json").read_text())
        identity = tuple(row[k] for k in ("family", "dataset", "probe_level", "transfer_mode", "boundary_weight", "seed"))
        assert identity not in identities
        identities.add(identity)
        assert config["seed"] == row["seed"] and config["dataset"] == row["dataset"]
        assert config["max_iterations"] == 15000
        assert row["iterations"] == 15000 and row["validation_count"] == 72
        assert len(test["per_case"]) == test["cases"] == 20
        for name in ("config.json", "best_metrics.json", "test_metrics.json"):
            assert hashlib.sha256((run / name).read_bytes()).hexdigest() == row["artifact_sha256"][name]
        for metric in ("dice", "jc", "hd95", "asd"):
            assert test[metric] == row["test_nms0"][metric]
    groups = json.loads((ROOT / "research_review/summary/all_configurations.json").read_text())["groups"]
    assert len(groups) == 20
    assert manifest["file_count"] < 350 and manifest["entry_count_including_directories"] < 500
    assert manifest["total_bytes"] < 3 * 1024 * 1024
    print(f"PASS: {len(manifest['files'])} file hashes; 52 formal runs; 20 configurations; "
          f"{manifest['entry_count_including_directories']} entries including directories.")
    print("Training completion was checked against original logs before export; raw logs and weights are intentionally omitted.")


if __name__ == "__main__":
    main()
