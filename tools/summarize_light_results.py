#!/usr/bin/env python3
"""Recompute test means and seed sample SD using the retained per-run JSON evidence."""
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = json.loads((ROOT / "research_review/summary/all_runs.json").read_text())["runs"]
    expected = json.loads((ROOT / "research_review/summary/all_configurations.json").read_text())["groups"]
    groups = defaultdict(list)
    keys = ("family", "dataset", "probe_level", "transfer_mode", "boundary_weight")
    for row in rows:
        test = json.loads((ROOT / row["evidence_path"] / "test_metrics.json").read_text())
        groups[tuple(row[k] for k in keys)].append(test)
    print("family,dataset,level,mode,weight,n_seeds,dice_mean_pct,dice_seed_sample_sd_pp")
    for group in expected:
        identity = tuple(group[k] for k in keys)
        values = groups[identity]
        assert len(values) == group["n_seeds"]
        for metric in ("dice", "jc", "hd95", "asd"):
            scale = 100 if metric in ("dice", "jc") else 1
            samples = [v[metric] * scale for v in values]
            assert math.isclose(statistics.mean(samples), group[metric + "_mean"], abs_tol=1e-10)
            sd = statistics.stdev(samples) if len(samples) > 1 else None
            assert (sd is None and group[metric + "_seed_sample_sd"] is None) or (
                sd is not None and math.isclose(sd, group[metric + "_seed_sample_sd"], abs_tol=1e-10))
        sd = group["dice_seed_sample_sd"]
        print(",".join(map(str, (*identity, len(values), group["dice_mean"], "" if sd is None else sd))))
    print("PASS: all 20 configurations reproduce from retained test_metrics.json; single-seed SD stays undefined.")


if __name__ == "__main__":
    main()
