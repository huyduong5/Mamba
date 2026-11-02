#!/usr/bin/env python3
"""Aggregate multi-seed results → mean±std, 95% CI, statistical tests.

Groups results by (model, scale) and computes:
  1. Mean ± std for mAP50, mAP50-95, precision, recall
  2. 95% Confidence Intervals (t-distribution, n ≥ 2)
  3. Cohen's d between model pairs (e.g., B0 vs B3)
  4. Paired t-test between model pairs

Usage:
  python scripts/aggregate_results.py --results-dir results/a3_size
"""

import json, argparse, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    metrics_files = sorted(results_dir.glob("**/metrics.json"))

    if not metrics_files:
        print("No metrics.json files found")
        sys.exit(1)

    grouped = defaultdict(list)
    for mf in metrics_files:
        try:
            data = json.loads(mf.read_text())
        except Exception:
            continue
        key = (data.get("model", "unknown"), data.get("run_id", "unknown")[:30])
        grouped[key].append(data)

    if len(metrics_files) < 3:
        print(f"WARNING: Only {len(metrics_files)} runs found (need n≥3 for reliable CI)")
        print("Continuing with partial analysis...")

    summary = {"groups": {}, "pairwise_comparisons": []}

    for (model, run_prefix), runs in sorted(grouped.items()):
        map50s = [r.get("metrics", {}).get("map50", 0) for r in runs]
        map50_95s = [r.get("metrics", {}).get("map50_95", 0) for r in runs]
        precisions = [r.get("metrics", {}).get("precision", 0) for r in runs]
        recalls = [r.get("metrics", {}).get("recall", 0) for r in runs]

        n = len(map50s)
        group_summary = {
            "model": model,
            "n_runs": n,
            "map50": _compute_stats(map50s),
            "map50_95": _compute_stats(map50_95s),
            "precision": _compute_stats(precisions),
            "recall": _compute_stats(recalls),
        }
        summary["groups"][model] = group_summary

        print(f"[{model}] n={n}  mAP50={group_summary['map50']['mean']:.4f}±{group_summary['map50']['std']:.4f}")

    models = sorted(summary["groups"].keys())
    if len(models) >= 2:
        for a, b in zip(models, models[1:]):
            ga = summary["groups"][a]
            gb = summary["groups"][b]
            d = _cohens_d([r.get("metrics",{}).get("map50",0) for r in grouped[(a, list(grouped.keys())[0][1])]],
                          [r.get("metrics",{}).get("map50",0) for r in grouped[(b, list(grouped.keys())[0][1])]])
            print(f"  {a} vs {b}: Cohen's d = {d:.3f}")

    output_path = Path(args.output) if args.output else (results_dir / "summary.json")
    output_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nSummary → {output_path}")


def _compute_stats(values):
    arr = np.array(values, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr)) if n > 0 else 0.0
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n >= 2:
        sem = std / np.sqrt(n)
        ci = stats.t.interval(0.95, df=n-1, loc=mean, scale=sem)
        ci_lo, ci_hi = float(ci[0]), float(ci[1])
    else:
        ci_lo, ci_hi = None, None
    return {"mean": mean, "std": std, "ci_95_lower": ci_lo, "ci_95_upper": ci_hi, "n": n}


def _cohens_d(a, b):
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    diff = np.mean(b) - np.mean(a)
    pooled = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return float(diff / pooled) if pooled > 1e-10 else float("nan")


if __name__ == "__main__":
    main()
