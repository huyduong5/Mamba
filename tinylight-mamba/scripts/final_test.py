#!/usr/bin/env python3
"""Evaluate the final 100-epoch checkpoints on the test split, once.

For every run of the given sweep stages that has ``weights/best.pt``, writes
results/final_test/<stage>/<run>/metrics.json. An existing test result is never
overwritten: the test split is touched once per checkpoint. Then writes
results/final_test/summary.json with mean ± std per group.

Usage (sol1):
  python scripts/final_test.py p6_b0_100ep p6_winner_100ep --gpu 1
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import sweep  # noqa: E402

KEYS = {
    "map50": lambda m: m.get("map50"),
    "map50_no_off": lambda m: m.get("map50_no_off"),
    "map50_95": lambda m: m.get("map50_95"),
    "tiny_cls50": lambda m: (m.get("ap_by_bucket_cls") or {}).get("tiny"),
    "small_cls50": lambda m: (m.get("ap_by_bucket_cls") or {}).get("small"),
    "medium_cls50": lambda m: (m.get("ap_by_bucket_cls") or {}).get("medium"),
    "tiny_cls75": lambda m: (m.get("ap75_by_bucket_cls") or {}).get("tiny"),
    "small_cls75": lambda m: (m.get("ap75_by_bucket_cls") or {}).get("small"),
    "medium_cls75": lambda m: (m.get("ap75_by_bucket_cls") or {}).get("medium"),
    "tiny_agn50": lambda m: (m.get("ap_by_bucket") or {}).get("tiny"),
}


def test_cmd(run: dict, weights: Path, out: Path) -> list:
    cmd = sweep.eval_cmd(run, weights, out)
    cmd[cmd.index("--split") + 1] = "test"
    return cmd


def scorer_metrics(run: dict, weights: Path, out: Path, env: dict) -> bool:
    """Write out/metrics_scorer.json via export_predictions + score_predictions (once)."""
    target = out / "metrics_scorer.json"
    if target.exists():
        return True
    preds = out / "predictions_test.json"
    with open(out / "scorer.log", "a") as log:
        rc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "export_predictions.py"),
             "--model", str(weights), "--data-yaml", str(run["data_yaml"]), "--split", "test",
             "--imgsz", str(run.get("imgsz", 1280)), "--out", str(preds)],
            stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT)).returncode
        if rc == 0:
            rc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "score_predictions.py"), str(preds),
                 "--out", str(target), "--seed", str(run.get("seed", 0))],
                stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT)).returncode
    return rc == 0 and target.exists()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stages", nargs="+")
    ap.add_argument("--gpu", default=os.environ.get("CUDA_DEVICE"))
    ap.add_argument("--scorer", action="store_true",
                    help="Also score every checkpoint with scripts/score_predictions.py "
                         "(metrics_scorer.json), the metric shared with Mamba-YOLO")
    args = ap.parse_args()

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{env.get('PYTHONPATH', '')}"
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    out_root = ROOT / "results" / "final_test"
    groups: dict = {}
    for stage in args.stages:
        spec = sweep.load_sweep(ROOT / "configs" / "sweeps" / f"{stage}.yaml")
        for run in spec["runs"]:
            weights = sweep.stage_dir(spec) / run["name"] / "weights" / "best.pt"
            out = out_root / stage / run["name"]
            metrics = out / "metrics.json"
            if run.get("external"):
                # Mamba-YOLO: scripts/run_mamba_yolo.sh <stage> <run> ... test writes metrics.json
                if not metrics.exists():
                    print(f"skip {stage}/{run['name']}: external, no test metrics yet")
                    continue
            elif not metrics.exists():
                if not weights.exists():
                    print(f"skip {stage}/{run['name']}: no best.pt")
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                print(f"TEST {stage}/{run['name']}", flush=True)
                with open(out.parent / f"{run['name']}.log", "a") as log:
                    rc = subprocess.run(test_cmd(run, weights, out), stdout=log,
                                        stderr=subprocess.STDOUT, env=env, cwd=str(ROOT)).returncode
                if rc != 0 or not metrics.exists():
                    print(f"FAILED {stage}/{run['name']} rc={rc}")
                    continue
            if args.scorer and not run.get("external"):
                if not scorer_metrics(run, weights, out, env):
                    print(f"SCORER FAILED {stage}/{run['name']}")
            m = json.loads(metrics.read_text())["metrics"]
            g = groups.setdefault(f"{stage}:{run['group']}", {k: [] for k in KEYS})
            for k, fn in KEYS.items():
                v = fn(m)
                if v is not None:
                    g[k].append(float(v))

    summary = {}
    for name, vals in groups.items():
        summary[name] = {
            k: {"n": len(v), "mean": round(statistics.mean(v), 4) if v else None,
                "std": round(statistics.stdev(v), 4) if len(v) > 1 else 0.0, "values": v}
            for k, v in vals.items()
        }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({g: {k: (s["mean"], s["std"]) for k, s in v.items()} for g, v in summary.items()},
                     indent=1))


if __name__ == "__main__":
    main()
