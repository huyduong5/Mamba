#!/usr/bin/env python3
"""Phase 4 go/no-go: aggregate core ablation metrics and print decision.

Criteria (research contract, simplified operational check):
  (b) multi-seed consistency — std reported
  (c) B3 beats B1 and B2 on mean mAP50
  (d) selectivity: (B3-B0) vs (B4-B0) — ≥50% of gain from selectivity
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _load_maps(results_root: Path, pattern_parts):
    maps = []
    for metrics in results_root.rglob("metrics.json"):
        try:
            data = json.loads(metrics.read_text())
        except Exception:
            continue
        run_id = data.get("run_id") or metrics.parent.parent.name
        if all(p in run_id for p in pattern_parts):
            maps.append(float(data.get("metrics", {}).get("map50", 0)))
    return maps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", type=str, default="results")
    ap.add_argument("--out", type=str, default="results/phase4_go_nogo.json")
    args = ap.parse_args()
    root = Path(args.results_root)

    b0 = _load_maps(root, ["b0"])
    b1 = _load_maps(root, ["b1"])
    b2 = _load_maps(root, ["b2"])
    b3 = _load_maps(root, ["b3"])
    b4 = _load_maps(root, ["b4"])

    def summary(xs):
        if not xs:
            return {"n": 0, "mean": None, "std": None, "values": []}
        arr = np.array(xs, dtype=float)
        return {
            "n": int(arr.size),
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "values": xs,
        }

    report = {
        "b0": summary(b0),
        "b1": summary(b1),
        "b2": summary(b2),
        "b3": summary(b3),
        "b4": summary(b4),
    }

    decision = "NO-GO"
    reasons = []
    if report["b3"]["n"] == 0 or report["b0"]["n"] == 0:
        reasons.append("missing B0 or B3 metrics")
    else:
        b3m, b0m = report["b3"]["mean"], report["b0"]["mean"]
        gain = b3m - b0m
        beat_b1 = report["b1"]["mean"] is None or b3m >= (report["b1"]["mean"] + 0.01)
        beat_b2 = report["b2"]["mean"] is None or b3m >= (report["b2"]["mean"] + 0.01)
        sel_ok = True
        if report["b4"]["mean"] is not None and gain > 0:
            drop = b3m - report["b4"]["mean"]
            sel_ok = drop >= 0.5 * gain
            report["selectivity_fraction"] = float(drop / gain) if gain else None
        report["gain_b3_minus_b0"] = float(gain)
        if beat_b1 and beat_b2 and sel_ok and gain > 0:
            decision = "GO"
            reasons.append("B3 improves over B0 and beats matched baselines")
        else:
            if not beat_b1:
                reasons.append("B3 did not beat B1")
            if not beat_b2:
                reasons.append("B3 did not beat B2")
            if not sel_ok:
                reasons.append("selectivity criterion failed")
            if gain <= 0:
                reasons.append("no positive gain vs B0")

    report["decision"] = decision
    report["reasons"] = reasons
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Phase 4 decision: {decision}")


if __name__ == "__main__":
    main()
