#!/usr/bin/env python3
"""Pick 1280 or 1536 per baseline from the B3 screening leaderboards (val_seq only).

Rule (same as tuning Phase 3): 1536 is chosen only if its class-aware tiny AP50 beats
1280 by more than the noise floor (results/sweeps/noise_floor.json, floor 0.01) and its
mAP50 is not lower than 1280's by more than 0.01. Otherwise 1280.

Usage: python scripts/choose_recipe.py bl_screen_a bl_screen_b bl_screen_mamba
Writes results/sweeps/bl_recipes.json.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SWEEPS = ROOT / "results" / "sweeps"
GUARD_DROP = 0.01


def noise_floor() -> float:
    path = SWEEPS / "noise_floor.json"
    if path.exists():
        return max(float(json.loads(path.read_text())["tiny_cls50"]["std"]), 0.01)
    return 0.013


def load_rows(stages) -> dict:
    rows = {}
    for stage in stages:
        path = SWEEPS / stage / "leaderboard.csv"
        if not path.exists():
            continue
        with open(path) as f:
            for r in csv.DictReader(f):
                if r.get("status") == "done" and r.get("tiny_cls50"):
                    rows[r["run"]] = {"stage": stage, "tiny_cls50": float(r["tiny_cls50"]),
                                      "tiny_cls75": float(r["tiny_cls75"] or 0), "map50": float(r["map50"])}
    return rows


def choose(rows: dict, noise: float) -> dict:
    models = sorted({name.rsplit("_", 1)[0] for name in rows})
    out = {}
    for m in models:
        lo, hi = rows.get(f"{m}_1280"), rows.get(f"{m}_1536")
        if lo is None or hi is None:
            out[m] = {"imgsz": None, "reason": "missing screening run", "1280": lo, "1536": hi}
            continue
        gain = hi["tiny_cls50"] - lo["tiny_cls50"]
        guard_ok = hi["map50"] >= lo["map50"] - GUARD_DROP
        pick = 1536 if gain > noise and guard_ok else 1280
        reason = (f"tiny gain {gain:+.4f} vs noise {noise:.3f}, "
                  f"mAP50 {hi['map50'] - lo['map50']:+.4f}")
        out[m] = {"imgsz": pick, "reason": reason, "1280": lo, "1536": hi}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stages", nargs="+")
    args = ap.parse_args()
    noise = noise_floor()
    result = {"noise": noise, "models": choose(load_rows(args.stages), noise)}
    (SWEEPS / "bl_recipes.json").write_text(json.dumps(result, indent=2))
    for m, d in result["models"].items():
        print(f"{m:10s} -> {d['imgsz']}  ({d['reason']})")


if __name__ == "__main__":
    main()
