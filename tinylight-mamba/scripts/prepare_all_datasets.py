#!/usr/bin/env python3
"""Prepare available datasets and print size-bucket statistics."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from tinylight_mamba.data.yolo_dataset import DATASET_REGISTRY, count_yolo_stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bosch-input", type=str, default="../bstld-DatasetNinja")
    ap.add_argument("--lisa-input", type=str, default=None)
    ap.add_argument("--bdd-images", type=str, default=None)
    ap.add_argument("--bdd-labels", type=str, default=None)
    ap.add_argument("--stats-out", type=str, default="results/dataset_stats.json")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    stats = {}

    # Bosch
    bosch_out = root / "data" / "bosch"
    if not (bosch_out / "data.yaml").exists():
        cmd = [
            sys.executable, str(root / "scripts" / "prepare_bosch.py"),
            "--input", args.bosch_input,
            "--output", str(bosch_out),
        ]
        print("Preparing Bosch...", " ".join(cmd))
        subprocess.run(cmd, check=False)
    if (bosch_out / "data.yaml").exists():
        stats["bosch"] = count_yolo_stats(bosch_out)

    if args.lisa_input:
        subprocess.run([
            sys.executable, str(root / "scripts" / "prepare_lisa.py"),
            "--input", args.lisa_input,
            "--output", str(root / "data" / "lisa"),
        ], check=False)
        lisa = root / "data" / "lisa"
        if (lisa / "data.yaml").exists():
            stats["lisa"] = count_yolo_stats(lisa)

    if args.bdd_images and args.bdd_labels:
        subprocess.run([
            sys.executable, str(root / "scripts" / "prepare_bdd_tl.py"),
            "--images", args.bdd_images,
            "--labels", args.bdd_labels,
            "--output", str(root / "data" / "bdd_tl"),
        ], check=False)
        bdd = root / "data" / "bdd_tl"
        if (bdd / "data.yaml").exists():
            stats["bdd_tl"] = count_yolo_stats(bdd)

    out = Path(args.stats_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f"Stats → {out}")
    print("Registry:", list(DATASET_REGISTRY.keys()))


if __name__ == "__main__":
    main()
