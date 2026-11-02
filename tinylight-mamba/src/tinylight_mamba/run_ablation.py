"""Ablation experiment orchestrator (replaces Colab notebooks).

Maps:
  nb_b0_baseline     → --which b0
  nb_b1_b2_matched   → --which a4_matched
  nb_b3_b4_ssg       → --which a7_selectivity
  nb_a1_scale        → --which a1_scale

Usage:
  python -m tinylight_mamba.run_ablation --which a1_scale --seeds 0
  python -m tinylight_mamba.run_ablation --which a7_selectivity --seeds 0,1,2
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ABLATION_CHOICES = [
    "b0",
    "a1_scale",
    "a2_scan",
    "a3_size",
    "a4_matched",
    "a5_context",
    "a7_selectivity",
    "hybrid_h",
]


def main():
    parser = argparse.ArgumentParser(description="Run ablation experiment")
    parser.add_argument("--which", type=str, required=True, choices=ABLATION_CHOICES)
    parser.add_argument("--data-root", type=str, default="data/bosch")
    parser.add_argument("--seeds", type=str, default="0")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--output-base", type=str, default="results")
    parser.add_argument("--fast-dev-run", action="store_true")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    configs = _build_configs(args.which, seeds, args.data_root)

    if args.dry_run:
        print(f"Ablation: {args.which}, seeds: {seeds}")
        print(f"Configs: {len(configs)}")
        for c in configs:
            print(f"  {c['run_id']}")
        return

    output_base = Path(args.output_base) / args.which
    output_base.mkdir(parents=True, exist_ok=True)

    failed = []
    for i, cfg in enumerate(configs):
        output_dir = output_base / cfg["run_id"]

        if (output_dir / "status.json").exists():
            status = json.loads((output_dir / "status.json").read_text())
            if status.get("status") == "SUCCESS":
                print(f"[{i+1}/{len(configs)}] {cfg['run_id']} — SKIP (done)")
                continue

        print(f"[{i+1}/{len(configs)}] Training {cfg['run_id']}...")
        train_cmd = [
            sys.executable, "-m", "tinylight_mamba.train",
            "--config", cfg["config"],
            "--data-root", cfg["data_root"],
            "--output-dir", str(output_dir),
            "--seed", str(cfg["seed"]),
            "--epochs", str(args.epochs),
        ]
        if cfg.get("scale") is not None:
            train_cmd.extend(["--scale", cfg["scale"]])
        if args.fast_dev_run:
            train_cmd.append("--fast-dev-run")
        result = subprocess.run(train_cmd)
        if result.returncode != 0:
            failed.append({"run_id": cfg["run_id"], "returncode": result.returncode})
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "failed_jobs.log").write_text(
                json.dumps({"run_id": cfg["run_id"], "reason": "train failed",
                            "returncode": result.returncode})
            )
            continue

        best_pt = output_dir / "weights" / "best.pt"
        if best_pt.exists():
            eval_cmd = [
                sys.executable, "-m", "tinylight_mamba.evaluate",
                "--model", str(best_pt),
                "--config", cfg["config"],
                "--data-root", cfg["data_root"],
                "--output-dir", str(output_dir / "eval"),
                "--seed", str(cfg["seed"]),
            ]
            if cfg.get("context_transform"):
                eval_cmd.extend(["--context-transform", cfg["context_transform"]])
            subprocess.run(eval_cmd)

    if failed:
        print(f"\n{len(failed)} jobs FAILED:")
        for f in failed:
            print(f"  {f['run_id']} (rc={f['returncode']})")
    else:
        print(f"\nAll {len(configs)} jobs completed.")

    _write_summary(output_base, configs, failed)


def _build_configs(which, seeds, data_root):
    if which == "b0":
        return [
            {"config": "configs/model/b0_yolo26.yaml", "scale": None,
             "run_id": f"b0__bosch__base__seed{seed}",
             "seed": seed, "data_root": data_root}
            for seed in seeds
        ]
    if which == "a1_scale":
        scales = ["p2", "p3", "p4", "p5"]
        return [
            {"config": "configs/model/b3_ssg.yaml", "scale": s,
             "run_id": f"b3__bosch__{s}__row_major__seed{seeds[0]}",
             "seed": seeds[0], "data_root": data_root}
            for s in scales
        ]
    if which == "a2_scan":
        scans = ["row_major", "bidirectional", "cross_scan"]
        out = []
        for scan in scans:
            for seed in seeds:
                out.append({
                    "config": f"configs/experiment/a2_scan/{scan}.yaml",
                    "scale": "p3",
                    "run_id": f"b3__bosch__p3__{scan}__seed{seed}",
                    "seed": seed,
                    "data_root": data_root,
                    "scan_strategy": scan,
                })
        return out
    if which == "a7_selectivity":
        setups = [
            ("b3_ssg", "p3"),
            ("b4_ssg_lti", "p3"),
        ]
        return [
            {"config": f"configs/model/{name}.yaml", "scale": s,
             "run_id": f"{name}__bosch__{s}__row_major__seed{seed}",
             "seed": seed, "data_root": data_root}
            for name, s in setups
            for seed in seeds
        ]
    if which == "a3_size":
        return [
            {"config": "configs/model/b0_yolo26.yaml", "scale": None,
             "run_id": f"b0__bosch__base__seed{seed}",
             "seed": seed, "data_root": data_root}
            for seed in seeds
        ] + [
            {"config": "configs/model/b3_ssg.yaml", "scale": "p3",
             "run_id": f"b3__bosch__p3__row_major__seed{seed}",
             "seed": seed, "data_root": data_root}
            for seed in seeds
        ]
    if which == "a4_matched":
        models = [
            ("b1_attn_gate", "configs/model/b1_attn_gate.yaml", "p3"),
            ("b2_conv_gate", "configs/model/b2_conv_gate.yaml", "p3"),
            ("b3_ssg", "configs/model/b3_ssg.yaml", "p3"),
        ]
        return [
            {"config": cfg_path, "scale": s,
             "run_id": f"{name}__bosch__{s}__seed{seed}",
             "seed": seed, "data_root": data_root}
            for name, cfg_path, s in models
            for seed in seeds
        ]
    if which == "a5_context":
        transforms = ["full", "local_crop", "context_masked"]
        out = []
        for tr in transforms:
            for seed in seeds:
                out.append({
                    "config": "configs/model/b3_ssg.yaml",
                    "scale": "p3",
                    "run_id": f"b3__bosch__p3__ctx_{tr}__seed{seed}",
                    "seed": seed,
                    "data_root": data_root,
                    "context_transform": tr,
                })
        return out
    if which == "hybrid_h":
        return [
            {"config": "configs/model/hybrid_h.yaml", "scale": "p2",
             "run_id": f"hybrid_h__bosch__p2p3__cross_scan__seed{seed}",
             "seed": seed, "data_root": data_root}
            for seed in seeds
        ]
    return []


def _write_summary(output_base, configs, failed):
    summary = {
        "ablation": str(output_base.name),
        "n_expected": len(configs),
        "n_failed": len(failed),
        "failed": failed,
    }
    (output_base / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Summary → {output_base / 'summary.json'}")


if __name__ == "__main__":
    main()
