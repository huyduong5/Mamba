"""Ablation experiment orchestrator.

Each ablation is a subcommand. Runs train + eval for each config
combination, tracks which seeds passed/failed.

Usage:
  python -m tinylight_mamba.run_ablation --which a1_scale --seeds 0
  python -m tinylight_mamba.run_ablation --which a7_selectivity --seeds 0,1,2
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Run ablation experiment")
    parser.add_argument("--which", type=str, required=True,
                        choices=["a1_scale", "a3_size", "a4_matched",
                                  "a7_selectivity"])
    parser.add_argument("--data-root", type=str, default="data/bosch")
    parser.add_argument("--seeds", type=str, default="0")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--output-base", type=str, default="results")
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
                "--data-root", cfg["data_root"],
                "--output-dir", str(output_dir / "eval"),
                "--seed", str(cfg["seed"]),
            ]
            subprocess.run(eval_cmd)

    if failed:
        print(f"\n{len(failed)} jobs FAILED:")
        for f in failed:
            print(f"  {f['run_id']} (rc={f['returncode']})")
    else:
        print(f"\nAll {len(configs)} jobs completed.")

    _write_summary(output_base, configs, failed)


def _build_configs(which, seeds, data_root):
    if which == "a1_scale":
        scales = ["p2", "p3", "p4", "p5"]
        return [
            {"config": "configs/model/b3_ssg.yaml", "scale": s,
             "run_id": f"b3__bosch__{s}__row_major__seed{seeds[0]}",
             "seed": seeds[0], "data_root": data_root}
            for s in scales
        ]
    elif which == "a7_selectivity":
        setups = [
            ("b3_ssg", True, "p3"),
            ("b4_ssg_lti", False, "p3"),
        ]
        return [
            {"config": f"configs/model/{name}.yaml", "scale": s,
             "run_id": f"{name}__bosch__{s}__row_major__seed{seed}",
             "seed": seed, "data_root": data_root}
            for name, _, s in setups
            for seed in seeds
        ]
    elif which == "a3_size":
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
    elif which == "a4_matched":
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
    return []


def _write_summary(output_base, configs, failed):
    summary = {
        "ablation": str(output_base.name),
        "n_expected": len(configs),
        "n_failed": len(failed),
        "failed": failed,
    }
    (output_base / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(f"Summary → {output_base / 'summary.json'}")


if __name__ == "__main__":
    main()
