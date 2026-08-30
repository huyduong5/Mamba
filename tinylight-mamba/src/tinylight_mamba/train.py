"""Training entry point for TinyLight-Mamba.

Workflow per phase:
  P0.6: B0 baseline — plain YOLO26, no gate injection
  P0.7: A1 scale ablation — B3 SSG at P2/P3/P4/P5, 1 seed each
  P0.8: A3/A4/A7 — multi-seed n=3 for B0/B1/B2/B3/B4

Usage:
  # B0 baseline
  python -m tinylight_mamba.train --config configs/model/b0_yolo26.yaml

  # B3 SSG at P3
  python -m tinylight_mamba.train --config configs/model/b3_ssg.yaml --scale p3
"""

import os
import sys
import json
import argparse
import subprocess
from pathlib import Path

import yaml

from .logging_utils import setup_logger


def main():
    parser = argparse.ArgumentParser(description="Train TinyLight-Mamba")
    parser.add_argument("--config", type=str, default="configs/model/b0_yolo26.yaml")
    parser.add_argument("--data-root", type=str, default="data/bosch")
    parser.add_argument("--output-dir", type=str, default="results/train")
    parser.add_argument("--scale", type=str, default=None,
                        choices=["p2", "p3", "p4", "p5"],
                        help="Override scale from config")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fast-dev-run", action="store_true")
    parser.add_argument("--prepare-data", action="store_true")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = output_dir.name
    logger = setup_logger(run_id)

    status_path = output_dir / "status.json"
    lock_path = output_dir / ".lock"

    if not args.resume and status_path.exists():
        status = json.loads(status_path.read_text())
        if status.get("status") == "SUCCESS":
            logger.error("Run already SUCCESS. Use new output-dir.")
            sys.exit(1)

    if not args.resume and lock_path.exists():
        logger.error("Lock file exists. Another process may be running.")
        sys.exit(1)

    lock_path.write_text(str(os.getpid()))
    status_path.write_text(json.dumps({"status": "RUNNING", "run_id": run_id}))

    try:
        data_yaml_path = _ensure_data_ready(data_root, logger, force=args.prepare_data)
        _run_training(args, data_yaml_path, output_dir, logger)
        status_path.write_text(json.dumps({"status": "SUCCESS", "run_id": run_id}))
        logger.info("Training completed.")
    except Exception as e:
        status_path.write_text(json.dumps({
            "status": "FAILED", "run_id": run_id, "error": str(e)
        }))
        logger.error(f"Training failed: {e}")
        raise
    finally:
        if lock_path.exists():
            lock_path.unlink()


def _ensure_data_ready(data_root, logger, force=False):
    data_yaml = data_root / "data.yaml"
    if not data_yaml.exists() or force:
        logger.info("Preparing Bosch dataset...")
        script = Path(__file__).parent.parent / "scripts" / "prepare_bosch.py"
        result = subprocess.run(
            [sys.executable, str(script), "--input", "bstld-DatasetNinja",
             "--output", str(data_root)],
            capture_output=True, text=True
        )
        logger.info(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
        if result.returncode != 0:
            raise RuntimeError(f"Data prep failed: {result.stderr}")
    return str(data_yaml)


def _run_training(args, data_yaml_path, output_dir, logger):
    from ultralytics import YOLO

    config_path = Path(args.config)
    model_cfg = {}
    scale = args.scale

    if config_path.exists():
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        model_cfg = cfg.get("model", {})
        if scale is None:
            scale = model_cfg.get("scale", None)
        logger.info(f"Config: {model_cfg.get('name', 'unknown')}, "
                    f"scale={scale}, scan={model_cfg.get('scan_strategy', 'N/A')}")

    yolo_model_name = "yolo26n.pt"
    if scale == "p2":
        yolo_model_name = "yolo26n-p2.yaml"
    elif scale is None:
        pass
    elif "s" in model_cfg.get("name", ""):
        yolo_model_name = "yolo26s.pt"

    logger.info(f"Loading: {yolo_model_name}")
    model = YOLO(yolo_model_name)

    gate_module = None
    model_name = model_cfg.get("name", "b0_yolo26")
    if model_name not in ("b0_yolo26", ""):
        from .models.registry import build_gate_module, inject_gate
        gate_module = build_gate_module(model_cfg)
        if gate_module is not None and scale is not None:
            logger.info(f"Injecting {type(gate_module).__name__} at {scale}")
            model, _, _ = inject_gate(model, gate_module, scale)
        else:
            logger.warning(f"No gate built for {model_name} at {scale}")

    image_size = args.image_size
    if image_size is None:
        image_size = model_cfg.get("image_size", 1280)

    if args.fast_dev_run:
        logger.info("FAST DEV RUN: 1 epoch, 2 batches")
        args.epochs = 1
        args.batch_size = 2

    logger.info(f"Training: epochs={args.epochs}, imgsz={image_size}, "
                f"batch={args.batch_size}, seed={args.seed}")

    model.train(
        data=data_yaml_path,
        epochs=args.epochs,
        imgsz=image_size,
        batch=args.batch_size,
        seed=args.seed,
        project=str(output_dir.parent),
        name=output_dir.name,
        exist_ok=True,
        resume=args.resume,
    )

    best_pt = output_dir / "weights" / "best.pt"
    if best_pt.exists():
        logger.info(f"Best checkpoint: {best_pt}")


if __name__ == "__main__":
    main()
