#!/usr/bin/env python3
"""Train official Mamba-YOLO in its own env (Ultralytics fork 8.2.29), same protocol as the
other baselines: Ultralytics default hyperparameters (optimizer auto), batch 8, one seed.

The repo's mbyolo_train.py forces SGD and batch 512; this calls YOLO(cfg).train directly.
No COCO weights are published for Mamba-YOLO, so it starts from random init.

Usage (mambayolo env, cwd = tinylight-mamba):
  python scripts/mamba_yolo_train.py --repo /mnt/.../Mamba-YOLO --data data_tune.yaml \
      --out-dir results/sweeps/bl_screen_mamba/mamba_t_1280 --imgsz 1280 --epochs 30 --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--variant", default="T", choices=["T", "B", "L"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fraction", type=float, default=1.0)
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo))
    os.chdir(args.repo)
    import ultralytics
    from ultralytics import YOLO

    if not str(Path(ultralytics.__file__).resolve()).startswith(str(args.repo.resolve())):
        raise SystemExit(f"ultralytics comes from {ultralytics.__file__}, not the Mamba-YOLO fork")

    cfg = args.repo / "ultralytics" / "cfg" / "models" / "mamba-yolo" / f"Mamba-YOLO-{args.variant}.yaml"
    out = args.out_dir.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    status = out / "status.json"
    model = YOLO(str(cfg))
    out.mkdir(parents=True, exist_ok=True)
    status.write_text(json.dumps({"status": "RUNNING"}))
    try:
        model.train(
            data=str(Path(args.data).resolve()),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            seed=args.seed,
            device=0,
            workers=args.workers,
            fraction=args.fraction,
            project=str(out.parent),
            name=out.name,
            exist_ok=True,
            amp=True,
        )
    except Exception as e:
        status.write_text(json.dumps({"status": "FAILED", "error": str(e)}))
        raise
    best = out / "weights" / "best.pt"
    if not best.exists():
        status.write_text(json.dumps({"status": "FAILED", "error": "no best.pt"}))
        raise SystemExit("training finished without best.pt")
    status.write_text(json.dumps({"status": "SUCCESS", "ultralytics": ultralytics.__version__,
                                  "variant": args.variant, "init": "random (no COCO weights published)"}))
    print(f"best.pt: {best}")


if __name__ == "__main__":
    main()
