#!/usr/bin/env python3
"""Write per-image predictions of a YOLO checkpoint to JSON.

Runs in either environment: tinylight-mamba (Ultralytics 8.4) or the Mamba-YOLO fork
(Ultralytics 8.2). Prediction uses ``predict_all`` from ap_by_bucket, i.e. exactly the
call ``evaluate.py`` makes for bucket AP. ``scripts/score_predictions.py`` turns the JSON
into a metrics.json with the same schema as ``evaluate.py``.

Usage:
  PYTHONPATH=src python scripts/export_predictions.py --model best.pt \
      --data-yaml data_tune.yaml --split val --imgsz 1536 --out preds_val.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinylight_mamba.eval_extra.ap_by_bucket import predict_all, split_images  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-yaml", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import ultralytics
    from ultralytics import YOLO

    from ultralytics.utils.torch_utils import get_flops

    model = YOLO(args.model)
    # model.info() returns None in Ultralytics 8.4; get_flops exists in 8.2 and 8.4.
    info = {"params": int(sum(p.numel() for p in model.model.parameters()))}
    try:
        info["gflops_640"] = round(float(get_flops(model.model, 640)), 2)
    except Exception as e:
        info["gflops_error"] = str(e)

    import time

    images = split_images(Path(args.data_yaml), args.split)
    t0 = time.perf_counter()
    preds = predict_all(model, images, args.conf, args.iou, args.imgsz)
    # End-to-end per-image predict (read, preprocess, forward, NMS) at batch 1 on a shared GPU.
    info["ms_per_image"] = round(1000 * (time.perf_counter() - t0) / max(len(images), 1), 2)
    payload = {
        "meta": {
            "model": str(Path(args.model).resolve()),
            "data_yaml": str(Path(args.data_yaml).resolve()),
            "split": args.split,
            "imgsz": args.imgsz,
            "conf": args.conf,
            "nms_iou": args.iou,
            "ultralytics": ultralytics.__version__,
            "names": {int(k): v for k, v in model.names.items()},
            **info,
        },
        "images": [
            {"path": key, "boxes": [[*map(float, box), float(conf), int(cls)] for conf, cls, box in boxes]}
            for key, boxes in preds.items()
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload))
    n = sum(len(i["boxes"]) for i in payload["images"])
    print(f"wrote {out}: {len(payload['images'])} images, {n} boxes, meta={payload['meta']}")


if __name__ == "__main__":
    main()
