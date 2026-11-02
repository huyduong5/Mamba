#!/usr/bin/env python3
"""Score a predictions JSON (scripts/export_predictions.py) into an evaluate.py-style metrics.json.

Per-class AP uses Ultralytics' own matching (``BaseValidator.match_predictions`` over IoU
0.50:0.95) and ``ap_per_class``. Bucket AP uses ``score_buckets`` from ap_by_bucket, the same
function evaluate.py uses, so those numbers are identical for identical predictions.
Differences to ``model.val()``: predictions come from per-image ``predict`` (no rect
batching) and duplicate GT boxes are not removed; mAP50 can differ by a few thousandths.

Usage:
  PYTHONPATH=src python scripts/score_predictions.py preds_val.json --out eval_val/metrics.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinylight_mamba.eval_extra.ap_by_bucket import (  # noqa: E402
    BUCKETS,
    _mean_excluding,
    load_gt,
    score_buckets,
)

OFF_CLASS = 0


def per_class_ap(gt: dict, preds: dict, nc: int):
    """Return (ap50 per class, ap50-95 per class, mean P, mean R, class ids with GT)."""
    from ultralytics.engine.validator import BaseValidator
    from ultralytics.utils.metrics import ap_per_class, box_iou

    matcher = SimpleNamespace(iouv=torch.linspace(0.5, 0.95, 10))
    tps, confs, pcls, tcls = [], [], [], []
    for key, gboxes in gt.items():
        pboxes = preds.get(key, [])
        t_cls = np.array([g[0] for g in gboxes], dtype=np.int64)
        tcls.append(t_cls)
        if not pboxes:
            continue
        p_xy = torch.tensor(np.stack([p[2] for p in pboxes]), dtype=torch.float32)
        p_conf = np.array([p[0] for p in pboxes], dtype=np.float32)
        p_cls = np.array([p[1] for p in pboxes], dtype=np.int64)
        if len(gboxes):
            g_xy = torch.tensor(np.stack([g[2] for g in gboxes]), dtype=torch.float32)
            iou = box_iou(g_xy, p_xy)
            correct = BaseValidator.match_predictions(
                matcher, torch.from_numpy(p_cls), torch.from_numpy(t_cls), iou
            ).numpy()
        else:
            correct = np.zeros((len(pboxes), 10), dtype=bool)
        tps.append(correct)
        confs.append(p_conf)
        pcls.append(p_cls)

    target_cls = np.concatenate(tcls) if tcls else np.zeros(0, dtype=np.int64)
    if not tps:
        return {}, {}, 0.0, 0.0, sorted(set(target_cls.tolist()))
    out = ap_per_class(np.concatenate(tps), np.concatenate(confs), np.concatenate(pcls), target_cls)
    _, _, p, r, _, ap, classes = out[:7]
    ap50 = {int(c): float(ap[i, 0]) for i, c in enumerate(classes)}
    ap5095 = {int(c): float(ap[i].mean()) for i, c in enumerate(classes)}
    return ap50, ap5095, float(np.mean(p)) if len(p) else 0.0, float(np.mean(r)) if len(r) else 0.0, list(map(int, classes))


def score(payload: dict) -> dict:
    meta = payload["meta"]
    names = {int(k): v for k, v in (meta.get("names") or {}).items()}
    images = [Path(i["path"]) for i in payload["images"]]
    gt = load_gt(images)
    preds = {
        i["path"]: [(b[4], int(b[5]), np.array(b[:4], dtype=np.float32)) for b in i["boxes"]]
        for i in payload["images"]
    }

    ap50, ap5095, mp, mr, classes = per_class_ap(gt, preds, len(names))
    map50 = float(np.mean(list(ap50.values()))) if ap50 else 0.0
    map5095 = float(np.mean(list(ap5095.values()))) if ap5095 else 0.0
    per_class = {str(names.get(c, c)): round(v, 4) for c, v in sorted(ap50.items())}
    no_off = [v for c, v in ap50.items() if c != OFF_CLASS]

    buckets = {}
    for thr, tag in ((0.5, ""), (0.75, "ap75_")):
        agn, _ = score_buckets(gt, preds, thr, class_aware=False)
        cls, per = score_buckets(gt, preds, thr, class_aware=True)
        buckets[f"{tag}agn"], buckets[f"{tag}cls"], buckets[f"{tag}per"] = agn, cls, per
        buckets[f"{tag}no_off"] = _mean_excluding(per, OFF_CLASS)

    n_gt = {b: 0 for b in BUCKETS}
    for boxes in gt.values():
        for _, b, _ in boxes:
            n_gt[b] += 1

    return {
        "run_id": Path(meta["model"]).parent.parent.name,
        "model": Path(meta["model"]).parent.parent.name,
        "dataset": "bosch",
        "context_transform": "full",
        "seed": None,
        "metrics": {
            "precision": mp,
            "recall": mr,
            "map50": map50,
            "map50_95": map5095,
            "map50_per_class": per_class,
            "map50_no_off": round(float(np.mean(no_off)), 4) if no_off else 0.0,
            "ap_by_bucket": buckets["agn"],
            "ap75_by_bucket": buckets["ap75_agn"],
            "ap_by_bucket_cls": buckets["cls"],
            "ap75_by_bucket_cls": buckets["ap75_cls"],
            "ap_by_bucket_cls_no_off": buckets["no_off"],
            "ap75_by_bucket_cls_no_off": buckets["ap75_no_off"],
            "ap_by_bucket_cls_per_class": {"0.5": buckets["per"], "0.75": buckets["ap75_per"]},
            "ap_by_bucket_meta": {"n_gt": n_gt, "n_images": len(images), "split": meta["split"],
                                  "class_names": names},
        },
        "efficiency": {
            "params_m": round(meta.get("params", 0) / 1e6, 4),
            "gflops": meta.get("gflops_640", 0.0),
            "ms_per_image": meta.get("ms_per_image"),
        },
        "provenance": {
            "checkpoint_path": meta["model"],
            "data_yaml": meta["data_yaml"],
            "split": meta["split"],
            "conf": meta["conf"],
            "nms_iou": meta["nms_iou"],
            "imgsz": meta["imgsz"],
            "ultralytics_at_predict": meta.get("ultralytics"),
            "scored_by": "scripts/score_predictions.py",
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    metrics = score(json.loads(args.predictions.read_text()))
    metrics["seed"] = args.seed
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2))
    m = metrics["metrics"]
    print(json.dumps({k: m[k] for k in ("map50", "map50_95", "map50_no_off", "map50_per_class",
                                        "ap_by_bucket", "ap_by_bucket_cls", "ap75_by_bucket_cls")}))


if __name__ == "__main__":
    main()
