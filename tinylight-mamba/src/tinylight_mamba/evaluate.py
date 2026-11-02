"""Evaluation entry point for TinyLight-Mamba.

Re-injects gate from --config / model_cfg.yaml when evaluating gated models.

Usage:
  python -m tinylight_mamba.evaluate \\
      --model results/b0_baseline/weights/best.pt \\
      --config configs/model/b0_yolo26.yaml \\
      --data-root data/bosch --output-dir results/b0_baseline/eval
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml
from ultralytics import YOLO

from .logging_utils import setup_logger


def main():
    parser = argparse.ArgumentParser(description="Evaluate TinyLight-Mamba")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--config", type=str, default=None,
                        help="Model YAML used at train time (for gate re-inject)")
    parser.add_argument("--data-root", type=str, default="data/bosch")
    parser.add_argument("--data-yaml", type=str, default=None,
                        help="Data YAML to evaluate (default: <data-root>/data.yaml)")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"],
                        help="Split key of the data YAML. Tuning uses val; test is for the final run.")
    parser.add_argument("--output-dir", type=str, default="results/eval")
    parser.add_argument("--image-size", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=4,
                        help="Val batch size (keep small if the GPU is shared)")
    parser.add_argument("--context-transform", type=str, default="full",
                        choices=["full", "local_crop", "context_masked"])
    parser.add_argument("--conf-threshold", type=float, default=0.001,
                        help="Val confidence. 0.001 matches Ultralytics mAP; 0.25 under-reports it.")
    parser.add_argument("--iou-threshold", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0,
                        help="Val dataloader workers. 8 and 2 both deadlocked on sol1; 0 loads in-process.")
    parser.add_argument("--dataset-name", type=str, default="bosch")
    parser.add_argument("--extra-eval", action="store_true",
                        help="Run error_analysis + failure_gallery after val")
    parser.add_argument("--bucket-max-images", type=int, default=0,
                        help="Cap images for ap_by_bucket (0=all)")
    parser.add_argument("--skip-bucket-ap", action="store_true")
    args = parser.parse_args()

    if not args.model or not Path(args.model).is_file():
        raise SystemExit(f"Checkpoint not found: {args.model!r}")

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(output_dir.name)

    data_yaml = args.data_yaml or _get_data_yaml(data_root)
    if not Path(data_yaml).is_file():
        raise SystemExit(f"Data YAML not found: {data_yaml}")
    model_cfg = _resolve_model_cfg(args)

    logger.info(f"Loading model from {args.model}")
    model = _load_eval_model(args.model, model_cfg, logger)

    # A5 context transforms rewrite a temp data.yaml pointing at transformed images
    eval_data_yaml = data_yaml
    transform_root = None
    if args.context_transform != "full":
        transform_root = output_dir / f"ctx_{args.context_transform}"
        eval_data_yaml = _apply_context_transform(
            data_root, transform_root, args.context_transform, logger
        )

    split = args.split if args.context_transform == "full" else "val"
    logger.info(
        f"Running validation on {eval_data_yaml} split={split} "
        f"imgsz={args.image_size} transform={args.context_transform}"
    )
    results = model.val(
        data=str(eval_data_yaml), split=split, imgsz=args.image_size, batch=args.batch,
        conf=args.conf_threshold, iou=args.iou_threshold,
        project=str(output_dir.parent), name=output_dir.name, exist_ok=True,
        workers=args.workers,
    )

    metrics = _extract_metrics(results, args, output_dir, logger, model,
                               Path(eval_data_yaml), split)
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, default=str))
    logger.info(f"Metrics → {metrics_path}")
    _print_summary(metrics, logger)

    if args.extra_eval:
        _run_extra_eval(model, data_root, output_dir, args, logger)


def _resolve_model_cfg(args):
    if args.config:
        path = Path(args.config)
        if path.exists():
            with open(path) as f:
                full = yaml.safe_load(f) or {}
            return full.get("model", full)

    weights = Path(args.model)
    sibling = weights.parent.parent / "model_cfg.yaml"
    if sibling.exists():
        with open(sibling) as f:
            full = yaml.safe_load(f) or {}
        return full.get("model", full)
    return {}


def _load_eval_model(weights, model_cfg, logger):
    from .models.registry import config_expects_gate, tinylight_state_keys

    model = YOLO(weights)
    if not config_expects_gate(model_cfg or {}):
        return model
    # named_modules() hides the tinylight_* alias (same object as model.N.gate),
    # so check state_dict keys. Re-injecting would stack an untrained gate.
    keys = tinylight_state_keys(model.model)
    if not keys:
        raise RuntimeError(
            f"{weights} has no 'tinylight' weights but config expects a gate; "
            "this checkpoint is not the gated model."
        )
    logger.info(f"Checkpoint gate tensors: {len(keys)} (e.g. {keys[0]})")
    return model


def _get_data_yaml(data_root):
    data_yaml = Path(data_root) / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Missing {data_yaml}. Run prepare script first.")
    return str(data_yaml)


def _apply_context_transform(data_root: Path, out_root: Path, mode: str, logger) -> str:
    """Build transformed image set for A5 local_crop / context_masked.

    Labels are copied unchanged (boxes stay in original image coordinates after
    pad/crop that preserves absolute layout for local_crop around GT union, or
    masked background for context_masked).
    """
    try:
        import cv2
        import numpy as np
    except ImportError as e:
        raise RuntimeError("cv2 required for context-transform") from e

    with open(data_root / "data.yaml") as f:
        data = yaml.safe_load(f) or {}

    # Prefer val, fall back to test
    split = "val"
    if not (data_root / "images" / split).exists():
        split = "test"
    img_dir = data_root / "images" / split
    lbl_dir = data_root / "labels" / split
    out_img = out_root / "images" / split
    out_lbl = out_root / "labels" / split
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    n = 0
    for img_path in img_dir.glob("*"):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        H, W = im.shape[:2]
        lbl = lbl_dir / f"{img_path.stem}.txt"
        boxes = []
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 5:
                    continue
                _, xc, yc, w, h = map(float, parts)
                x1 = int((xc - w / 2) * W)
                y1 = int((yc - h / 2) * H)
                x2 = int((xc + w / 2) * W)
                y2 = int((yc + h / 2) * H)
                boxes.append((x1, y1, x2, y2))

        if mode == "local_crop" and boxes:
            pad = 32
            x1 = max(0, min(b[0] for b in boxes) - pad)
            y1 = max(0, min(b[1] for b in boxes) - pad)
            x2 = min(W, max(b[2] for b in boxes) + pad)
            y2 = min(H, max(b[3] for b in boxes) + pad)
            crop = im[y1:y2, x1:x2]
            canvas = np.zeros_like(im)
            canvas[y1:y2, x1:x2] = crop
            out = canvas
        elif mode == "context_masked" and boxes:
            mask = np.zeros((H, W), dtype=np.uint8)
            for x1, y1, x2, y2 in boxes:
                cv2.rectangle(mask, (x1, y1), (x2, y2), 255, thickness=-1)
            # Keep context, zero out object interiors (inverse of local)
            out = im.copy()
            out[mask > 0] = 0
        else:
            out = im

        cv2.imwrite(str(out_img / img_path.name), out)
        if lbl.exists():
            (out_lbl / lbl.name).write_text(lbl.read_text())
        else:
            (out_lbl / f"{img_path.stem}.txt").write_text("")
        n += 1

    names = data.get("names", {})
    if isinstance(names, list):
        names_block = "\n".join(f"  {i}: '{_coerce(n)}'" for i, n in enumerate(names))
    else:
        names_block = "\n".join(f"  {k}: '{_coerce(v)}'" for k, v in names.items())
    yaml_path = out_root / "data.yaml"
    yaml_path.write_text(
        f"path: {out_root.resolve()}\n"
        f"train: images/{split}\n"
        f"val: images/{split}\n"
        f"nc: {data.get('nc', 4)}\n"
        f"names:\n{names_block}\n"
    )
    logger.info(f"Context transform '{mode}' wrote {n} images → {out_root}")
    return str(yaml_path)


def _coerce(v):
    if v is False:
        return "off"
    if v is True:
        return "on"
    return str(v)


def _measure_efficiency(model, imgsz: int, logger) -> dict:
    params_m = 0.0
    gflops = 0.0
    latency_ms = 0.0
    fps = 0.0
    peak_mem = 0.0
    try:
        n = sum(p.numel() for p in model.model.parameters())
        params_m = round(n / 1e6, 4)
    except Exception:
        pass

    try:
        import torch
        device = next(model.model.parameters()).device
        dummy = torch.zeros(1, 3, imgsz, imgsz, device=device)
        # Warmup
        model.model.eval()
        with torch.no_grad():
            for _ in range(3):
                try:
                    model.model(dummy)
                except Exception:
                    # Ultralytics DetectionModel expects different forward
                    break
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            n_iter = 10
            ok = False
            for _ in range(n_iter):
                try:
                    model.model(dummy)
                    ok = True
                except Exception:
                    break
            if device.type == "cuda":
                torch.cuda.synchronize()
            if ok:
                dt = (time.perf_counter() - t0) / n_iter
                latency_ms = round(dt * 1000, 3)
                fps = round(1.0 / dt, 2) if dt > 0 else 0.0
            if device.type == "cuda":
                peak_mem = round(torch.cuda.max_memory_allocated(device) / 1e6, 2)
        # GFLOPs via thop if available
        try:
            from thop import profile
            macs, _ = profile(model.model, inputs=(dummy,), verbose=False)
            gflops = round(macs / 1e9, 4)
        except Exception:
            # Fallback: params heuristic (very rough) — prefer 0 over fake
            gflops = 0.0
    except Exception as e:
        logger.warning(f"Efficiency timing failed: {e}")

    return {
        "params_m": params_m,
        "gflops": gflops,
        "fps": fps,
        "latency_ms_nms_free": latency_ms,
        "latency_ms_with_nms": 0.0,
        "peak_gpu_memory_mb_train": 0.0,
        "peak_gpu_memory_mb_infer": peak_mem,
        "activation_memory_mb": 0.0,
    }


def _per_class_map50(results, names) -> dict:
    """Per-class AP50 from Ultralytics val results, keyed by class name."""
    box = getattr(results, "box", None)
    if box is None:
        return {}
    ap50 = getattr(box, "ap50", None)
    idx = getattr(box, "ap_class_index", None)
    if ap50 is None or idx is None:
        return {}
    names = names or {}
    return {str(names.get(int(c), int(c))): round(float(v), 4) for c, v in zip(idx, ap50)}


def _extract_metrics(results, args, output_dir, logger, model=None, data_yaml=None, split="val"):
    map50 = map50_95 = precision = recall = 0.0
    try:
        if hasattr(results, "results_dict"):
            rd = results.results_dict
            map50 = float(rd.get("metrics/mAP50(B)", 0))
            map50_95 = float(rd.get("metrics/mAP50-95(B)", 0))
            precision = float(rd.get("metrics/precision(B)", 0))
            recall = float(rd.get("metrics/recall(B)", 0))
        elif hasattr(results, "box"):
            map50 = float(results.box.map50)
            map50_95 = float(results.box.map)
            precision = float(getattr(results.box, "mp", 0))
            recall = float(getattr(results.box, "mr", 0))
    except Exception as e:
        logger.warning(f"Could not extract metrics: {e}")

    names = getattr(model, "names", None) if model is not None else None
    per_class_map50 = _per_class_map50(results, names)
    no_off = [v for k, v in per_class_map50.items() if k != "off"]
    map50_no_off = round(sum(no_off) / len(no_off), 4) if no_off else 0.0

    empty = {"tiny": 0.0, "small": 0.0, "medium": 0.0, "large": 0.0}
    ap_by_bucket = dict(empty)
    bucket_extra = {}
    ap_by_bucket_meta = None
    if model is not None and data_yaml is not None and not args.skip_bucket_ap:
        try:
            from .eval_extra.ap_by_bucket import compute_ap_by_bucket
            logger.info("Computing ap_by_bucket (size-stratified AP at IoU 0.5 and 0.75)...")
            raw = compute_ap_by_bucket(
                model,
                Path(data_yaml),
                split=split,
                conf=args.conf_threshold,
                # --iou-threshold is the NMS IoU; bucket matching uses 0.5 / 0.75.
                nms_iou=args.iou_threshold,
                imgsz=args.image_size,
                max_images=args.bucket_max_images,
                iou_thrs=(0.5, 0.75),
            )
            ap_by_bucket = {k: raw["agnostic"]["0.5"][k] for k in empty}
            bucket_extra = {
                "ap75_by_bucket": raw["agnostic"]["0.75"],
                "ap_by_bucket_cls": raw["class_aware"]["0.5"],
                "ap75_by_bucket_cls": raw["class_aware"]["0.75"],
                "ap_by_bucket_cls_no_off": raw["class_aware_no_off"]["0.5"],
                "ap75_by_bucket_cls_no_off": raw["class_aware_no_off"]["0.75"],
                "ap_by_bucket_cls_per_class": raw["class_aware_per_class"],
            }
            logger.info(f"ap_by_bucket(agnostic,0.5)={ap_by_bucket}")
            logger.info(f"ap_by_bucket_cls(0.5)={bucket_extra['ap_by_bucket_cls']}")
            logger.info(f"ap75_by_bucket_cls={bucket_extra['ap75_by_bucket_cls']}")
            ap_by_bucket_meta = {
                "n_gt": raw.get("_n_gt"),
                "n_gt_by_class": raw.get("_n_gt_by_class"),
                "n_images": raw.get("_n_images"),
                "split": split,
                "max_images": args.bucket_max_images,
                "class_names": {int(k): v for k, v in (names or {}).items()},
            }
        except Exception as e:
            logger.warning(f"ap_by_bucket failed: {e}")

    efficiency = {
        "params_m": 0.0, "gflops": 0.0, "fps": 0.0,
        "latency_ms_nms_free": 0.0, "latency_ms_with_nms": 0.0,
        "peak_gpu_memory_mb_train": 0.0, "peak_gpu_memory_mb_infer": 0.0,
        "activation_memory_mb": 0.0,
    }
    if model is not None:
        efficiency = _measure_efficiency(model, args.image_size, logger)

    return {
        "run_id": output_dir.name,
        "model": _model_name(args.model),
        "dataset": args.dataset_name,
        "context_transform": args.context_transform,
        "seed": args.seed,
        "train_domain": "bosch",
        "test_domain": args.dataset_name,
        "metrics": {
            "precision": precision,
            "recall": recall,
            "map50": map50,
            "map50_95": map50_95,
            "map50_per_class": per_class_map50,
            "map50_no_off": map50_no_off,
            "ap_by_bucket": ap_by_bucket,
            **bucket_extra,
            "ap_by_bucket_meta": ap_by_bucket_meta,
            "ap_by_condition": None,
        },
        "efficiency": efficiency,
        "error_breakdown": None,
        "provenance": {
            "checkpoint_path": str(Path(args.model).absolute()),
            "config": args.config,
            "data_yaml": str(data_yaml) if data_yaml else None,
            "split": split,
            "conf": args.conf_threshold,
            "nms_iou": args.iou_threshold,
        },
    }


def _run_extra_eval(model, data_root, output_dir, args, logger):
    try:
        from .eval_extra.error_analysis import analyze_errors
        from .eval_extra.failure_gallery import build_gallery
    except ImportError:
        logger.warning("eval_extra helpers missing — skip --extra-eval")
        return
    try:
        # Lightweight stub: empty FP/FN lists → scaffold gallery dirs
        err = analyze_errors([], [], images=None)
        (output_dir / "error_breakdown.json").write_text(json.dumps(err, indent=2, default=str))
        gallery = build_gallery(err, [], [], [], output_dir / "failure_gallery")
        logger.info(f"Extra eval scaffold → error_breakdown.json, gallery={gallery}")
    except Exception as e:
        logger.warning(f"extra-eval failed: {e}")


def _model_name(model_path):
    path = Path(model_path)
    parts = path.parts
    for i, p in enumerate(parts):
        if p == "weights" and i > 0:
            return parts[i - 1]
    return path.stem


def _print_summary(metrics, logger):
    m = metrics["metrics"]
    b = m.get("ap_by_bucket") or {}
    bc = m.get("ap_by_bucket_cls") or {}
    b75 = m.get("ap75_by_bucket_cls") or {}
    logger.info(
        f"mAP50={m['map50']:.4f} mAP50(no off)={m.get('map50_no_off', 0):.4f} "
        f"mAP50-95={m['map50_95']:.4f} P={m['precision']:.4f} R={m['recall']:.4f} "
        f"tiny(agn)={b.get('tiny', 0):.4f} tiny(cls)={bc.get('tiny', 0):.4f} "
        f"tiny75(cls)={b75.get('tiny', 0):.4f}"
    )


if __name__ == "__main__":
    main()
