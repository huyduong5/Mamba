"""AP stratified by GT size bucket (tiny / small / medium / large).

Two matching modes are reported at IoU 0.5 and 0.75:

- agnostic: a prediction may match a GT of any class. This is the number the
  project reported before 2026-10-18 and stays under the top-level keys.
- class_aware: a prediction only matches a GT of its own class; AP is computed
  per class inside each bucket and averaged over classes that have GT there.

TP is scored under the matched GT's bucket, FP under the predicted box's bucket.
AP uses 11-point interpolation, as before.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import yaml

from tinylight_mamba.data.size_bucket import SIZE_BUCKETS, bucket_of

BUCKETS = tuple(SIZE_BUCKETS)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

GtBox = Tuple[int, str, np.ndarray]          # (class, bucket, xyxy px)
PredBox = Tuple[float, int, np.ndarray]      # (conf, class, xyxy px)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / (area_a + area_b - inter + 1e-9)


def _iou_matrix(p: np.ndarray, g: np.ndarray) -> np.ndarray:
    if len(p) == 0 or len(g) == 0:
        return np.zeros((len(p), len(g)), dtype=np.float32)
    x1 = np.maximum(p[:, None, 0], g[None, :, 0])
    y1 = np.maximum(p[:, None, 1], g[None, :, 1])
    x2 = np.minimum(p[:, None, 2], g[None, :, 2])
    y2 = np.minimum(p[:, None, 3], g[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ap = np.clip(p[:, 2] - p[:, 0], 0, None) * np.clip(p[:, 3] - p[:, 1], 0, None)
    ag = np.clip(g[:, 2] - g[:, 0], 0, None) * np.clip(g[:, 3] - g[:, 1], 0, None)
    return inter / (ap[:, None] + ag[None, :] - inter + 1e-9)


def _ap_from_scores(tp: List[int], conf: List[float], n_gt: int) -> float:
    if n_gt == 0:
        return 0.0
    if not tp:
        return 0.0
    order = np.argsort(-np.asarray(conf))
    tp_arr = np.asarray(tp)[order]
    fp_arr = 1 - tp_arr
    tp_c = np.cumsum(tp_arr)
    fp_c = np.cumsum(fp_arr)
    recall = tp_c / n_gt
    precision = tp_c / np.maximum(tp_c + fp_c, 1e-9)
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        p = precision[recall >= t]
        ap += (float(p.max()) if p.size else 0.0) / 11.0
    return float(ap)


def split_images(data_yaml: Path, split: str) -> List[Path]:
    """Images of ``split`` in an Ultralytics data.yaml (directory or .txt list)."""
    data_yaml = Path(data_yaml)
    data = yaml.safe_load(data_yaml.read_text()) or {}
    base = Path(data.get("path") or data_yaml.parent)
    if not base.is_absolute():
        base = (data_yaml.parent / base).resolve()
    entry = data.get(split)
    if entry is None:
        raise KeyError(f"{data_yaml} has no '{split}' entry")
    entries = entry if isinstance(entry, list) else [entry]
    images: List[Path] = []
    for e in entries:
        p = Path(e)
        if not p.is_absolute():
            p = base / p
        if p.suffix == ".txt":
            for line in p.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                q = Path(line)
                images.append(q if q.is_absolute() else (base / q))
        else:
            images.extend(sorted(q for q in p.iterdir() if q.suffix.lower() in IMG_EXTS))
    return images


def label_path_for(img: Path) -> Path:
    """Ultralytics rule: last ``/images/`` becomes ``/labels/``, suffix ``.txt``."""
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def _image_size(img: Path) -> Tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(img) as im:
            return im.size
    except Exception:
        return 1280, 720


def load_gt(images: Iterable[Path]) -> Dict[str, List[GtBox]]:
    out: Dict[str, List[GtBox]] = {}
    for img in images:
        W, H = _image_size(img)
        boxes: List[GtBox] = []
        lbl = label_path_for(img)
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                c, xc, yc, w, h = parts
                xc, yc, w, h = float(xc) * W, float(yc) * H, float(w) * W, float(h) * H
                xyxy = np.array([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], dtype=np.float32)
                boxes.append((int(float(c)), bucket_of(w, h), xyxy))
        out[str(img)] = boxes
    return out


def _match(preds: Sequence[PredBox], gts: Sequence[GtBox], iou_thr: float, class_aware: bool):
    """Greedy match by confidence. Yields (conf, class, bucket, is_tp)."""
    order = sorted(range(len(preds)), key=lambda i: -preds[i][0])
    p_xy = np.stack([preds[i][2] for i in order]) if order else np.zeros((0, 4))
    g_xy = np.stack([g[2] for g in gts]) if gts else np.zeros((0, 4))
    ious = _iou_matrix(p_xy, g_xy)
    used = np.zeros(len(gts), dtype=bool)
    for row, i in enumerate(order):
        conf, cls, box = preds[i]
        cand = ~used
        if class_aware:
            cand &= np.array([g[0] == cls for g in gts], dtype=bool)
        best_j = -1
        if cand.any():
            masked = np.where(cand, ious[row], -1.0)
            j = int(masked.argmax())
            if masked[j] >= iou_thr:
                best_j = j
        if best_j >= 0:
            used[best_j] = True
            yield conf, cls, gts[best_j][1], 1
        else:
            w, h = float(box[2] - box[0]), float(box[3] - box[1])
            yield conf, cls, bucket_of(max(w, 0.0), max(h, 0.0)), 0


def score_buckets(
    gt: Dict[str, List[GtBox]],
    preds: Dict[str, List[PredBox]],
    iou_thr: float,
    class_aware: bool,
) -> Tuple[Dict[str, float], Dict[str, Dict[int, float]]]:
    """Return (bucket AP, per-class AP inside each bucket; empty for agnostic)."""
    tp = defaultdict(list)
    cf = defaultdict(list)
    n_gt = defaultdict(int)
    for key, boxes in gt.items():
        for c, b, _ in boxes:
            n_gt[(c if class_aware else -1, b)] += 1
        for conf, c, b, hit in _match(preds.get(key, []), boxes, iou_thr, class_aware):
            k = (c if class_aware else -1, b)
            tp[k].append(hit)
            cf[k].append(conf)

    per_class: Dict[str, Dict[int, float]] = {b: {} for b in BUCKETS}
    result: Dict[str, float] = {}
    for b in BUCKETS:
        keys = [k for k in n_gt if k[1] == b and n_gt[k] > 0]
        aps = {k[0]: _ap_from_scores(tp[k], cf[k], n_gt[k]) for k in keys}
        if class_aware:
            per_class[b] = {c: round(v, 4) for c, v in sorted(aps.items())}
        result[b] = round(float(np.mean(list(aps.values()))), 4) if aps else 0.0
    return result, per_class


def _mean_excluding(per_class: Dict[str, Dict[int, float]], drop: int) -> Dict[str, float]:
    out = {}
    for b, aps in per_class.items():
        vals = [v for c, v in aps.items() if c != drop]
        out[b] = round(float(np.mean(vals)), 4) if vals else 0.0
    return out


def predict_all(model, images: Sequence[Path], conf: float, nms_iou: float, imgsz: int):
    preds: Dict[str, List[PredBox]] = {}
    for img in images:
        res = model.predict(str(img), conf=conf, iou=nms_iou, imgsz=imgsz, verbose=False)
        boxes: List[PredBox] = []
        if res and res[0].boxes is not None and len(res[0].boxes):
            xyxy = res[0].boxes.xyxy.cpu().numpy()
            confs = res[0].boxes.conf.cpu().numpy()
            clss = res[0].boxes.cls.cpu().numpy()
            for box, c, k in zip(xyxy, confs, clss):
                boxes.append((float(c), int(k), box.astype(np.float32)))
        preds[str(img)] = boxes
    return preds


def compute_ap_by_bucket(
    model,
    data_yaml: Path,
    split: str = "val",
    conf: float = 0.001,
    nms_iou: float = 0.7,
    imgsz: int = 1280,
    max_images: int = 0,
    iou_thrs: Sequence[float] = (0.5, 0.75),
    off_class: int = 0,
) -> Dict:
    images = split_images(data_yaml, split)
    gt = load_gt(images)
    if max_images > 0 and len(images) > max_images:
        with_box = [p for p in images if gt[str(p)]]
        without = [p for p in images if not gt[str(p)]]
        images = (with_box + without)[:max_images]
        gt = {str(p): gt[str(p)] for p in images}

    preds = predict_all(model, images, conf, nms_iou, imgsz)

    n_gt = {b: 0 for b in BUCKETS}
    n_gt_cls: Dict[str, Dict[int, int]] = {b: defaultdict(int) for b in BUCKETS}
    for boxes in gt.values():
        for c, b, _ in boxes:
            n_gt[b] += 1
            n_gt_cls[b][c] += 1

    out: Dict = {"agnostic": {}, "class_aware": {}, "class_aware_no_off": {},
                 "class_aware_per_class": {}}
    for thr in iou_thrs:
        key = f"{thr:g}"
        agn, _ = score_buckets(gt, preds, thr, class_aware=False)
        cls, per_class = score_buckets(gt, preds, thr, class_aware=True)
        out["agnostic"][key] = agn
        out["class_aware"][key] = cls
        out["class_aware_no_off"][key] = _mean_excluding(per_class, off_class)
        out["class_aware_per_class"][key] = per_class

    first = f"{iou_thrs[0]:g}"
    out.update(out["agnostic"][first])
    out["_n_gt"] = n_gt
    out["_n_gt_by_class"] = {b: dict(v) for b, v in n_gt_cls.items()}
    out["_n_images"] = len(images)
    out["_split"] = split
    return out
