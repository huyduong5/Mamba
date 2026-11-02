#!/usr/bin/env python3
"""Draw random Bosch YOLO boxes onto images for visual QA.

Usage:
  python scripts/viz_bosch_labels.py --data-root data/bosch --n 24 --out results/label_viz
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tinylight_mamba.data.class_map import ID_TO_NAME, YOLO_NAMES  # noqa: E402

# BGR colors: off, green, red, yellow
COLORS = {
    0: (160, 160, 160),
    1: (60, 180, 60),
    2: (40, 40, 220),
    3: (0, 220, 220),
}


def load_boxes(lbl_path: Path):
    boxes = []
    text = lbl_path.read_text() if lbl_path.exists() else ""
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        xc, yc, w, h = map(float, parts[1:])
        boxes.append((cid, xc, yc, w, h))
    return boxes


def draw(img, boxes):
    H, W = img.shape[:2]
    for cid, xc, yc, w, h in boxes:
        x1 = int((xc - w / 2) * W)
        y1 = int((yc - h / 2) * H)
        x2 = int((xc + w / 2) * W)
        y2 = int((yc + h / 2) * H)
        color = COLORS.get(cid, (255, 255, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        name = ID_TO_NAME.get(cid, str(cid))
        cv2.putText(img, name, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return img


def pick_samples(data_root: Path, split: str, n: int, rng: random.Random):
    img_dir = data_root / "images" / split
    lbl_dir = data_root / "labels" / split
    paths = sorted(img_dir.glob("*.png"))
    if not paths:
        return []

    # Prefer images with yellow/off/tiny boxes when available.
    preferred, other = [], []
    for img_path in paths:
        boxes = load_boxes(lbl_dir / f"{img_path.stem}.txt")
        if not boxes:
            other.append(img_path)
            continue
        has_interest = any(b[0] in (0, 3) or b[3] * b[4] < 0.0002 for b in boxes)
        (preferred if has_interest else other).append(img_path)

    pool = preferred + other
    if len(pool) <= n:
        return pool
    # take up to n/2 preferred then fill
    pref_n = min(len(preferred), max(n // 2, 1))
    chosen = rng.sample(preferred, pref_n) if preferred else []
    remain = [p for p in pool if p not in chosen]
    need = n - len(chosen)
    if need > 0 and remain:
        chosen.extend(rng.sample(remain, min(need, len(remain))))
    return chosen


def save_focus_crops(data_root: Path, out: Path, per_class: int, rng: random.Random) -> Dict[str, int]:
    """Save enlarged crops of off, yellow, and tiny boxes for visual QA."""
    counts = {"off": 0, "yellow": 0, "tiny": 0}
    targets = {0: "off", 3: "yellow"}
    crop_dir = out / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        img_dir = data_root / "images" / split
        lbl_dir = data_root / "labels" / split
        paths = list(img_dir.glob("*.png"))
        rng.shuffle(paths)
        for img_path in paths:
            if all(counts[k] >= per_class for k in counts):
                break
            boxes = load_boxes(lbl_dir / f"{img_path.stem}.txt")
            img = None
            for cid, xc, yc, w, h in boxes:
                kind = targets.get(cid)
                if kind is None and w * h < (16 * 16) / (1280 * 720):
                    kind = "tiny"
                if kind is None or counts[kind] >= per_class:
                    continue
                if img is None:
                    img = cv2.imread(str(img_path))
                    if img is None:
                        break
                H, W = img.shape[:2]
                x1 = int((xc - w / 2) * W)
                y1 = int((yc - h / 2) * H)
                x2 = int((xc + w / 2) * W)
                y2 = int((yc + h / 2) * H)
                pad = 40
                c1 = max(0, x1 - pad)
                r1 = max(0, y1 - pad)
                c2 = min(W, x2 + pad)
                r2 = min(H, y2 + pad)
                crop = img[r1:r2, c1:c2]
                if crop.size == 0:
                    continue
                zoom = cv2.resize(crop, (max(96, crop.shape[1] * 4), max(96, crop.shape[0] * 4)), interpolation=cv2.INTER_NEAREST)
                name = ID_TO_NAME.get(cid, str(cid))
                dest = crop_dir / f"{split}_{kind}_{counts[kind]:02d}_{img_path.stem}_{name}.jpg"
                cv2.imwrite(str(dest), zoom)
                counts[kind] += 1
    (out / "crop_counts.json").write_text(json.dumps(counts, indent=2))
    return counts


def color_probe(data_root: Path, per_class: int, rng: random.Random) -> Dict[str, Dict[str, float]]:
    """Median hue/value of the brightest pixels inside boxes, per class."""
    buckets = {name: [] for name in YOLO_NAMES}
    for split in ("test", "train"):
        img_dir = data_root / "images" / split
        lbl_dir = data_root / "labels" / split
        paths = list(img_dir.glob("*.png"))
        rng.shuffle(paths)
        if all(len(v) >= per_class for v in buckets.values()):
            break
        for img_path in paths:
            if all(len(v) >= per_class for v in buckets.values()):
                break
            boxes = load_boxes(lbl_dir / f"{img_path.stem}.txt")
            need = []
            for box in boxes:
                name = ID_TO_NAME.get(box[0])
                if name and len(buckets[name]) < per_class:
                    need.append(box)
            if not need:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            H, W = img.shape[:2]
            for cid, xc, yc, w, h in need:
                name = ID_TO_NAME[cid]
                if len(buckets[name]) >= per_class:
                    continue
                x1 = max(0, int((xc - w / 2) * W))
                y1 = max(0, int((yc - h / 2) * H))
                x2 = min(W, int((xc + w / 2) * W))
                y2 = min(H, int((yc + h / 2) * H))
                if x2 <= x1 or y2 <= y1:
                    continue
                patch = hsv[y1:y2, x1:x2]
                value = patch[:, :, 2].reshape(-1)
                if value.size == 0:
                    continue
                k = max(1, int(value.size * 0.2))
                idx = np.argpartition(value, -k)[-k:]
                buckets[name].append(
                    (float(np.median(patch[:, :, 0].reshape(-1)[idx])), float(np.median(value[idx])))
                )
    summary = {}
    for name, pairs in buckets.items():
        if not pairs:
            summary[name] = {"n": 0}
            continue
        hues = [p[0] for p in pairs]
        values = [p[1] for p in pairs]
        summary[name] = {
            "n": len(pairs),
            "median_hue": float(np.median(hues)),
            "median_value": float(np.median(values)),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Visualize Bosch YOLO labels")
    parser.add_argument("--data-root", type=str, default="data/bosch")
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="results/label_viz")
    parser.add_argument("--crop-n", type=int, default=12, help="enlarged crops per off/yellow/tiny")
    parser.add_argument("--color-n", type=int, default=40, help="boxes per class for hue/value probe")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    written = 0
    for split in ("train", "test"):
        samples = pick_samples(data_root, split, max(1, args.n // 2), rng)
        for img_path in samples:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            boxes = load_boxes(data_root / "labels" / split / f"{img_path.stem}.txt")
            vis = draw(img.copy(), boxes)
            dest = out / f"{split}_{img_path.stem}.jpg"
            cv2.imwrite(str(dest), vis)
            written += 1

    print(f"Wrote {written} images → {out}")
    print(f"Classes: {YOLO_NAMES}")
    if args.crop_n > 0:
        counts = save_focus_crops(data_root, out, args.crop_n, rng)
        print(f"Crops: {counts}")
    if args.color_n > 0:
        summary = color_probe(data_root, args.color_n, rng)
        (out / "color_probe.json").write_text(json.dumps(summary, indent=2))
        print(f"Color probe: {summary}")
    if written == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
