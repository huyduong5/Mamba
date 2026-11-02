#!/usr/bin/env python3
"""Draw random YOLO boxes for visual QA."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import yaml

COLORS = [
    (160, 160, 160),
    (60, 180, 60),
    (40, 40, 220),
    (0, 220, 220),
    (200, 100, 0),
    (180, 0, 180),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/label_viz")
    args = ap.parse_args()

    root = Path(args.data_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = {}
    yp = root / "data.yaml"
    if yp.exists():
        data = yaml.safe_load(yp.read_text()) or {}
        n = data.get("names")
        if isinstance(n, list):
            names = {i: str(x) for i, x in enumerate(n)}
        elif isinstance(n, dict):
            names = {int(k): str(v) for k, v in n.items()}

    rng = random.Random(args.seed)
    written = 0
    for split_dir in sorted((root / "images").iterdir() if (root / "images").exists() else []):
        if not split_dir.is_dir():
            continue
        imgs = list(split_dir.glob("*"))
        imgs = [p for p in imgs if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if not imgs:
            continue
        sample = imgs if len(imgs) <= args.n // 2 else rng.sample(imgs, max(1, args.n // 2))
        for img_path in sample:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            H, W = img.shape[:2]
            lbl = root / "labels" / split_dir.name / f"{img_path.stem}.txt"
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    if not line.strip():
                        continue
                    parts = line.split()
                    if len(parts) != 5:
                        continue
                    cid = int(parts[0])
                    xc, yc, w, h = map(float, parts[1:])
                    x1 = int((xc - w / 2) * W)
                    y1 = int((yc - h / 2) * H)
                    x2 = int((xc + w / 2) * W)
                    y2 = int((yc + h / 2) * H)
                    color = COLORS[cid % len(COLORS)]
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(img, names.get(cid, str(cid)), (x1, max(12, y1 - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            dest = out / f"{split_dir.name}_{img_path.stem}.jpg"
            cv2.imwrite(str(dest), img)
            written += 1
    print(f"Wrote {written} → {out}")


if __name__ == "__main__":
    main()
