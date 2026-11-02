#!/usr/bin/env python3
"""Convert LISA Traffic Light Dataset annotations to YOLO format (nc=3 SoT).

SoT matches Roboflow Universe export: go / stop / warning.
Directional CSV tags (goLeft, stopLeft, warningLeft, goForward) fold into
the 3-class map via LISA_CSV_TO_ROBOFLOW.

Expected input layout (after download/unzip):
  <input>/
    dayTrain/ / daySequence*/ / nightTrain/ ...  (original LISA)
    OR Roboflow YOLO already with data.yaml (skip prepare; audit only)

Outputs:
  data/lisa/images/{train,val}/
  data/lisa/labels/{train,val}/
  data/lisa/data.yaml
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tinylight_mamba.data.class_map import LISA_CSV_TO_ROBOFLOW, LISA_YOLO_NAMES  # noqa: E402
from tinylight_mamba.data.yolo_dataset import write_data_yaml  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, required=True, help="LISA root or CSV path")
    ap.add_argument("--output", type=str, default="data/lisa")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-images", type=int, default=0, help="Cap images (0=all)")
    args = ap.parse_args()

    src = Path(args.input)
    out = Path(args.output)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    csv_files = list(src.rglob("*BOX*.csv")) if src.is_dir() else [src]
    if not csv_files:
        csv_files = list(src.rglob("*.csv")) if src.is_dir() else [src]
    if not csv_files:
        raise SystemExit(
            f"No CSV annotations found under {src}. "
            "Place LISA frameAnnotationsBOX CSVs there, then re-run."
        )

    by_image = defaultdict(list)
    for csv_path in csv_files:
        with open(csv_path, newline="") as f:
            sample = f.read(4096)
            f.seek(0)
            dialect = csv.Sniffer().sniff(sample, delimiters=";,\t")
            reader = csv.DictReader(f, dialect=dialect)
            for row in reader:
                img = row.get("Filename") or row.get("filename") or row.get("frame")
                if not img:
                    continue
                label = (row.get("Annotation tag") or row.get("label") or "stop").strip()
                cls = LISA_CSV_TO_ROBOFLOW.get(label)
                if cls is None:
                    continue
                try:
                    x1 = float(row.get("Upper left corner X") or row.get("x1") or 0)
                    y1 = float(row.get("Upper left corner Y") or row.get("y1") or 0)
                    x2 = float(row.get("Lower right corner X") or row.get("x2") or 0)
                    y2 = float(row.get("Lower right corner Y") or row.get("y2") or 0)
                except ValueError:
                    continue
                by_image[img].append((cls, x1, y1, x2, y2))

    images = sorted(by_image.keys())
    rng = random.Random(args.seed)
    rng.shuffle(images)
    if args.max_images > 0:
        images = images[: args.max_images]
    n_val = max(1, int(len(images) * args.val_ratio)) if images else 0
    val_set = set(images[:n_val])

    written = 0
    for img_name in images:
        split = "val" if img_name in val_set else "train"
        candidates = list(src.rglob(Path(img_name).name)) if src.is_dir() else []
        if not candidates:
            # LISA CSV paths often include clip prefix — fuzzy stem match
            stem = Path(img_name).stem
            candidates = list(src.rglob(f"{stem}.jpg")) + list(src.rglob(f"{stem}.png"))
        if not candidates:
            continue
        img_path = candidates[0]
        try:
            from PIL import Image
            with Image.open(img_path) as im:
                W, H = im.size
        except Exception:
            W, H = 1280, 960

        stem = img_path.stem
        dst_img = out / "images" / split / img_path.name
        if not dst_img.exists():
            dst_img.write_bytes(img_path.read_bytes())

        lines = []
        for cls, x1, y1, x2, y2 in by_image[img_name]:
            xc = ((x1 + x2) / 2) / W
            yc = ((y1 + y2) / 2) / H
            bw = (x2 - x1) / W
            bh = (y2 - y1) / H
            xc = max(0.0, min(1.0, xc))
            yc = max(0.0, min(1.0, yc))
            bw = max(0.0, min(1.0, bw))
            bh = max(0.0, min(1.0, bh))
            if bw < 1e-4 or bh < 1e-4:
                continue
            lines.append(f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        (out / "labels" / split / f"{stem}.txt").write_text(
            ("\n".join(lines) + "\n") if lines else ""
        )
        written += 1

    write_data_yaml(out, list(LISA_YOLO_NAMES), train_rel="images/train", val_rel="images/val")
    print(f"Wrote {written} images → {out} (nc={len(LISA_YOLO_NAMES)} {LISA_YOLO_NAMES})")
    if written == 0:
        print("WARNING: 0 images written — check LISA paths/CSV schema.")


if __name__ == "__main__":
    main()
