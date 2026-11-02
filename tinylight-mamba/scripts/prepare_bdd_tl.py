#!/usr/bin/env python3
"""Filter BDD100K labels to traffic-light boxes and export YOLO format.

Expected:
  --images  path to BDD100K images (100k/train, 100k/val)
  --labels  path to BDD100K det_v2 JSON (or labels/det_20)

Outputs data/bdd_tl/{images,labels}/{train,val} + data.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tinylight_mamba.data.yolo_dataset import write_data_yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=str, required=True)
    ap.add_argument("--labels", type=str, required=True, help="det_train.json / folder")
    ap.add_argument("--output", type=str, default="data/bdd_tl")
    args = ap.parse_args()

    img_root = Path(args.images)
    lbl_path = Path(args.labels)
    out = Path(args.output)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    label_files = []
    if lbl_path.is_file():
        label_files = [lbl_path]
    else:
        label_files = list(lbl_path.glob("*.json"))

    if not label_files:
        raise SystemExit(f"No BDD JSON labels under {lbl_path}")

    n = 0
    for jf in label_files:
        data = json.loads(jf.read_text())
        # BDD det format: list of {name, labels:[{category, box2d}]}
        if isinstance(data, dict):
            data = data.get("frames") or data.get("images") or []
        split_guess = "train" if "train" in jf.name.lower() else "val"
        for item in data:
            name = item.get("name") or item.get("videoName")
            if not name:
                continue
            boxes = []
            for lab in item.get("labels", []) or []:
                cat = (lab.get("category") or "").lower()
                if "traffic light" not in cat and cat != "traffic light":
                    continue
                box = lab.get("box2d") or {}
                x1, y1 = float(box.get("x1", 0)), float(box.get("y1", 0))
                x2, y2 = float(box.get("x2", 0)), float(box.get("y2", 0))
                boxes.append((x1, y1, x2, y2))
            if not boxes:
                continue

            # find image
            candidates = list(img_root.rglob(Path(name).name))
            if not candidates:
                continue
            img_path = candidates[0]
            try:
                from PIL import Image
                with Image.open(img_path) as im:
                    W, H = im.size
            except Exception:
                W, H = 1280, 720

            split = split_guess
            if "val" in str(img_path).lower():
                split = "val"
            dst = out / "images" / split / img_path.name
            if not dst.exists():
                dst.write_bytes(img_path.read_bytes())
            lines = []
            for x1, y1, x2, y2 in boxes:
                xc = ((x1 + x2) / 2) / W
                yc = ((y1 + y2) / 2) / H
                bw = (x2 - x1) / W
                bh = (y2 - y1) / H
                lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            (out / "labels" / split / f"{img_path.stem}.txt").write_text(
                "\n".join(lines) + "\n"
            )
            n += 1

    write_data_yaml(out, ["traffic light"], "images/train", "images/val")
    print(f"Wrote {n} TL images → {out}")


if __name__ == "__main__":
    main()
