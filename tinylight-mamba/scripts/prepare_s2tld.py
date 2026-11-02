#!/usr/bin/env python3
"""Convert S2TLD VOC XML annotations → YOLO format.

Supports:
  s2tld_1080: JPEGImages/ + Annotations/
  s2tld_720:  normal_*/JPEGImages/ + normal_*/Annotations/ (or Images/)

Class SoT (aligned with Bosch-4):
  0=off, 1=green, 2=red, 3=yellow  (wait_on → yellow)

Usage:
  python scripts/prepare_s2tld.py \\
      --input /mnt/data8tb/huydq/datasets/raw/s2tld_720 \\
      --output data/s2tld --val-ratio 0.15
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tinylight_mamba.data.class_map import (  # noqa: E402
    S2TLD_YOLO_MAP,
    S2TLD_YOLO_NAMES,
    normalize_s2tld,
)


def _find_image(ann_path: Path, stem: str, img_dirs: list) -> Path | None:
    for d in img_dirs:
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
            # filename in XML may contain spaces/colons
            candidates = [
                d / f"{stem}{ext}",
                d / f"{ann_path.stem}{ext}",
            ]
            for c in candidates:
                if c.exists():
                    return c
    # fuzzy: any file starting with stem prefix
    for d in img_dirs:
        if not d.exists():
            continue
        for p in d.iterdir():
            if p.stem == stem or p.stem == ann_path.stem:
                return p
    return None


def _collect_pairs(input_dir: Path):
    """Yield (xml_path, image_path) pairs."""
    xmls = list(input_dir.rglob("*.xml"))
    pairs = []
    for xml_path in xmls:
        # sibling image dirs relative to Annotations
        parent = xml_path.parent
        img_dirs = []
        if parent.name.lower() in ("annotations", "annotation"):
            base = parent.parent
            for name in ("JPEGImages", "jpegimages", "Images", "images", "img"):
                img_dirs.append(base / name)
        else:
            img_dirs.append(parent)
            img_dirs.append(parent.parent / "JPEGImages")

        try:
            tree = ET.parse(xml_path)
            filename = (tree.findtext("filename") or "").strip()
        except ET.ParseError:
            continue
        stem = Path(filename).stem if filename else xml_path.stem
        # S2TLD 1080 filenames use ":" which may be "_" on disk
        alt_stem = stem.replace(":", "_").replace(" ", "_")
        img = _find_image(xml_path, stem, img_dirs) or _find_image(xml_path, alt_stem, img_dirs)
        if img is None and filename:
            # search by filename leaf under input
            leaf = Path(filename).name
            alt_leaf = leaf.replace(":", "_")
            for cand in input_dir.rglob(leaf):
                if cand.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    img = cand
                    break
            if img is None:
                for cand in input_dir.rglob(alt_leaf):
                    if cand.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                        img = cand
                        break
        if img is not None:
            pairs.append((xml_path, img))
    return pairs


def _boxes_from_xml(xml_path: Path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    w = int(float(size.findtext("width") or 0))
    h = int(float(size.findtext("height") or 0))
    lines = []
    dropped = 0
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        cid = normalize_s2tld(name)
        if cid < 0:
            dropped += 1
            continue
        bb = obj.find("bndbox")
        if bb is None:
            continue
        x1 = float(bb.findtext("xmin") or 0)
        y1 = float(bb.findtext("ymin") or 0)
        x2 = float(bb.findtext("xmax") or 0)
        y2 = float(bb.findtext("ymax") or 0)
        if w <= 0 or h <= 0 or x2 <= x1 or y2 <= y1:
            continue
        xc = ((x1 + x2) / 2) / w
        yc = ((y1 + y2) / 2) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        xc = max(0.0, min(1.0, xc))
        yc = max(0.0, min(1.0, yc))
        bw = max(0.0, min(1.0, bw))
        bh = max(0.0, min(1.0, bh))
        if bw < 0.001 or bh < 0.001:
            continue
        lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return lines, dropped, w, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, required=True)
    ap.add_argument("--output", type=str, default="data/s2tld")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = Path(args.input)
    out = Path(args.output)
    if not src.exists():
        raise SystemExit(f"Input not found: {src}")

    pairs = _collect_pairs(src)
    if not pairs:
        raise SystemExit(f"No XML/image pairs under {src}")

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    n_val = max(1, int(len(pairs) * args.val_ratio))
    val_indices = set(range(n_val))

    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    dropped_total = 0
    n_train = n_val_done = 0
    for i, (xml_path, img_path) in enumerate(pairs):
        split = "val" if i in val_indices else "train"
        lines, dropped, _, _ = _boxes_from_xml(xml_path)
        dropped_total += dropped
        stem = f"{xml_path.stem}"
        # uniquify across nested dirs
        rel = xml_path.relative_to(src)
        stem = "_".join(rel.with_suffix("").parts[-3:])
        stem = stem.replace(" ", "_").replace(":", "_")
        dst_img = out / "images" / split / f"{stem}{img_path.suffix.lower()}"
        dst_lbl = out / "labels" / split / f"{stem}.txt"
        if not dst_img.exists():
            shutil.copy2(img_path, dst_img)
        dst_lbl.write_text(("\n".join(lines) + "\n") if lines else "")
        if split == "train":
            n_train += 1
        else:
            n_val_done += 1

    names_lines = "\n".join(f"  {i}: '{n}'" for i, n in enumerate(S2TLD_YOLO_NAMES))
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: {len(S2TLD_YOLO_NAMES)}\n"
        f"names:\n{names_lines}\n"
    )
    print(f"Done → {out}")
    print(f"  train={n_train} val={n_val_done} pairs={len(pairs)} dropped_unknown={dropped_total}")
    print(f"  map={S2TLD_YOLO_MAP}")


if __name__ == "__main__":
    main()
