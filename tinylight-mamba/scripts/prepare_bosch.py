#!/usr/bin/env python3
"""Convert BSTLD DatasetNinja format → YOLO format for Ultralytics YOLO26.

DatasetNinja format (from datasetninja.com):
  meta.json                       — global metadata (classes, tags)
  train/img/{stem}.png            — 5093 training images (1280×720)
  train/ann/{stem}.png.json       — annotations per image
  train/meta/{stem}.png.json      — metadata per image (sequence tags)
  test/img/{stem}.png             — test images
  test/ann/{stem}.png.json        — test annotations
  test/meta/{stem}.png.json       — test metadata

Annotation JSON format:
{
    "tags": [{"name": "2015-10-05-11-26-32_bag", ...}],
    "size": {"height": 720, "width": 1280},
    "objects": [
        {
            "classTitle": "red",
            "geometryType": "rectangle",
            "points": {"exterior": [[517, 288], [523, 302]], "interior": []}
        }
    ]
}

Output YOLO format:
  data/bosch/images/train/*.png      — symlinked/copied images
  data/bosch/labels/train/*.txt      — YOLO labels (class xc yc w h)
  data/bosch/data.yaml               — Ultralytics dataset config
  data/bosch/sequence_splits.json    — sequence info for leakage check

Usage:
  python scripts/prepare_bosch.py \
      --input bstld-DatasetNinja \
      --output data/bosch
"""

import argparse
import json
import shutil
import sys
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tinylight_mamba.data.class_map import (  # noqa: E402
    DATASETNINJA_MAP,
    YOLO_NAMES,
)

CLASS_MAP = DATASETNINJA_MAP
DEFAULT_WIDTH, DEFAULT_HEIGHT = 1280, 720

# Official BSTLD test set is one consecutive drive (8334 frames @ ~15fps) with
# images under rgb/test/ — no bag folder in the original release. DatasetNinja
# also ships empty test ann/meta tags. Use this synthetic id so leakage checks
# are meaningful (train bags ∩ bstld_test = ∅ by official split).
BSTLD_TEST_SEQUENCE = "bstld_test"


def _sequence_from_tags(tags) -> str:
    if not tags:
        return "unknown"
    first = tags[0]
    if isinstance(first, dict):
        return first.get("name") or "unknown"
    return str(first) if first else "unknown"


def resolve_sequence_id(ann_data: dict, meta_path: Path, split: str = "train") -> str:
    """Prefer ann.tags; if empty, fall back to meta/{stem}.png.json tags.

    For the test split, DatasetNinja has no bag tags; assign BSTLD_TEST_SEQUENCE
    (official consecutive test drive) instead of leaving 'unknown'.
    """
    seq_id = _sequence_from_tags(ann_data.get("tags") or [])
    if seq_id != "unknown":
        return seq_id
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
        except (json.JSONDecodeError, OSError):
            meta = None
        if isinstance(meta, dict):
            seq_id = _sequence_from_tags(meta.get("tags") or [])
            if seq_id != "unknown":
                return seq_id
    if split == "test":
        return BSTLD_TEST_SEQUENCE
    return "unknown"


def convert_split(input_dir, output_dir, split):
    input_split = input_dir / split
    img_dir = input_split / "img"
    ann_dir = input_split / "ann"
    meta_dir = input_split / "meta"

    out_img_dir = output_dir / "images" / split
    out_lbl_dir = output_dir / "labels" / split
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    if not img_dir.exists():
        print(f"  [SKIP] {img_dir} not found")
        return 0, 0, 0, defaultdict(set), {"unknown": 0, "tagged": 0}

    ann_files = sorted(ann_dir.glob("*.png.json"))
    img_files = {f.stem.replace(".png", ""): f for f in sorted(img_dir.glob("*.png"))}

    converted, skipped, empty = 0, 0, 0
    sequences = defaultdict(set)
    tag_stats = {"unknown": 0, "tagged": 0}

    for ann_path in ann_files:
        stem = ann_path.name.replace(".png.json", "")
        img_path = img_files.get(stem)
        if img_path is None:
            skipped += 1
            continue

        try:
            with open(ann_path) as f:
                data = json.load(f)
        except (json.JSONDecodeError, Exception):
            skipped += 1
            continue

        meta_path = meta_dir / f"{stem}.png.json"
        seq_id = resolve_sequence_id(data, meta_path, split=split)
        if seq_id == "unknown":
            tag_stats["unknown"] += 1
        else:
            tag_stats["tagged"] += 1

        sequences[split].add(seq_id)

        size = data.get("size") or {}
        img_w = int(size.get("width") or DEFAULT_WIDTH)
        img_h = int(size.get("height") or DEFAULT_HEIGHT)

        objects = data.get("objects", [])
        if not objects:
            empty += 1
            lbl_out = out_lbl_dir / f"{stem}.txt"
            lbl_out.write_text("")
            dst = out_img_dir / f"{stem}.png"
            if not dst.exists():
                shutil.copy2(img_path, dst)
            converted += 1
            continue

        lines = []
        for obj in objects:
            class_title = obj.get("classTitle", "off")
            if class_title not in CLASS_MAP:
                continue

            cls_id = CLASS_MAP[class_title]
            points = obj.get("points", {}).get("exterior", [])
            if len(points) != 2:
                continue

            (x1, y1), (x2, y2) = points
            x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)

            if x1 >= x2 or y1 >= y2:
                if x1 > x2:
                    x1, x2 = x2, x1
                if y1 > y2:
                    y1, y2 = y2, y1

            x_center = ((x1 + x2) / 2) / img_w
            y_center = ((y1 + y2) / 2) / img_h
            width = (x2 - x1) / img_w
            height = (y2 - y1) / img_h

            x_center = max(0.0, min(1.0, x_center))
            y_center = max(0.0, min(1.0, y_center))
            width = max(0.0, min(1.0, width))
            height = max(0.0, min(1.0, height))

            if width < 0.001 or height < 0.001:
                continue

            lines.append(
                f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
            )

        if not lines:
            lines = [""]

        lbl_out = out_lbl_dir / f"{stem}.txt"
        lbl_out.write_text("\n".join(lines) + "\n")
        dst = out_img_dir / f"{stem}.png"
        if not dst.exists():
            shutil.copy2(img_path, dst)
        converted += 1

    return converted, skipped, empty, sequences, tag_stats


def verify_integrity(output_dir):
    errors = []
    for split in ["train", "test"]:
        img_dir = output_dir / "images" / split
        lbl_dir = output_dir / "labels" / split
        if not img_dir.exists():
            errors.append(f"Missing: images/{split}")
            continue

        img_files = sorted(img_dir.glob("*.png"))
        lbl_files = sorted(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []

        img_stems = {f.stem for f in img_files}
        lbl_stems = {f.stem for f in lbl_files}

        missing_labels = img_stems - lbl_stems
        extra_labels = lbl_stems - img_stems

        if missing_labels:
            errors.append(f"images/{split}: {len(missing_labels)} images missing labels")
        if extra_labels:
            errors.append(f"labels/{split}: {len(extra_labels)} labels without images")

    return errors


def main():
    parser = argparse.ArgumentParser(
        description="Convert BSTLD DatasetNinja → YOLO format"
    )
    parser.add_argument("--input", type=str, default="bstld-DatasetNinja",
                        help="Path to DatasetNinja directory")
    parser.add_argument("--output", type=str, default="data/bosch",
                        help="Output directory for YOLO format")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)

    if not input_dir.exists():
        print(f"ERROR: Input directory not found: {input_dir}")
        print("Expected: bstld-DatasetNinja/ with train/ and test/ subdirs")
        sys.exit(1)

    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir}")
    print(f"Default size fallback: {DEFAULT_WIDTH}×{DEFAULT_HEIGHT}")
    print(f"Classes: {YOLO_NAMES} → {[CLASS_MAP[n] for n in YOLO_NAMES]}")
    print()

    all_sequences = {}
    all_tag_stats = {}
    total_imgs = 0

    for split in ["train", "test"]:
        print(f"[{split}]")
        converted, skipped, empty, sequences, tag_stats = convert_split(
            input_dir, output_dir, split
        )
        all_tag_stats[split] = tag_stats

        for s, seqs in sequences.items():
            if s not in all_sequences:
                all_sequences[s] = set()
            all_sequences[s].update(seqs)

        print(f"  Converted: {converted} images")
        print(f"  Empty (no objects): {empty}")
        print(f"  Skipped (error/no img): {skipped}")
        print(f"  Sequences: {len(sequences.get(split, set()))}")
        print(f"  Tagged / unknown: {tag_stats['tagged']} / {tag_stats['unknown']}")
        total_imgs += converted

    train_seqs = all_sequences.get("train", set())
    test_seqs = all_sequences.get("test", set())
    overlap = train_seqs & test_seqs
    # "unknown" alone does not prove leakage; ignore unknown∩unknown
    real_overlap = {s for s in overlap if s != "unknown"}

    test_only_unknown = test_seqs <= {"unknown"}
    used_synthetic_test = BSTLD_TEST_SEQUENCE in test_seqs
    sequence_info = {
        "train_sequences": sorted(train_seqs),
        "test_sequences": sorted(test_seqs),
        "train_count": len(train_seqs),
        "test_count": len(test_seqs),
        "has_leakage": len(real_overlap) > 0,
        "overlap_sequences": sorted(real_overlap) if real_overlap else [],
        "tag_coverage": all_tag_stats,
        "test_sequences_unresolved": test_only_unknown,
        "test_sequence_synthetic": used_synthetic_test,
        "note": (
            "DatasetNinja test ann/meta bag tags are empty; assigned synthetic sequence "
            f"'{BSTLD_TEST_SEQUENCE}' for the official consecutive BSTLD test drive "
            "(rgb/test/, 8334 frames). Train bag tags come from ann.tags."
            if used_synthetic_test
            else (
                "Test sequences unresolved (all unknown)."
                if test_only_unknown
                else "Test sequence tags resolved via ann or meta fallback."
            )
        ),
    }

    seq_path = output_dir / "sequence_splits.json"
    seq_path.write_text(json.dumps(sequence_info, indent=2))
    print(f"\nSequence info → {seq_path}")
    print(f"Train seqs: {len(train_seqs)}, Test seqs: {len(test_seqs)}")

    if real_overlap:
        print(f" LEAKAGE DETECTED! Overlapping: {list(real_overlap)}")
    elif test_only_unknown:
        print(" NO REAL SEQUENCE LEAKAGE CHECK — test tags unresolved (all unknown)")
    else:
        print(" NO LEAKAGE — train/test sequences are disjoint")
        if used_synthetic_test:
            print(f"  (test sequence id = '{BSTLD_TEST_SEQUENCE}' — official consecutive test set)")

    integrity_errors = verify_integrity(output_dir)
    if integrity_errors:
        print("\n INTEGRITY ERRORS:")
        for e in integrity_errors:
            print(f"   - {e}")
    else:
        print(" Integrity check PASSED")

    # Write data.yaml with quoted class names (`off` must not become YAML false).
    yaml_path = output_dir / "data.yaml"
    names_lines = "\n".join(f"  {i}: '{n}'" for i, n in enumerate(YOLO_NAMES))
    yaml_path.write_text(
        f"path: {output_dir.resolve()}\n"
        f"train: images/train\n"
        f"val: images/test\n"
        f"nc: {len(YOLO_NAMES)}\n"
        f"names:\n{names_lines}\n"
    )
    print(f"\nData YAML → {yaml_path}")

    n_train = len(list((output_dir / "images" / "train").glob("*.png")))
    n_test = len(list((output_dir / "images" / "test").glob("*.png")))
    n_train_lbl = len(list((output_dir / "labels" / "train").glob("*.txt")))
    n_test_lbl = len(list((output_dir / "labels" / "test").glob("*.txt")))

    print(f"\nDone!")
    print(f"  Train: {n_train} images, {n_train_lbl} labels")
    print(f"  Test:  {n_test} images, {n_test_lbl} labels")
    print(f"  Ready for: python -m tinylight_mamba.train "
          f"--config configs/model/b0_yolo26.yaml")


if __name__ == "__main__":
    main()
