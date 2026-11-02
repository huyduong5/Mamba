#!/usr/bin/env python3
"""Rewrite YOLO labels so class ids match Bosch-4 (A6 eval).

Usage:
  python scripts/harmonize_labels_to_bosch.py \\
      --dataset lisa --data-root data/lisa --output data/lisa_bosch4
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tinylight_mamba.data.class_map import (  # noqa: E402
    YOLO_NAMES,
    harmonize_to_bosch,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, required=True, choices=["lisa", "s2tld", "bosch"])
    ap.add_argument("--data-root", type=str, required=True)
    ap.add_argument("--output", type=str, required=True)
    args = ap.parse_args()

    src = Path(args.data_root)
    out = Path(args.output)
    if not src.exists():
        raise SystemExit(f"missing {src}")

    for split_dir in (src / "images").iterdir() if (src / "images").exists() else []:
        if not split_dir.is_dir():
            continue
        split = split_dir.name
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img in split_dir.glob("*"):
            if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            dst_img = out / "images" / split / img.name
            if not dst_img.exists():
                shutil.copy2(img, dst_img)
            lbl = src / "labels" / split / f"{img.stem}.txt"
            lines_out = []
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    if not line.strip():
                        continue
                    parts = line.split()
                    if len(parts) != 5:
                        continue
                    cid = harmonize_to_bosch(args.dataset, int(parts[0]))
                    if cid < 0:
                        continue
                    lines_out.append(f"{cid} {' '.join(parts[1:])}")
            (out / "labels" / split / f"{img.stem}.txt").write_text(
                ("\n".join(lines_out) + "\n") if lines_out else ""
            )

    names = "\n".join(f"  {i}: '{n}'" for i, n in enumerate(YOLO_NAMES))
    # Prefer val if present else first split
    splits = [d.name for d in (out / "images").iterdir() if d.is_dir()] if (out / "images").exists() else []
    train = "train" if "train" in splits else (splits[0] if splits else "train")
    val = "val" if "val" in splits else ("test" if "test" in splits else train)
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\n"
        f"train: images/{train}\n"
        f"val: images/{val}\n"
        f"nc: {len(YOLO_NAMES)}\n"
        f"names:\n{names}\n"
    )
    print(f"Harmonized {args.dataset} → Bosch-4 at {out}")


if __name__ == "__main__":
    main()
