#!/usr/bin/env python3
"""Generic YOLO label audit. Exit 0 = PASS.

Usage:
  python scripts/audit_yolo_labels.py --data-root data/lisa --out results/label_audit_lisa.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

COORD_TOL = 1e-5


def _parse_line(line: str) -> Optional[Tuple[int, float, float, float, float]]:
    parts = line.strip().split()
    if len(parts) != 5:
        return None
    try:
        return int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
    except ValueError:
        return None


def _names_from_yaml(data: dict) -> Dict[int, str]:
    names = data.get("names")
    if isinstance(names, dict):
        return {int(k): str(v) if v is not False else "off" for k, v in names.items()}
    if isinstance(names, list):
        return {i: (str(n) if n is not False else "off") for i, n in enumerate(names)}
    return {}


def _find_splits(data_root: Path) -> List[str]:
    img = data_root / "images"
    if not img.exists():
        return []
    splits = sorted(d.name for d in img.iterdir() if d.is_dir())
    return splits or []


def audit_split(data_root: Path, split: str, nc: int) -> Dict[str, Any]:
    img_dir = data_root / "images" / split
    lbl_dir = data_root / "labels" / split
    imgs = {p.stem: p for p in img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}}
    lbls = {p.stem: p for p in lbl_dir.glob("*.txt")} if lbl_dir.exists() else {}

    hist: Counter = Counter()
    extras = {
        "empty_labels": 0,
        "bad_lines": 0,
        "out_of_range": 0,
        "bad_class": 0,
        "boxes": 0,
    }
    for stem, lbl_path in lbls.items():
        lines = [ln for ln in lbl_path.read_text().splitlines() if ln.strip()]
        if not lines:
            extras["empty_labels"] += 1
            continue
        for line in lines:
            parsed = _parse_line(line)
            if parsed is None:
                extras["bad_lines"] += 1
                continue
            cid, xc, yc, w, h = parsed
            if cid < 0 or cid >= nc:
                extras["bad_class"] += 1
                continue
            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0):
                extras["out_of_range"] += 1
            hist[cid] += 1
            extras["boxes"] += 1

    return {
        "n_images": len(imgs),
        "n_labels": len(lbls),
        "missing_labels": len(set(imgs) - set(lbls)),
        "extra_labels": len(set(lbls) - set(imgs)),
        "hist_by_id": {str(k): v for k, v in sorted(hist.items())},
        "extras": extras,
        "ok": (
            len(set(imgs) - set(lbls)) == 0
            and len(set(lbls) - set(imgs)) == 0
            and extras["bad_class"] == 0
            and extras["out_of_range"] == 0
            and extras["bad_lines"] == 0
        ),
    }


def spot_check_boxes(data_root: Path, split: str, n: int, seed: int) -> Dict[str, Any]:
    if cv2 is None:
        return {"checked": 0, "ok": True, "note": "cv2 missing — skipped"}
    img_dir = data_root / "images" / split
    lbl_dir = data_root / "labels" / split
    pairs = []
    for lbl in lbl_dir.glob("*.txt"):
        for ext in (".jpg", ".jpeg", ".png", ".bmp"):
            img = img_dir / f"{lbl.stem}{ext}"
            if img.exists():
                pairs.append((img, lbl))
                break
    rng = random.Random(seed)
    sample = pairs if len(pairs) <= n else rng.sample(pairs, n)
    mism = 0
    for img_path, lbl_path in sample:
        im = cv2.imread(str(img_path))
        if im is None:
            mism += 1
            continue
        H, W = im.shape[:2]
        for line in lbl_path.read_text().splitlines():
            if not line.strip():
                continue
            parsed = _parse_line(line)
            if parsed is None:
                mism += 1
                break
            _, xc, yc, w, h = parsed
            # pixel box must be inside image with small slack
            x1 = (xc - w / 2) * W
            y1 = (yc - h / 2) * H
            x2 = (xc + w / 2) * W
            y2 = (yc + h / 2) * H
            if x2 <= x1 + 0.5 or y2 <= y1 + 0.5:
                mism += 1
                break
            if x1 < -1 or y1 < -1 or x2 > W + 1 or y2 > H + 1:
                mism += 1
                break
    return {"checked": len(sample), "mismatches": mism, "ok": mism == 0}


def run_audit(data_root: Path, expected_nc: Optional[int] = None, expected_names: Optional[List[str]] = None,
              spot_n: int = 30, seed: int = 0) -> Dict[str, Any]:
    yaml_path = data_root / "data.yaml"
    report: Dict[str, Any] = {
        "data_root": str(data_root.resolve()),
        "pass": True,
        "failures": [],
    }
    if not yaml_path.exists():
        report["pass"] = False
        report["failures"].append("missing_data_yaml")
        return report

    with open(yaml_path) as f:
        data = yaml.safe_load(f) or {}
    names = _names_from_yaml(data)
    nc = int(data.get("nc") or len(names))
    report["data_yaml"] = {"nc": nc, "names": names}

    if expected_nc is not None and nc != expected_nc:
        report["pass"] = False
        report["failures"].append("nc_mismatch")
    if expected_names is not None:
        got = [names[i] for i in range(len(expected_names))]
        if got != expected_names:
            report["pass"] = False
            report["failures"].append("names_mismatch")
            report["expected_names"] = expected_names

    splits = _find_splits(data_root)
    report["splits"] = {}
    for split in splits:
        srep = audit_split(data_root, split, nc)
        srep["spot_check"] = spot_check_boxes(data_root, split, spot_n, seed)
        report["splits"][split] = srep
        if not srep["ok"] or not srep["spot_check"]["ok"]:
            report["pass"] = False
            report["failures"].append(f"{split}_integrity")

    if not splits:
        report["pass"] = False
        report["failures"].append("no_splits")

    total_images = sum(s.get("n_images", 0) for s in report["splits"].values())
    total_boxes = sum(s.get("extras", {}).get("boxes", 0) for s in report["splits"].values())
    if total_images == 0:
        report["pass"] = False
        report["failures"].append("no_images")
    if total_boxes == 0:
        report["pass"] = False
        report["failures"].append("no_boxes")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, required=True)
    ap.add_argument("--out", type=str, default="results/label_audit.json")
    ap.add_argument("--expected-nc", type=int, default=None)
    ap.add_argument("--expected-names", type=str, default=None, help="comma-separated")
    ap.add_argument("--spot-n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    names = [s.strip() for s in args.expected_names.split(",")] if args.expected_names else None
    root = Path(args.data_root)
    if not root.exists():
        print(f"FAIL: missing {root}")
        sys.exit(2)
    report = run_audit(root, expected_nc=args.expected_nc, expected_names=names,
                       spot_n=args.spot_n, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    status = "PASS" if report["pass"] else "FAIL"
    print(f"[{status}] → {out}")
    if report["failures"]:
        print("failures:", report["failures"])
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
