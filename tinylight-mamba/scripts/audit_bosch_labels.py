#!/usr/bin/env python3
"""Audit DatasetNinja ↔ YOLO Bosch labels. Exit 0 = PASS, nonzero = FAIL.

Usage:
  python scripts/audit_bosch_labels.py \
      --source ../bstld-DatasetNinja \
      --data-root data/bosch \
      --out results/label_audit_bosch.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tinylight_mamba.data.class_map import (  # noqa: E402
    DATASETNINJA_MAP,
    ID_TO_NAME,
    YOLO_NAMES,
    assert_yolo_contract,
)

DEFAULT_W, DEFAULT_H = 1280, 720
COORD_TOL = 1e-5


def _stem_from_ann(path: Path) -> str:
    return path.name.replace(".png.json", "")


def _parse_yolo_line(line: str) -> Optional[Tuple[int, float, float, float, float]]:
    parts = line.strip().split()
    if len(parts) != 5:
        return None
    try:
        return int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
    except ValueError:
        return None


def json_box_to_yolo(
    exterior: List[List[float]], width: int, height: int
) -> Optional[Tuple[float, float, float, float]]:
    if len(exterior) != 2:
        return None
    (x1, y1), (x2, y2) = exterior
    x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    if x1 >= x2 or y1 >= y2:
        return None
    xc = ((x1 + x2) / 2) / width
    yc = ((y1 + y2) / 2) / height
    w = (x2 - x1) / width
    h = (y2 - y1) / height
    xc = max(0.0, min(1.0, xc))
    yc = max(0.0, min(1.0, yc))
    w = max(0.0, min(1.0, w))
    h = max(0.0, min(1.0, h))
    if w < 0.001 or h < 0.001:
        return None
    return xc, yc, w, h


def histogram_source(source_dir: Path, split: str) -> Counter:
    counts: Counter = Counter()
    ann_dir = source_dir / split / "ann"
    if not ann_dir.exists():
        return counts
    for ann_path in ann_dir.glob("*.png.json"):
        data = json.loads(ann_path.read_text())
        for obj in data.get("objects") or []:
            title = obj.get("classTitle", "")
            if title in DATASETNINJA_MAP:
                counts[title] += 1
            else:
                counts[f"__unknown__:{title}"] += 1
    return counts


def histogram_yolo(data_root: Path, split: str) -> Tuple[Counter, Dict[str, int]]:
    counts: Counter = Counter()
    extras = {"empty_labels": 0, "bad_lines": 0, "out_of_range": 0, "bad_class": 0, "boxes": 0}
    lbl_dir = data_root / "labels" / split
    if not lbl_dir.exists():
        return counts, extras
    for lbl_path in lbl_dir.glob("*.txt"):
        lines = [ln for ln in lbl_path.read_text().splitlines() if ln.strip()]
        if not lines:
            extras["empty_labels"] += 1
            continue
        for line in lines:
            parsed = _parse_yolo_line(line)
            if parsed is None:
                extras["bad_lines"] += 1
                continue
            cid, xc, yc, w, h = parsed
            if cid not in ID_TO_NAME:
                extras["bad_class"] += 1
                continue
            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0):
                extras["out_of_range"] += 1
            counts[ID_TO_NAME[cid]] += 1
            extras["boxes"] += 1
    return counts, extras


def pairing_check(data_root: Path, split: str) -> Dict[str, int]:
    img_dir = data_root / "images" / split
    lbl_dir = data_root / "labels" / split
    imgs = {p.stem for p in img_dir.glob("*.png")} if img_dir.exists() else set()
    lbls = {p.stem for p in lbl_dir.glob("*.txt")} if lbl_dir.exists() else set()
    return {
        "n_images": len(imgs),
        "n_labels": len(lbls),
        "missing_labels": len(imgs - lbls),
        "extra_labels": len(lbls - imgs),
    }


def _image_size(path: Path) -> Optional[Tuple[int, int]]:
    """Return (width, height) from a PNG or JPEG header."""
    try:
        with path.open("rb") as handle:
            head = handle.read(64 * 1024)
    except OSError:
        return None
    if head.startswith(b"\x89PNG\r\n\x1a\n") and len(head) >= 24 and head[12:16] == b"IHDR":
        width, height = struct.unpack(">II", head[16:24])
        return int(width), int(height)
    if not head.startswith(b"\xff\xd8"):
        return None
    i = 2
    while i + 9 < len(head):
        if head[i] != 0xFF:
            i += 1
            continue
        marker = head[i + 1]
        if marker in (0xC0, 0xC1, 0xC2):
            height, width = struct.unpack(">HH", head[i + 5 : i + 9])
            return int(width), int(height)
        if marker == 0xD8:
            i += 2
            continue
        if i + 4 > len(head):
            break
        seg_len = struct.unpack(">H", head[i + 2 : i + 4])[0]
        i += 2 + seg_len
    return None


def _find_image(img_dir: Path, stem: str) -> Optional[Path]:
    for ext in (".png", ".jpg", ".jpeg"):
        candidate = img_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def _yolo_boxes(lbl_path: Path) -> Tuple[List[Tuple[int, float, float, float, float]], int]:
    boxes: List[Tuple[int, float, float, float, float]] = []
    duplicate_lines = 0
    if not lbl_path.exists():
        return boxes, duplicate_lines
    seen = Counter()
    for line in lbl_path.read_text().splitlines():
        if not line.strip():
            continue
        parsed = _parse_yolo_line(line)
        if parsed is None:
            continue
        key = (parsed[0], round(parsed[1], 6), round(parsed[2], 6), round(parsed[3], 6), round(parsed[4], 6))
        seen[key] += 1
        boxes.append(parsed)
    duplicate_lines = sum(count - 1 for count in seen.values() if count > 1)
    return boxes, duplicate_lines


def _expected_boxes(
    data: Dict[str, Any],
) -> Tuple[List[Tuple[int, float, float, float, float]], int, int]:
    """YOLO boxes that prepare keeps, plus counts dropped for size or geometry."""
    size = data.get("size") or {}
    width = int(size.get("width") or DEFAULT_W)
    height = int(size.get("height") or DEFAULT_H)
    expected: List[Tuple[int, float, float, float, float]] = []
    dropped_small = 0
    dropped_geom = 0
    for obj in data.get("objects") or []:
        title = obj.get("classTitle", "")
        if title not in DATASETNINJA_MAP:
            continue
        exterior = obj.get("points", {}).get("exterior", [])
        if len(exterior) != 2:
            dropped_geom += 1
            continue
        (x1, y1), (x2, y2) = exterior
        x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1
        if x1 >= x2 or y1 >= y2:
            dropped_geom += 1
            continue
        box_w = (x2 - x1) / width
        box_h = (y2 - y1) / height
        if box_w < 0.001 or box_h < 0.001:
            dropped_small += 1
            continue
        box = json_box_to_yolo(exterior, width, height)
        if box is None:
            dropped_geom += 1
            continue
        expected.append((DATASETNINJA_MAP[title],) + box)
    return expected, dropped_small, dropped_geom


def _match_boxes(
    expected: List[Tuple[int, float, float, float, float]],
    actual: List[Tuple[int, float, float, float, float]],
) -> Tuple[int, int, int, float]:
    """Return class_miss, coord_miss, unmatched_actual, max_abs_err."""
    used = [False] * len(actual)
    class_miss = 0
    coord_miss = 0
    max_err = 0.0
    for exp in expected:
        best_i = None
        best_err = 1e9
        for i, act in enumerate(actual):
            if used[i] or act[0] != exp[0]:
                continue
            err = max(abs(exp[k] - act[k]) for k in range(1, 5))
            if err < best_err:
                best_err = err
                best_i = i
        if best_i is None:
            class_miss += 1
            continue
        used[best_i] = True
        max_err = max(max_err, best_err)
        if best_err >= COORD_TOL:
            coord_miss += 1
    unmatched_actual = sum(1 for flag in used if not flag)
    return class_miss, coord_miss, unmatched_actual, max_err


def full_box_compare(source_dir: Path, data_root: Path, split: str) -> Dict[str, Any]:
    """Compare every DatasetNinja box with the YOLO label used for training."""
    ann_dir = source_dir / split / "ann"
    lbl_dir = data_root / "labels" / split
    img_dir = data_root / "images" / split
    report: Dict[str, Any] = {
        "images_compared": 0,
        "missing_label": 0,
        "count_mismatch_images": 0,
        "class_mismatch_boxes": 0,
        "coord_mismatch_boxes": 0,
        "extra_yolo_boxes": 0,
        "boxes_expected": 0,
        "boxes_actual": 0,
        "boxes_dropped_small": 0,
        "boxes_dropped_geom": 0,
        "duplicate_lines": 0,
        "image_size_checked": 0,
        "image_size_mismatch": 0,
        "image_missing": 0,
        "max_abs_err": 0.0,
        "examples": [],
        "ok": False,
    }
    if not ann_dir.exists():
        return report

    max_err = 0.0
    for ann_path in sorted(ann_dir.glob("*.png.json")):
        stem = _stem_from_ann(ann_path)
        data = json.loads(ann_path.read_text())
        expected, dropped_small, dropped_geom = _expected_boxes(data)
        lbl_path = lbl_dir / f"{stem}.txt"
        if not lbl_path.exists():
            report["missing_label"] += 1
            continue
        actual, duplicate_lines = _yolo_boxes(lbl_path)
        report["images_compared"] += 1
        report["boxes_expected"] += len(expected)
        report["boxes_actual"] += len(actual)
        report["boxes_dropped_small"] += dropped_small
        report["boxes_dropped_geom"] += dropped_geom
        report["duplicate_lines"] += duplicate_lines
        class_miss, coord_miss, extra, err = _match_boxes(expected, actual)
        max_err = max(max_err, err)
        if class_miss or coord_miss or extra or len(expected) != len(actual):
            if len(expected) != len(actual):
                report["count_mismatch_images"] += 1
            report["class_mismatch_boxes"] += class_miss
            report["coord_mismatch_boxes"] += coord_miss
            report["extra_yolo_boxes"] += extra
            if len(report["examples"]) < 15:
                report["examples"].append(
                    {
                        "stem": stem,
                        "expected": len(expected),
                        "actual": len(actual),
                        "class_miss": class_miss,
                        "coord_miss": coord_miss,
                        "extra": extra,
                    }
                )
        size = data.get("size") or {}
        json_w = int(size.get("width") or 0)
        json_h = int(size.get("height") or 0)
        img_path = _find_image(img_dir, stem)
        if img_path is None:
            report["image_missing"] += 1
        else:
            dims = _image_size(img_path)
            if dims is not None and json_w and json_h:
                report["image_size_checked"] += 1
                if dims != (json_w, json_h):
                    report["image_size_mismatch"] += 1

    report["max_abs_err"] = max_err
    report["ok"] = (
        report["missing_label"] == 0
        and report["class_mismatch_boxes"] == 0
        and report["coord_mismatch_boxes"] == 0
        and report["extra_yolo_boxes"] == 0
        and report["count_mismatch_images"] == 0
        and report["image_size_mismatch"] == 0
        and report["image_missing"] == 0
    )
    return report


def stem_overlap(data_root: Path) -> Dict[str, Any]:
    """Numeric stems reused by train and test. Same hash would mean leaked frames."""
    train_dir = data_root / "images" / "train"
    test_dir = data_root / "images" / "test"
    train = {p.stem: p for p in train_dir.glob("*.png")} if train_dir.exists() else {}
    test = {p.stem: p for p in test_dir.glob("*.png")} if test_dir.exists() else {}
    shared = sorted(set(train) & set(test))
    same = 0
    different = 0
    examples = []
    for stem in shared:
        h_train = hashlib.md5(train[stem].read_bytes()).hexdigest()
        h_test = hashlib.md5(test[stem].read_bytes()).hexdigest()
        if h_train == h_test:
            same += 1
            if len(examples) < 10:
                examples.append(stem)
        else:
            different += 1
    return {
        "n_shared_stems": len(shared),
        "same_md5": same,
        "different_md5": different,
        "same_md5_examples": examples,
    }


def spot_check_coords(
    source_dir: Path, data_root: Path, split: str, n: int, seed: int
) -> Dict[str, Any]:
    ann_dir = source_dir / split / "ann"
    lbl_dir = data_root / "labels" / split
    if n <= 0:
        return {"checked": 0, "mismatches": 0, "max_abs_err": None, "ok": True, "details": []}
    if not ann_dir.exists() or not lbl_dir.exists():
        return {"checked": 0, "mismatches": 0, "max_abs_err": None, "ok": False}

    candidates = []
    for ann_path in ann_dir.glob("*.png.json"):
        stem = _stem_from_ann(ann_path)
        lbl_path = lbl_dir / f"{stem}.txt"
        if not lbl_path.exists():
            continue
        data = json.loads(ann_path.read_text())
        size = data.get("size") or {}
        w = int(size.get("width") or DEFAULT_W)
        h = int(size.get("height") or DEFAULT_H)
        expected = []
        for obj in data.get("objects") or []:
            title = obj.get("classTitle", "")
            if title not in DATASETNINJA_MAP:
                continue
            box = json_box_to_yolo(obj.get("points", {}).get("exterior", []), w, h)
            if box is None:
                continue
            expected.append((DATASETNINJA_MAP[title],) + box)
        actual = []
        for line in lbl_path.read_text().splitlines():
            if not line.strip():
                continue
            parsed = _parse_yolo_line(line)
            if parsed is not None:
                actual.append(parsed)
        if expected or actual:
            candidates.append((stem, expected, actual))

    rng = random.Random(seed)
    sample = candidates if len(candidates) <= n else rng.sample(candidates, n)
    mismatches = 0
    max_err = 0.0
    details = []
    for stem, expected, actual in sample:
        if len(expected) != len(actual):
            mismatches += 1
            details.append({"stem": stem, "reason": "count", "exp": len(expected), "act": len(actual)})
            continue
        for e, a in zip(expected, actual):
            if e[0] != a[0]:
                mismatches += 1
                details.append({"stem": stem, "reason": "class", "exp": e[0], "act": a[0]})
                break
            err = max(abs(e[i] - a[i]) for i in range(1, 5))
            max_err = max(max_err, err)
            if err >= COORD_TOL:
                mismatches += 1
                details.append({"stem": stem, "reason": "coord", "err": err})
                break

    return {
        "checked": len(sample),
        "mismatches": mismatches,
        "max_abs_err": max_err if sample else None,
        "ok": mismatches == 0,
        "details": details[:20],
    }


def check_data_yaml(data_root: Path) -> Dict[str, Any]:
    yaml_path = data_root / "data.yaml"
    result: Dict[str, Any] = {"path": str(yaml_path), "exists": yaml_path.exists(), "ok": False}
    if not yaml_path.exists():
        result["error"] = "missing data.yaml"
        return result
    with open(yaml_path) as f:
        data = yaml.safe_load(f) or {}
    result["nc"] = data.get("nc")
    result["names"] = data.get("names")
    try:
        if int(data.get("nc", -1)) != len(YOLO_NAMES):
            raise ValueError(f"nc={data.get('nc')} != {len(YOLO_NAMES)}")
        assert_yolo_contract(data.get("names") or {})
        result["ok"] = True
    except (ValueError, TypeError) as e:
        result["error"] = str(e)
    return result


def size_stats(source_dir: Path) -> Dict[str, Any]:
    sizes: Counter = Counter()
    for split in ("train", "test"):
        ann_dir = source_dir / split / "ann"
        if not ann_dir.exists():
            continue
        for ann_path in ann_dir.glob("*.png.json"):
            data = json.loads(ann_path.read_text())
            size = data.get("size") or {}
            key = f"{size.get('width')}x{size.get('height')}"
            sizes[key] += 1
    return {"counts": dict(sizes), "all_1280x720": set(sizes.keys()) <= {"1280x720"}}


def run_audit(
    source_dir: Path,
    data_root: Path,
    spot_n: int = 50,
    seed: int = 0,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "source": str(source_dir.resolve()),
        "data_root": str(data_root.resolve()),
        "sot_names": YOLO_NAMES,
        "pass": True,
        "failures": [],
    }

    yaml_check = check_data_yaml(data_root)
    report["data_yaml"] = yaml_check
    if not yaml_check.get("ok"):
        report["pass"] = False
        report["failures"].append("data_yaml")

    report["size_stats"] = size_stats(source_dir)

    for split in ("train", "test"):
        src = histogram_source(source_dir, split)
        yolo, extras = histogram_yolo(data_root, split)
        pair = pairing_check(data_root, split)
        spot = spot_check_coords(source_dir, data_root, split, spot_n, seed)

        unknown = {k: v for k, v in src.items() if k.startswith("__unknown__:")}
        src_clean = {k: v for k, v in src.items() if not k.startswith("__unknown__:")}
        hist_ok = src_clean == dict(yolo) and not unknown

        split_rep = {
            "source_hist": dict(src_clean),
            "yolo_hist": dict(yolo),
            "unknown_dropped": unknown,
            "extras": extras,
            "pairing": pair,
            "spot_check": spot,
            "hist_match": hist_ok,
        }
        report[split] = split_rep

        if not hist_ok:
            report["pass"] = False
            report["failures"].append(f"{split}_histogram")
        if pair["missing_labels"] or pair["extra_labels"]:
            report["pass"] = False
            report["failures"].append(f"{split}_pairing")
        if extras["bad_class"] or extras["out_of_range"] or extras["bad_lines"]:
            report["pass"] = False
            report["failures"].append(f"{split}_yolo_integrity")
        if not spot["ok"]:
            report["pass"] = False
            report["failures"].append(f"{split}_spot_check")

        full = full_box_compare(source_dir, data_root, split)
        split_rep["full_compare"] = full
        if not full["ok"]:
            report["pass"] = False
            report["failures"].append(f"{split}_full_compare")

    report["stem_overlap"] = stem_overlap(data_root)
    if report["stem_overlap"]["same_md5"]:
        report["pass"] = False
        report["failures"].append("stem_overlap_same_image")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Bosch DatasetNinja ↔ YOLO labels")
    parser.add_argument("--source", type=str, default="../bstld-DatasetNinja")
    parser.add_argument("--data-root", type=str, default="data/bosch")
    parser.add_argument("--out", type=str, default="results/label_audit_bosch.json")
    parser.add_argument("--spot-n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    source = Path(args.source)
    data_root = Path(args.data_root)
    if not source.exists():
        print(f"FAIL: source not found: {source}")
        sys.exit(2)
    if not data_root.exists():
        print(f"FAIL: data-root not found: {data_root}")
        sys.exit(2)

    report = run_audit(source, data_root, spot_n=args.spot_n, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    status = "PASS" if report["pass"] else "FAIL"
    print(f"[{status}] audit → {out}")
    for split in ("train", "test"):
        s = report[split]
        full = s.get("full_compare") or {}
        print(
            f"  {split}: hist_match={s['hist_match']} "
            f"spot={s['spot_check']['checked']} mism={s['spot_check']['mismatches']} "
            f"empty={s['extras']['empty_labels']} "
            f"full_ok={full.get('ok')} class_miss={full.get('class_mismatch_boxes')} "
            f"coord_miss={full.get('coord_mismatch_boxes')} "
            f"dropped_small={full.get('boxes_dropped_small')} "
            f"dup_lines={full.get('duplicate_lines')} "
            f"size_mismatch={full.get('image_size_mismatch')}"
        )
    overlap = report.get("stem_overlap") or {}
    if overlap:
        print(
            f"  stem_overlap={overlap.get('n_shared_stems')} "
            f"same_md5={overlap.get('same_md5')} different_md5={overlap.get('different_md5')}"
        )
    if report["failures"]:
        print(f"  failures: {report['failures']}")
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
