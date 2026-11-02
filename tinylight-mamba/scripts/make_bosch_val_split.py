#!/usr/bin/env python3
"""Hold out whole Bosch train bags as a tuning val set.

The production data.yaml points val at the test images, so any choice made on
val is a choice made on test. This writes:

  <data-root>/splits/train_tune.txt   image paths used for training while tuning
  <data-root>/splits/val_seq.txt      image paths of the held-out bags
  <data-root>/splits/split_report.json
  <data-root>/data_tune.yaml          train/val lists + test: images/test

Bags are never split, so consecutive frames cannot sit on both sides. Among all
bag subsets whose image share is within [--val-min, --val-max] and that contain
every class, the one whose class and size-bucket mix is closest to train wins.

Usage (sol1):
  python scripts/make_bosch_val_split.py \
    --source /mnt/data8tb/huydq/datasets/bstld-DatasetNinja \
    --data-root /mnt/data8tb/huydq/datasets/bosch
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tinylight_mamba.data.size_bucket import SIZE_BUCKETS, bucket_of  # noqa: E402

CLASS_NAMES = {0: "off", 1: "green", 2: "red", 3: "yellow"}
IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def bag_of_stems(stems, source: Path | None, block: int = 200) -> dict:
    """stem -> bag id. Stems with no bag tag are grouped in blocks of nearby frame ids."""
    out = {}
    resolver = None
    if source is not None:
        from prepare_bosch import resolve_sequence_id

        resolver = resolve_sequence_id
    for stem in stems:
        bag = "unknown"
        if resolver is not None:
            ann = source / "train" / "ann" / f"{stem}.png.json"
            meta = source / "train" / "meta" / f"{stem}.png.json"
            if ann.exists():
                bag = resolver(json.loads(ann.read_text()), meta, split="train")
        if bag == "unknown":
            try:
                bag = f"unknown_block_{int(stem) // block}"
            except ValueError:
                bag = f"unknown_{stem}"
        out[stem] = bag
    return out


def label_stats(label_path: Path, width: int, height: int):
    classes, buckets = Counter(), Counter()
    if not label_path.exists():
        return classes, buckets
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls, _, _, w, h = parts
        classes[CLASS_NAMES.get(int(float(cls)), cls)] += 1
        buckets[bucket_of(float(w) * width, float(h) * height)] += 1
    return classes, buckets


def _dist(counter: Counter, keys) -> list:
    total = sum(counter[k] for k in keys) or 1
    return [counter[k] / total for k in keys]


def choose_val_bags(bag_stats: dict, val_min: float, val_max: float) -> list:
    """Pick the bag subset closest to the overall class/bucket mix.

    bag_stats: bag -> {"images": int, "classes": Counter, "buckets": Counter}
    """
    bags = sorted(bag_stats)
    total_images = sum(s["images"] for s in bag_stats.values())
    all_classes = sum((s["classes"] for s in bag_stats.values()), Counter())
    all_buckets = sum((s["buckets"] for s in bag_stats.values()), Counter())
    class_keys = sorted(k for k in all_classes if all_classes[k])
    bucket_keys = [b for b in SIZE_BUCKETS if all_buckets[b]]
    ref = _dist(all_classes, class_keys) + _dist(all_buckets, bucket_keys)

    best, best_score = None, None
    for r in range(1, len(bags)):
        for subset in itertools.combinations(bags, r):
            images = sum(bag_stats[b]["images"] for b in subset)
            frac = images / total_images
            if not (val_min <= frac <= val_max):
                continue
            classes = sum((bag_stats[b]["classes"] for b in subset), Counter())
            if any(classes[k] == 0 for k in class_keys):
                continue
            buckets = sum((bag_stats[b]["buckets"] for b in subset), Counter())
            cand = _dist(classes, class_keys) + _dist(buckets, bucket_keys)
            score = sum(abs(a - b) for a, b in zip(cand, ref))
            if best_score is None or score < best_score - 1e-12:
                best, best_score = list(subset), score
    if best is None:
        raise SystemExit(
            f"No bag subset has {val_min:.0%}-{val_max:.0%} of images with every class. "
            "Widen --val-min/--val-max."
        )
    return best


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _image_size(source: Path | None, stem: str) -> tuple[int, int]:
    if source is not None:
        ann = source / "train" / "ann" / f"{stem}.png.json"
        if ann.exists():
            size = json.loads(ann.read_text()).get("size") or {}
            if size.get("width") and size.get("height"):
                return int(size["width"]), int(size["height"])
    return 1280, 720


def build_split(data_root: Path, source: Path | None, val_min: float, val_max: float,
                check_md5: bool = True) -> dict:
    img_dir = data_root / "images" / "train"
    lbl_dir = data_root / "labels" / "train"
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not images:
        raise SystemExit(f"No images in {img_dir}")
    stems = [p.stem for p in images]
    bags = bag_of_stems(stems, source)

    per_image = {}
    bag_stats = defaultdict(lambda: {"images": 0, "classes": Counter(), "buckets": Counter()})
    for p in images:
        w, h = _image_size(source, p.stem)
        classes, buckets = label_stats(lbl_dir / f"{p.stem}.txt", w, h)
        per_image[p.stem] = (classes, buckets)
        s = bag_stats[bags[p.stem]]
        s["images"] += 1
        s["classes"] += classes
        s["buckets"] += buckets

    val_bags = set(choose_val_bags(dict(bag_stats), val_min, val_max))
    train_list = [p for p in images if bags[p.stem] not in val_bags]
    val_list = [p for p in images if bags[p.stem] in val_bags]

    train_bag_set = {bags[p.stem] for p in train_list}
    overlap_bags = sorted(train_bag_set & val_bags)
    md5_overlap = []
    if check_md5:
        train_md5 = {_md5(p): p.name for p in train_list}
        md5_overlap = sorted(
            f"{train_md5[d]}={p.name}" for p in val_list if (d := _md5(p)) in train_md5
        )

    def side(paths):
        classes, buckets = Counter(), Counter()
        for p in paths:
            classes += per_image[p.stem][0]
            buckets += per_image[p.stem][1]
        return {"images": len(paths), "classes": dict(classes), "buckets": dict(buckets)}

    return {
        "train_list": train_list,
        "val_list": val_list,
        "report": {
            "val_bags": sorted(val_bags),
            "train_bags": sorted(train_bag_set),
            "val_fraction": round(len(val_list) / len(images), 4),
            "bag_overlap": overlap_bags,
            "md5_overlap": md5_overlap,
            "md5_checked": check_md5,
            "train_tune": side(train_list),
            "val_seq": side(val_list),
            "per_bag": {
                b: {"images": s["images"], "classes": dict(s["classes"]), "buckets": dict(s["buckets"])}
                for b, s in sorted(bag_stats.items())
            },
        },
    }


def write_split(data_root: Path, result: dict) -> Path:
    split_dir = data_root / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / "train_tune.txt").write_text(
        "\n".join(str(p.resolve()) for p in result["train_list"]) + "\n"
    )
    (split_dir / "val_seq.txt").write_text(
        "\n".join(str(p.resolve()) for p in result["val_list"]) + "\n"
    )
    (split_dir / "split_report.json").write_text(json.dumps(result["report"], indent=2))
    yaml_path = data_root / "data_tune.yaml"
    names = "\n".join(f"  {k}: '{v}'" if v == "off" else f"  {k}: {v}" for k, v in CLASS_NAMES.items())
    yaml_path.write_text(
        f"path: {data_root.resolve()}\n"
        "train: splits/train_tune.txt\n"
        "val: splits/val_seq.txt\n"
        "test: images/test\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names:\n{names}\n"
    )
    return yaml_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--source", type=Path, default=None,
                    help="bstld-DatasetNinja root with train/ann for bag tags")
    ap.add_argument("--val-min", type=float, default=0.10)
    ap.add_argument("--val-max", type=float, default=0.15)
    ap.add_argument("--skip-md5", action="store_true")
    args = ap.parse_args()

    result = build_split(args.data_root, args.source, args.val_min, args.val_max,
                         check_md5=not args.skip_md5)
    report = result["report"]
    if report["bag_overlap"] or report["md5_overlap"]:
        print(json.dumps({k: report[k] for k in ("bag_overlap", "md5_overlap")}, indent=2))
        raise SystemExit("Split leaks between train_tune and val_seq")
    yaml_path = write_split(args.data_root, result)
    print(f"val bags: {report['val_bags']}")
    print(f"val fraction: {report['val_fraction']}")
    print(f"train_tune: {report['train_tune']}")
    print(f"val_seq:    {report['val_seq']}")
    print(f"wrote {yaml_path}")


if __name__ == "__main__":
    main()
