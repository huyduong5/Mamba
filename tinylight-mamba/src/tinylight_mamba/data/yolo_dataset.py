"""Shared YOLO-format dataset helpers and registry."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import yaml

DATASET_REGISTRY = {
    "bosch": {
        "config": "configs/dataset/bosch.yaml",
        "default_root": "data/bosch",
        "classes": ["off", "green", "red", "yellow"],
    },
    "lisa": {
        "config": "configs/dataset/lisa.yaml",
        "default_root": "data/lisa",
        "classes": ["go", "stop", "warning"],  # Roboflow / CSV-folded SoT nc=3
    },
    "s2tld": {
        "config": "configs/dataset/s2tld.yaml",
        "default_root": "data/s2tld",
        "classes": ["off", "green", "red", "yellow"],
    },
    "bdd_tl": {
        "config": "configs/dataset/bdd_tl.yaml",
        "default_root": "data/bdd_tl",
        "classes": ["traffic light"],
    },
    "visdrone": {
        "config": "configs/dataset/visdrone.yaml",
        "default_root": "data/visdrone",
        "classes": None,  # keep VisDrone native classes for stress tests
    },
}


def load_dataset_config(name_or_path: str, project_root: Optional[Path] = None) -> dict:
    path = Path(name_or_path)
    if not path.exists() and name_or_path in DATASET_REGISTRY:
        rel = DATASET_REGISTRY[name_or_path]["config"]
        path = (project_root or Path(".")) / rel
    with open(path) as f:
        return yaml.safe_load(f) or {}


def write_data_yaml(
    output_root: Path,
    class_names: List[str],
    train_rel: str = "images/train",
    val_rel: str = "images/val",
    test_rel: Optional[str] = None,
) -> Path:
    """Write Ultralytics data.yaml under output_root."""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    data = {
        "path": str(output_root.resolve()),
        "train": train_rel,
        "val": val_rel,
        "names": {i: n for i, n in enumerate(class_names)},
        "nc": len(class_names),
    }
    if test_rel:
        data["test"] = test_rel
    out = output_root / "data.yaml"
    out.write_text(yaml.dump(data, default_flow_style=False))
    return out


def count_yolo_stats(data_root: Path) -> Dict:
    """Count images/labels and tiny-box ratio from YOLO labels."""
    from ..data.size_bucket import bucket_of

    data_root = Path(data_root)
    stats = {"splits": {}, "total_images": 0, "total_boxes": 0, "buckets": {
        "tiny": 0, "small": 0, "medium": 0, "large": 0
    }}
    for split in ("train", "val", "test"):
        img_dir = data_root / "images" / split
        lbl_dir = data_root / "labels" / split
        if not img_dir.exists():
            continue
        images = list(img_dir.glob("*"))
        images = [p for p in images if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
        n_boxes = 0
        buckets = {"tiny": 0, "small": 0, "medium": 0, "large": 0}
        for img in images:
            lbl = lbl_dir / f"{img.stem}.txt"
            if not lbl.exists():
                continue
            for line in lbl.read_text().strip().splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                # YOLO normalized xc yc w h — approximate px at 1280x720
                w_px = float(parts[3]) * 1280
                h_px = float(parts[4]) * 720
                b = bucket_of(w_px, h_px)
                buckets[b] += 1
                stats["buckets"][b] += 1
                n_boxes += 1
        stats["splits"][split] = {
            "images": len(images),
            "boxes": n_boxes,
            "buckets": buckets,
        }
        stats["total_images"] += len(images)
        stats["total_boxes"] += n_boxes
    if stats["total_boxes"]:
        stats["pct_tiny"] = round(100.0 * stats["buckets"]["tiny"] / stats["total_boxes"], 2)
    else:
        stats["pct_tiny"] = 0.0
    return stats
