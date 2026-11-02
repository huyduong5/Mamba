"""Bosch BSTLD Dataset loader (legacy YAML / folder layouts).

Not used for Ultralytics train — production uses data/bosch/data.yaml + YOLO labels
from scripts/prepare_bosch.py. This loader only supports original Bosch YAML labels.

Supports multiple formats:
1. Original Bosch format: rgb/train/*.png + label_files/train/*.yaml
2. Supervisely format: train/*.png + annotations in Supervisely JSON
3. Simple split: train/*.png with no labels (for inference)

Annotation format (original Bosch YAML):
  boxes:
    - label: Green
      occluded: false
      x_min: 100
      y_min: 200
      x_max: 120
      y_max: 230

Classes (4): off(0), green(1), red(2), yellow(3) — SoT in class_map.py
"""

import yaml
from pathlib import Path
from collections import defaultdict

import torch
from torch.utils.data import Dataset
import cv2
import numpy as np

from tinylight_mamba.data.class_map import (
    BSTLD_ORIGINAL_MAP,
    YOLO_NAMES,
)

BSTLD_CLASS_NAMES = list(YOLO_NAMES)
BSTLD_CLASS_MAP = BSTLD_ORIGINAL_MAP



class BoschBSTLD(Dataset):
    def __init__(self, data_root, split="train", transforms=None, image_size=1280):
        self.data_root = Path(data_root)
        self.split = split
        self.transforms = transforms
        self.image_size = image_size if isinstance(image_size, (list, tuple)) else (image_size, image_size)
        self.samples = self._discover_samples()

    def _discover_samples(self):
        search_paths = [
            (self.data_root / "rgb" / self.split, self.data_root / "label_files" / self.split),
            (self.data_root / self.split, self.data_root / "label_files" / self.split),
            (self.data_root / self.split, self.data_root / "ann" / self.split),
        ]

        for img_dir, lbl_dir in search_paths:
            if img_dir.exists():
                return self._scan_directory(img_dir, lbl_dir)

        img_dir = self.data_root / self.split
        if img_dir.exists():
            return self._scan_directory(img_dir, None)

        return []

    def _scan_directory(self, img_dir, lbl_dir):
        samples = []
        img_extensions = ("*.png", "*.jpg", "*.jpeg")
        img_files = []
        for ext in img_extensions:
            img_files.extend(sorted(img_dir.glob(ext)))
        img_files = sorted(set(img_files), key=lambda p: p.stem)

        for img_path in img_files:
            label_path = None
            if lbl_dir and lbl_dir.exists():
                yaml_path = lbl_dir / f"{img_path.stem}.yaml"
                if yaml_path.exists():
                    label_path = yaml_path

            samples.append({
                "image": str(img_path),
                "label": str(label_path) if label_path else None,
                "stem": img_path.stem,
                "sequence_id": self._extract_sequence_id(img_path.stem),
            })

        return samples

    def _extract_sequence_id(self, filename):
        if "_" in filename:
            parts = filename.split("_")
            for i, p in enumerate(parts):
                if "-" in p and len(p) >= 8:
                    if i + 1 < len(parts) and "-" in parts[i + 1]:
                        return "_".join(parts[:i+2])
            date_parts = [p for p in parts if "-" in p and "T" not in p]
            if date_parts:
                return date_parts[0]
        return filename[:25] if len(filename) > 25 else filename

    def _parse_yaml_boxes(self, yaml_path):
        if yaml_path is None or not Path(yaml_path).exists():
            return [], []
        with open(yaml_path) as f:
            data = yaml.safe_load(f) or {}
        boxes = data.get("boxes", []) or []
        labels = []
        bboxes = []
        for box in boxes:
            cls_name = box.get("label", "off")
            if cls_name in BSTLD_CLASS_MAP:
                labels.append(BSTLD_CLASS_MAP[cls_name])
                bboxes.append([
                    float(box.get("x_min", 0)),
                    float(box.get("y_min", 0)),
                    float(box.get("x_max", 0)),
                    float(box.get("y_max", 0)),
                ])
        return bboxes, labels

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = cv2.imread(sample["image"])
        if image is None:
            image = np.zeros((720, 1280, 3), dtype=np.uint8)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = image.shape[:2]
        image = cv2.resize(image, self.image_size)
        boxes, labels = self._parse_yaml_boxes(sample["label"])
        boxes_tensor = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4))
        labels_tensor = torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64)
        return {
            "image": torch.from_numpy(image).permute(2, 0, 1).float() / 255.0,
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "orig_size": torch.tensor([orig_h, orig_w]),
            "sequence_id": sample["sequence_id"],
            "image_path": sample["image"],
        }

    @staticmethod
    def collate_fn(batch):
        images = torch.stack([item["image"] for item in batch])
        return {
            "image": images,
            "boxes": [item["boxes"] for item in batch],
            "labels": [item["labels"] for item in batch],
            "orig_size": torch.stack([item["orig_size"] for item in batch]),
            "sequence_id": [item["sequence_id"] for item in batch],
            "image_path": [item["image_path"] for item in batch],
        }

    def get_sequences(self):
        return sorted(set(s["sequence_id"] for s in self.samples))

    def get_class_distribution(self):
        counts = defaultdict(int)
        for sample in self.samples:
            boxes, labels = self._parse_yaml_boxes(sample["label"])
            for lbl in labels:
                name = BSTLD_CLASS_NAMES[lbl] if lbl < len(BSTLD_CLASS_NAMES) else str(lbl)
                counts[name] += 1
        return dict(counts)

    def get_sample_counts(self):
        return {"total": len(self.samples), "labeled": sum(1 for s in self.samples if s["label"] is not None)}
