"""Tests for Bosch BSTLD dataset loader."""

import tempfile
import yaml
from pathlib import Path
from tinylight_mamba.data.bosch_dataset import BoschBSTLD, BSTLD_CLASS_MAP


class TestDatasetInitEmpty:
    def test_empty_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ds = BoschBSTLD(data_root=tmpdir, split="train")
            assert len(ds) == 0

    def test_empty_directory_test_split(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ds = BoschBSTLD(data_root=tmpdir, split="test")
            assert len(ds) == 0


class TestDatasetWithMockData:
    def _create_mock_bosch(self, root, split, n_images=3):
        img_dir = Path(root) / "rgb" / split
        lbl_dir = Path(root) / "label_files" / split
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)

        import numpy as np
        import cv2
        for i in range(n_images):
            img = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
            cv2.imwrite(str(img_dir / f"2015-10-05-seq1_{i:06d}.png"), img)
            annotation = {
                "boxes": [
                    {"label": "Green", "x_min": 100 + i*10, "y_min": 200 + i*5,
                     "x_max": 112 + i*10, "y_max": 230 + i*5, "occluded": False},
                    {"label": "Red", "x_min": 300, "y_min": 150, "x_max": 310, "y_max": 170, "occluded": True},
                ]
            }
            with open(lbl_dir / f"2015-10-05-seq1_{i:06d}.yaml", "w") as f:
                yaml.dump(annotation, f)

    def test_load_mock_data(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self._create_mock_bosch(tmpdir, "train", n_images=5)
            ds = BoschBSTLD(data_root=tmpdir, split="train", image_size=640)
            assert len(ds) == 5
            sample = ds[0]
            assert "image" in sample
            assert "boxes" in sample
            assert "labels" in sample
            assert sample["image"].shape == (3, 640, 640)
            assert len(sample["labels"]) == 2

    def test_class_distribution(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self._create_mock_bosch(tmpdir, "train", n_images=3)
            ds = BoschBSTLD(data_root=tmpdir, split="train")
            dist = ds.get_class_distribution()
            assert dist["green"] == 3
            assert dist["red"] == 3

    def test_sequences(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self._create_mock_bosch(tmpdir, "train", n_images=3)
            ds = BoschBSTLD(data_root=tmpdir, split="train")
            seqs = ds.get_sequences()
            assert len(seqs) >= 1
            assert all("2015" in s for s in seqs)


class TestClassMapping:
    def test_all_labels_have_mapping(self):
        assert "Green" in BSTLD_CLASS_MAP
        assert "Red" in BSTLD_CLASS_MAP
        assert "Yellow" in BSTLD_CLASS_MAP
        assert "off" in BSTLD_CLASS_MAP

    def test_directional_variants(self):
        for variant in ["GreenLeft", "GreenRight", "GreenStraight", "RedLeft", "RedRight", "RedStraight"]:
            assert variant in BSTLD_CLASS_MAP

    def test_color_grouping(self):
        assert BSTLD_CLASS_MAP["GreenLeft"] == BSTLD_CLASS_MAP["Green"]
        assert BSTLD_CLASS_MAP["RedLeft"] == BSTLD_CLASS_MAP["Red"]
