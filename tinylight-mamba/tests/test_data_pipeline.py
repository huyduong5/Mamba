"""Tests for BSTLD DatasetNinja → YOLO format conversion.

Verifies:
1. JSON annotation parsing
2. YOLO label generation
3. Sequence splitting and leakage detection
4. Integrity checks
5. Full end-to-end conversion on mock data
"""

import json
import tempfile
import shutil
from pathlib import Path

import numpy as np
import cv2
import pytest


class TestPrepareBosch:
    """End-to-end test with mock DatasetNinja data."""

    @pytest.fixture
    def mock_dataset(self, tmp_path):
        """Create a minimal mock DatasetNinja dataset."""
        ds = tmp_path / "mock_ds"
        for split in ["train", "test"]:
            (ds / split / "img").mkdir(parents=True)
            (ds / split / "ann").mkdir(parents=True)
            (ds / split / "meta").mkdir(parents=True)

        def make_sample(split, stem, seq_name, objects):
            img = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
            cv2.imwrite(str(ds / split / "img" / f"{stem}.png"), img)

            ann = {
                "tags": [{"name": seq_name}],
                "size": {"height": 720, "width": 1280},
                "objects": objects,
            }
            (ds / split / "ann" / f"{stem}.png.json").write_text(
                json.dumps(ann)
            )
            (ds / split / "meta" / f"{stem}.png.json").write_text(
                json.dumps({"tags": [{"name": seq_name}]})
            )

        make_sample("train", "img_001", "seq_california_1", [
            {"classTitle": "red", "geometryType": "rectangle",
             "points": {"exterior": [[100, 200], [112, 230]], "interior": []}},
            {"classTitle": "green", "geometryType": "rectangle",
             "points": {"exterior": [[300, 400], [308, 420]], "interior": []}},
        ])
        make_sample("train", "img_002", "seq_california_1", [
            {"classTitle": "yellow", "geometryType": "rectangle",
             "points": {"exterior": [[500, 100], [510, 126]], "interior": []}},
        ])
        make_sample("train", "img_003", "seq_california_2", [
            {"classTitle": "off", "geometryType": "rectangle",
             "points": {"exterior": [[50, 50], [60, 70]], "interior": []}},
        ])
        make_sample("test", "img_t01", "seq_palo_alto_1", [
            {"classTitle": "red", "geometryType": "rectangle",
             "points": {"exterior": [[200, 300], [210, 320]], "interior": []}},
        ])
        make_sample("test", "img_t02", "seq_palo_alto_1", [])

        # Meta-fallback: ann.tags empty, sequence only in meta/
        stem = "img_meta_only"
        img = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
        cv2.imwrite(str(ds / "test" / "img" / f"{stem}.png"), img)
        (ds / "test" / "ann" / f"{stem}.png.json").write_text(json.dumps({
            "tags": [],
            "size": {"height": 720, "width": 1280},
            "objects": [
                {"classTitle": "off", "geometryType": "rectangle",
                 "points": {"exterior": [[10, 10], [20, 30]], "interior": []}},
            ],
        }))
        (ds / "test" / "meta" / f"{stem}.png.json").write_text(json.dumps({
            "tags": [{"name": "seq_from_meta"}],
        }))

        return ds

    def test_conversion(self, mock_dataset, tmp_path):
        output = tmp_path / "output"
        import subprocess, sys
        result = subprocess.run(
            [sys.executable, "scripts/prepare_bosch.py",
             "--input", str(mock_dataset), "--output", str(output)],
            capture_output=True, text=True,
            cwd=str(Path(__file__).parent.parent),
        )
        print("STDOUT:", result.stdout)
        print("STDERR:", result.stderr)
        assert result.returncode == 0
        assert "Done!" in result.stdout
        assert "NO LEAKAGE" in result.stdout

    def test_output_structure(self, mock_dataset, tmp_path):
        output = tmp_path / "output"
        import subprocess, sys
        subprocess.run(
            [sys.executable, "scripts/prepare_bosch.py",
             "--input", str(mock_dataset), "--output", str(output)],
            capture_output=True, cwd=str(Path(__file__).parent.parent),
        )

        assert (output / "images" / "train").exists()
        assert (output / "labels" / "train").exists()
        assert (output / "images" / "test").exists()
        assert (output / "labels" / "test").exists()
        assert (output / "data.yaml").exists()
        assert (output / "sequence_splits.json").exists()

    def test_label_content(self, mock_dataset, tmp_path):
        output = tmp_path / "output"
        import subprocess, sys
        subprocess.run(
            [sys.executable, "scripts/prepare_bosch.py",
             "--input", str(mock_dataset), "--output", str(output)],
            capture_output=True, cwd=str(Path(__file__).parent.parent),
        )

        lbl = (output / "labels" / "train" / "img_001.txt").read_text().strip().split("\n")
        assert len(lbl) == 2
        cls0, rest0 = lbl[0].split(" ", 1)
        assert cls0 == "2"
        cls1, rest1 = lbl[1].split(" ", 1)
        assert cls1 == "1"

        lbl_empty = (output / "labels" / "test" / "img_t02.txt").read_text().strip()
        assert lbl_empty == ""

    def test_data_yaml_structure(self, mock_dataset, tmp_path):
        output = tmp_path / "output"
        import subprocess, sys
        subprocess.run(
            [sys.executable, "scripts/prepare_bosch.py",
             "--input", str(mock_dataset), "--output", str(output)],
            capture_output=True, cwd=str(Path(__file__).parent.parent),
        )

        import yaml
        with open(output / "data.yaml") as f:
            data = yaml.safe_load(f)

        assert data["nc"] == 4
        assert data["train"] == "images/train"
        assert data["val"] == "images/test"
        assert data["names"] == {0: "off", 1: "green", 2: "red", 3: "yellow"}

    def test_sequence_split_no_leakage(self, mock_dataset, tmp_path):
        output = tmp_path / "output"
        import subprocess, sys
        subprocess.run(
            [sys.executable, "scripts/prepare_bosch.py",
             "--input", str(mock_dataset), "--output", str(output)],
            capture_output=True, cwd=str(Path(__file__).parent.parent),
        )

        seq_info = json.loads((output / "sequence_splits.json").read_text())
        assert not seq_info["has_leakage"]
        assert seq_info["train_count"] == 2
        assert seq_info["test_count"] == 2  # seq_palo_alto_1 + seq_from_meta
        assert "seq_california_1" in seq_info["train_sequences"]
        assert "seq_palo_alto_1" in seq_info["test_sequences"]
        assert "seq_from_meta" in seq_info["test_sequences"]
        assert seq_info["tag_coverage"]["test"]["tagged"] >= 1
        assert "unknown" not in seq_info["test_sequences"]

    def test_meta_fallback_sequence(self, mock_dataset, tmp_path):
        """ann.tags empty → sequence taken from meta/{stem}.png.json."""
        output = tmp_path / "output_meta"
        import subprocess, sys
        result = subprocess.run(
            [sys.executable, "scripts/prepare_bosch.py",
             "--input", str(mock_dataset), "--output", str(output)],
            capture_output=True, text=True,
            cwd=str(Path(__file__).parent.parent),
        )
        assert result.returncode == 0
        seq_info = json.loads((output / "sequence_splits.json").read_text())
        assert "seq_from_meta" in seq_info["test_sequences"]
        assert not seq_info.get("test_sequences_unresolved", True)

    def test_synthetic_bstld_test_sequence(self, tmp_path):
        """Empty test tags → bstld_test (not unknown) for official consecutive test set."""
        ds = tmp_path / "mock_empty_tags"
        for split in ["train", "test"]:
            (ds / split / "img").mkdir(parents=True)
            (ds / split / "ann").mkdir(parents=True)
            (ds / split / "meta").mkdir(parents=True)

        img = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
        cv2.imwrite(str(ds / "train" / "img" / "tr.png"), img)
        (ds / "train" / "ann" / "tr.png.json").write_text(json.dumps({
            "tags": [{"name": "train_bag_a"}],
            "size": {"height": 720, "width": 1280},
            "objects": [],
        }))
        (ds / "train" / "meta" / "tr.png.json").write_text("{}")

        cv2.imwrite(str(ds / "test" / "img" / "te.png"), img)
        (ds / "test" / "ann" / "te.png.json").write_text(json.dumps({
            "tags": [],
            "size": {"height": 720, "width": 1280},
            "objects": [],
        }))
        (ds / "test" / "meta" / "te.png.json").write_text("{}")

        output = tmp_path / "out_synth"
        import subprocess, sys
        result = subprocess.run(
            [sys.executable, "scripts/prepare_bosch.py",
             "--input", str(ds), "--output", str(output)],
            capture_output=True, text=True,
            cwd=str(Path(__file__).parent.parent),
        )
        assert result.returncode == 0, result.stderr
        seq_info = json.loads((output / "sequence_splits.json").read_text())
        assert seq_info["test_sequences"] == ["bstld_test"]
        assert "unknown" not in seq_info["test_sequences"]
        assert not seq_info["has_leakage"]
        assert seq_info.get("test_sequence_synthetic") is True
        assert not seq_info.get("test_sequences_unresolved")


class TestLabelNormalization:
    def test_bounding_box_values_normalized(self):
        from tinylight_mamba.data.annotation_normalize import normalize_class
        assert normalize_class("Green") == 1
        assert normalize_class("Red") == 2
        assert normalize_class("Yellow") == 3
        assert normalize_class("off") == 0

    def test_directional_variants_grouped(self):
        from tinylight_mamba.data.annotation_normalize import normalize_class
        for v in ["GreenLeft", "GreenRight", "GreenStraight",
                   "GreenStraightLeft", "GreenStraightRight"]:
            assert normalize_class(v) == 1
        for v in ["RedLeft", "RedRight", "RedStraight", "RedStraightLeft"]:
            assert normalize_class(v) == 2


class TestClassCount:
    def test_four_classes(self):
        from tinylight_mamba.data.annotation_normalize import ID_TO_NAME
        assert len(ID_TO_NAME) == 4
        assert ID_TO_NAME[0] == "off"
        assert ID_TO_NAME[1] == "green"
        assert ID_TO_NAME[2] == "red"
        assert ID_TO_NAME[3] == "yellow"
