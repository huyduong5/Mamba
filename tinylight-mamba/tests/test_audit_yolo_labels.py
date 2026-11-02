import importlib.util
import json
from pathlib import Path

import numpy as np
import cv2
import pytest


def _import_audit():
    path = Path(__file__).resolve().parent.parent / "scripts" / "audit_yolo_labels.py"
    spec = importlib.util.spec_from_file_location("audit_yolo_labels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def toy_yolo(tmp_path):
    root = tmp_path / "ds"
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.imwrite(str(root / "images" / "train" / "a.jpg"), img)
    cv2.imwrite(str(root / "images" / "val" / "b.jpg"), img)
    (root / "labels" / "train" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (root / "labels" / "val" / "b.txt").write_text("1 0.4 0.4 0.1 0.1\n")
    (root / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\nnc: 2\n"
        "names:\n  0: 'go'\n  1: 'stop'\n"
    )
    return root


def test_audit_pass(toy_yolo):
    audit = _import_audit()
    report = audit.run_audit(toy_yolo, expected_nc=2, expected_names=["go", "stop"], spot_n=2)
    assert report["pass"] is True


def test_audit_fail_bad_class(toy_yolo):
    audit = _import_audit()
    (toy_yolo / "labels" / "train" / "a.txt").write_text("9 0.5 0.5 0.1 0.1\n")
    report = audit.run_audit(toy_yolo, expected_nc=2, spot_n=2)
    assert report["pass"] is False
