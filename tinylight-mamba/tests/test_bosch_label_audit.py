"""Unit tests for Bosch label audit core logic."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import cv2
import pytest


def _import_audit():
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "src"))
    path = root / "scripts" / "audit_bosch_labels.py"
    spec = importlib.util.spec_from_file_location("audit_bosch_labels", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def mock_matched(tmp_path):
    """Tiny DatasetNinja + matching YOLO labels."""
    src = tmp_path / "src"
    dst = tmp_path / "bosch"
    for split in ("train", "test"):
        (src / split / "ann").mkdir(parents=True)
        (src / split / "img").mkdir(parents=True)
        (dst / "images" / split).mkdir(parents=True)
        (dst / "labels" / split).mkdir(parents=True)

    W, H = 1280, 720
    x1, y1, x2, y2 = 100, 200, 112, 230
    xc = ((x1 + x2) / 2) / W
    yc = ((y1 + y2) / 2) / H
    w = (x2 - x1) / W
    h = (y2 - y1) / H
    line = f"2 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n"

    ann = {
        "tags": [{"name": "seq_a"}],
        "size": {"height": H, "width": W},
        "objects": [
            {
                "classTitle": "red",
                "points": {"exterior": [[x1, y1], [x2, y2]], "interior": []},
            }
        ],
    }
    (src / "train" / "ann" / "a.png.json").write_text(json.dumps(ann))
    (src / "test" / "ann" / "b.png.json").write_text(
        json.dumps({**ann, "tags": [{"name": "seq_b"}], "objects": []})
    )
    img = np.zeros((H, W, 3), dtype=np.uint8)
    cv2.imwrite(str(src / "train" / "img" / "a.png"), img)
    cv2.imwrite(str(src / "test" / "img" / "b.png"), img)
    cv2.imwrite(str(dst / "images" / "train" / "a.png"), img)
    cv2.imwrite(str(dst / "images" / "test" / "b.png"), img)
    (dst / "labels" / "train" / "a.txt").write_text(line)
    (dst / "labels" / "test" / "b.txt").write_text("")

    # Quote 'off' — unquoted off becomes YAML bool False
    yaml_text = (
        "path: .\ntrain: images/train\nval: images/test\nnc: 4\n"
        "names:\n  0: 'off'\n  1: green\n  2: red\n  3: yellow\n"
    )
    (dst / "data.yaml").write_text(yaml_text)
    return src, dst


def test_json_box_to_yolo():
    audit = _import_audit()
    box = audit.json_box_to_yolo([[100, 200], [112, 230]], 1280, 720)
    assert box is not None
    xc, yc, w, h = box
    assert abs(xc - ((100 + 112) / 2) / 1280) < 1e-9
    assert abs(w - 12 / 1280) < 1e-9


def test_audit_pass(mock_matched):
    audit = _import_audit()
    src, dst = mock_matched
    report = audit.run_audit(src, dst, spot_n=5, seed=0)
    assert report["pass"] is True
    assert report["train"]["hist_match"] is True


def test_audit_fail_bad_class(mock_matched):
    audit = _import_audit()
    src, dst = mock_matched
    (dst / "labels" / "train" / "a.txt").write_text("9 0.5 0.5 0.1 0.1\n")
    report = audit.run_audit(src, dst, spot_n=5, seed=0)
    assert report["pass"] is False
    assert any("train" in f for f in report["failures"])


def test_data_yaml_contract(mock_matched):
    audit = _import_audit()
    _, dst = mock_matched
    ok = audit.check_data_yaml(dst)
    assert ok["ok"] is True
    (dst / "data.yaml").write_text("nc: 3\nnames: {0: off, 1: green, 2: red}\n")
    bad = audit.check_data_yaml(dst)
    assert bad["ok"] is False
