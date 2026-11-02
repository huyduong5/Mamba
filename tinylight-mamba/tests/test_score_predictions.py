"""Scoring of exported predictions (used for Mamba-YOLO, which runs in its own env)."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("score_predictions", ROOT / "scripts" / "score_predictions.py")
score_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score_mod)


def _dataset(tmp_path):
    from PIL import Image

    img_dir = tmp_path / "images" / "val"
    lbl_dir = tmp_path / "labels" / "val"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    paths = []
    # image a: one tiny green (8x16 px), image b: one small red (20x40 px); 1280x720
    for stem, line in (("a", "1 0.5 0.5 0.00625 0.022222"), ("b", "2 0.25 0.25 0.015625 0.055556")):
        p = img_dir / f"{stem}.png"
        Image.new("RGB", (1280, 720)).save(p)
        (lbl_dir / f"{stem}.txt").write_text(line + "\n")
        paths.append(str(p))
    return paths


def _payload(paths, boxes_a, boxes_b):
    return {
        "meta": {"model": "/x/run/weights/best.pt", "data_yaml": "d.yaml", "split": "val",
                 "imgsz": 1280, "conf": 0.001, "nms_iou": 0.7,
                 "names": {0: "off", 1: "green", 2: "red", 3: "yellow"}, "params": 2_500_000},
        "images": [{"path": paths[0], "boxes": boxes_a}, {"path": paths[1], "boxes": boxes_b}],
    }


def test_perfect_predictions_score_one(tmp_path):
    # Ultralytics ap_per_class uses 101-point interpolation with end sentinels:
    # a perfect detector scores 0.995, as in model.val().
    paths = _dataset(tmp_path)
    a = [636.0, 352.0, 644.0, 368.0, 0.9, 1]
    b = [310.0, 160.0, 330.0, 200.0, 0.8, 2]
    m = score_mod.score(_payload(paths, [a], [b]))["metrics"]
    assert m["map50"] == pytest.approx(0.995, abs=1e-3)
    assert m["map50_per_class"] == {"green": pytest.approx(0.995, abs=1e-3), "red": pytest.approx(0.995, abs=1e-3)}
    assert m["ap_by_bucket_cls"]["tiny"] == pytest.approx(1.0)
    assert m["ap_by_bucket_cls"]["small"] == pytest.approx(1.0)
    assert m["ap_by_bucket_meta"]["n_gt"]["tiny"] == 1


def test_wrong_class_zeroes_that_class(tmp_path):
    paths = _dataset(tmp_path)
    a = [636.0, 352.0, 644.0, 368.0, 0.9, 3]  # green lamp predicted as yellow
    b = [310.0, 160.0, 330.0, 200.0, 0.8, 2]
    m = score_mod.score(_payload(paths, [a], [b]))["metrics"]
    assert m["map50_per_class"]["green"] == pytest.approx(0.0)
    assert m["map50_per_class"]["red"] == pytest.approx(0.995, abs=1e-3)
    assert m["ap_by_bucket"]["tiny"] == pytest.approx(1.0)       # agnostic still matches
    assert m["ap_by_bucket_cls"]["tiny"] == pytest.approx(0.0)
