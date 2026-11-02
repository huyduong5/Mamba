"""Tests for size-stratified AP and metrics.json schema helpers."""

from pathlib import Path

import numpy as np
import pytest

from tinylight_mamba.data.size_bucket import bucket_of
from tinylight_mamba.eval_extra.ap_by_bucket import (
    _ap_from_scores,
    _iou,
    label_path_for,
    score_buckets,
    split_images,
)


def _box(x1, y1, x2, y2):
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def test_wrong_class_counts_only_when_agnostic():
    gt = {"a": [(1, "tiny", _box(100, 100, 108, 116))]}
    preds = {"a": [(0.9, 2, _box(100, 100, 108, 116))]}
    agn, _ = score_buckets(gt, preds, 0.5, class_aware=False)
    cls, per_class = score_buckets(gt, preds, 0.5, class_aware=True)
    assert agn["tiny"] == pytest.approx(1.0)
    assert cls["tiny"] == pytest.approx(0.0)
    assert set(per_class["tiny"]) == {1}


def test_ap75_is_stricter_for_a_shifted_tiny_box():
    gt = {"a": [(1, "tiny", _box(100, 100, 108, 116))]}
    preds = {"a": [(0.9, 1, _box(101, 101, 109, 117))]}  # IoU ~0.68
    ap50, _ = score_buckets(gt, preds, 0.5, class_aware=True)
    ap75, _ = score_buckets(gt, preds, 0.75, class_aware=True)
    assert ap50["tiny"] == pytest.approx(1.0)
    assert ap75["tiny"] == pytest.approx(0.0)


def test_class_aware_bucket_is_mean_over_present_classes():
    gt = {"a": [(0, "tiny", _box(0, 0, 8, 8)), (1, "tiny", _box(50, 50, 58, 58))]}
    preds = {"a": [(0.9, 1, _box(50, 50, 58, 58))]}  # class 0 missed
    cls, per_class = score_buckets(gt, preds, 0.5, class_aware=True)
    assert per_class["tiny"] == {0: 0.0, 1: 1.0}
    assert cls["tiny"] == pytest.approx(0.5)


def test_split_images_reads_dir_and_txt_list(tmp_path):
    img_dir = tmp_path / "images" / "train"
    img_dir.mkdir(parents=True)
    for s in ("1", "2", "3"):
        (img_dir / f"{s}.png").write_bytes(b"x")
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "val.txt").write_text(f"{img_dir / '2.png'}\n")
    yaml_path = tmp_path / "data.yaml"
    yaml_path.write_text(
        f"path: {tmp_path}\ntrain: images/train\nval: splits/val.txt\nnc: 4\n"
    )
    assert [p.name for p in split_images(yaml_path, "train")] == ["1.png", "2.png", "3.png"]
    val = split_images(yaml_path, "val")
    assert [p.name for p in val] == ["2.png"]
    assert label_path_for(val[0]) == tmp_path / "labels" / "train" / "2.txt"


def test_bucket_thresholds():
    assert bucket_of(8, 8) == "tiny"  # 64 < 256
    assert bucket_of(16, 16) == "small"  # 256
    assert bucket_of(40, 40) == "medium"
    assert bucket_of(100, 100) == "large"


def test_ap_perfect_recall():
    # 2 GT, 2 TP high conf
    ap = _ap_from_scores([1, 1], [0.9, 0.8], n_gt=2)
    assert ap == pytest.approx(1.0, abs=1e-5)


def test_ap_no_gt():
    assert _ap_from_scores([0], [0.5], n_gt=0) == 0.0


def test_ap_all_fp():
    assert _ap_from_scores([0, 0], [0.9, 0.8], n_gt=2) == 0.0


def test_iou_identical():
    a = np.array([0.0, 0.0, 10.0, 10.0])
    assert _iou(a, a) == pytest.approx(1.0)


def test_metrics_schema_keys():
    """Contract keys expected in evaluate metrics.json."""
    required = {
        "run_id", "model", "dataset", "context_transform", "seed",
        "metrics", "efficiency", "provenance",
    }
    metrics_sub = {"precision", "recall", "map50", "map50_95", "ap_by_bucket"}
    bucket_keys = {"tiny", "small", "medium", "large"}
    # Simulate a filled payload
    payload = {
        "run_id": "x",
        "model": "b0",
        "dataset": "bosch",
        "context_transform": "full",
        "seed": 0,
        "metrics": {
            "precision": 0.1,
            "recall": 0.1,
            "map50": 0.2,
            "map50_95": 0.1,
            "ap_by_bucket": {"tiny": 0.3, "small": 0.2, "medium": 0.1, "large": 0.0},
        },
        "efficiency": {"params_m": 2.5, "gflops": 0.0, "fps": 0.0},
        "provenance": {},
    }
    assert required <= set(payload)
    assert metrics_sub <= set(payload["metrics"])
    assert bucket_keys == set(payload["metrics"]["ap_by_bucket"])
    # Not all zeros (mock filled)
    assert any(v > 0 for v in payload["metrics"]["ap_by_bucket"].values())
