"""Backbone choice and checkpoint gate keys."""

import pytest
import torch
import torch.nn as nn

from tinylight_mamba.models.registry import (
    BackboneGateLayer,
    attach_gates,
    checkpoint_tinylight_keys,
    resolve_yolo_checkpoint,
    tinylight_state_keys,
)


def test_b3_ssg_stays_on_nano():
    assert resolve_yolo_checkpoint({"name": "b3_ssg", "scale": "p3"}) == "yolo26n.pt"


def test_small_only_when_base_says_so():
    assert resolve_yolo_checkpoint({"name": "b3_ssg", "base": "yolo26s"}) == "yolo26s.pt"
    assert resolve_yolo_checkpoint({"name": "offpath_p2", "scale": "p2"}) == "yolo26n-p2.yaml"


@pytest.mark.parametrize("weights", ["yolov8n.pt", "yolov9t.pt", "yolov10n.pt", "yolo11n.pt", "yolo12n.pt"])
def test_explicit_weights_win_and_baselines_have_no_gate(weights):
    from tinylight_mamba.models.registry import config_expects_gate

    cfg = {"name": weights.split(".")[0], "gate_module": "none", "weights": weights}
    assert resolve_yolo_checkpoint(cfg) == weights
    assert not config_expects_gate(cfg)


def test_baseline_config_files_point_at_their_own_weights():
    import yaml
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "configs" / "model" / "baselines"
    files = sorted(root.glob("*.yaml"))
    assert {f.stem for f in files} == {"yolov8n", "yolov9t", "yolov10n", "yolo11n", "yolo12n"}
    for f in files:
        cfg = yaml.safe_load(f.read_text())["model"]
        assert resolve_yolo_checkpoint(cfg) == f"{f.stem}.pt"


def test_checkpoint_roundtrip_keeps_tinylight_key(tmp_path):
    module = nn.Module()
    module.tinylight_gate_p2 = nn.Linear(4, 4)
    path = tmp_path / "best.pt"
    torch.save({"ema": None, "model": module}, path)
    keys = checkpoint_tinylight_keys(path)
    assert any(k.startswith("tinylight_gate_p2") for k in keys)


def test_attach_p3_uses_live_128_channels():
    from ultralytics import YOLO

    yolo = YOLO("yolo26n.yaml")
    yolo, _, key = attach_gates(
        yolo,
        {"name": "b3_ssg", "scale": "p3", "gate_module": "ssg", "d_state": 8, "expand": 2},
    )
    assert key == "tinylight_gate_p3"
    layer = yolo.model.model[4]
    assert isinstance(layer, BackboneGateLayer)
    assert layer.gate.d_model == 128
    assert tinylight_state_keys(yolo.model)


def test_gmsppf_wrapper_keeps_sppf_index_and_reaches_detect():
    from ultralytics import YOLO

    yolo = YOLO("yolo26n.yaml")
    attach_gates(yolo, {"name": "gmsppf", "gate_module": "dynamic_rf", "kernels": [5, 9, 13]})
    layer = yolo.model.model[9]
    assert isinstance(layer, BackboneGateLayer)
    # i == -1 makes Ultralytics return a pooled embedding at this layer.
    assert layer.i == 9
    yolo.model.train()
    out = yolo.model(torch.zeros(1, 3, 64, 64))
    assert isinstance(out, dict)


def test_gate_none_is_a_plain_control():
    from tinylight_mamba.models.registry import config_expects_gate, pretrained_weights

    cfg = {"name": "p2_control", "gate_module": "none", "base": "yolo26n-p2",
           "pretrained": "yolo26n.pt"}
    assert not config_expects_gate(cfg)
    assert resolve_yolo_checkpoint(cfg) == "yolo26n-p2.yaml"
    assert pretrained_weights(cfg) == "yolo26n.pt"
    assert pretrained_weights({"base": "yolo26n"}) is None
