"""Tests for BackboneGateLayer injection and fuse blocking."""

import torch
import torch.nn as nn
import pytest

from tinylight_mamba.models.registry import BackboneGateLayer
from tinylight_mamba.modules.ssg import SelectiveScanGate
from tinylight_mamba.modules.attn_gate import AttentionGate
from tinylight_mamba.modules.conv_gate import ConvGate


class _DummyInner(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.ModuleList([nn.Identity() for _ in range(12)])
        self._fused = False

    def fuse(self):
        self._fused = True
        return self


class _DummyYOLO:
    def __init__(self):
        self.model = _DummyInner()


def test_backbone_gate_layer_forward():
    backbone = nn.Conv2d(64, 64, 1)
    gate = AttentionGate(channels=64, reduction_ratio=8)
    wrapped = BackboneGateLayer(backbone, gate)
    x = torch.randn(2, 64, 16, 16)
    y = wrapped(x)
    assert y.shape == x.shape


def test_inject_does_not_replace_fuse():
    """Instance-level fuse overrides do not unpickle inside best.pt."""
    from tinylight_mamba.models.registry import inject_gate

    model = _DummyYOLO()
    gate = ConvGate(channels=64, hidden_channels=32)
    inject_gate(model, gate, "p3")
    assert "fuse" not in model.model.__dict__
    out = model.model.fuse()
    assert out is model.model
    assert model.model._fused is True


def test_inject_replaces_layer():
    from tinylight_mamba.models.registry import inject_gate

    model = _DummyYOLO()
    gate = ConvGate(channels=64, hidden_channels=32)
    model, _, key = inject_gate(model, gate, "p3")
    assert key == "tinylight_gate_p3"
    layer = model.model.model[4]
    assert isinstance(layer, BackboneGateLayer)
    x = torch.randn(1, 64, 8, 8)
    # Identity backbone path: gate on identity input channels
    # ConvGate expects 64-ch; Identity passes through — need matching
    y = layer(x)
    assert y.shape == x.shape


def test_ssg_merge_sum():
    gate = SelectiveScanGate(
        d_model=32, d_state=16, scan_strategy="bidirectional", merge_mode="sum"
    )
    x = torch.randn(1, 32, 8, 8)
    y = gate(x)
    assert y.shape == x.shape


@pytest.mark.parametrize("strategy", ["row_major", "bidirectional", "cross_scan"])
def test_ssg_strategies(strategy):
    gate = SelectiveScanGate(d_model=32, d_state=16, scan_strategy=strategy)
    x = torch.randn(2, 32, 8, 8)
    assert gate(x).shape == x.shape
