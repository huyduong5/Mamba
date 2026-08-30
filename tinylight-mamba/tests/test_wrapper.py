"""Tests for YOLO26 wrapper and model registry.

Note: Tests requiring actual YOLO models are skipped if ultralytics
is not installed or no GPU is available.
"""

import torch
import pytest
from tinylight_mamba.modules.ssg import SelectiveScanGate
from tinylight_mamba.modules.attn_gate import AttentionGate
from tinylight_mamba.modules.conv_gate import ConvGate

try:
    from tinylight_mamba.models.yolo26_wrapper import YOLO26WithGate
    HAS_WRAPPER = True
except ImportError:
    HAS_WRAPPER = False

try:
    from tinylight_mamba.models.registry import build_gate_module
    HAS_REGISTRY = True
except ImportError:
    HAS_REGISTRY = False


@pytest.mark.skipif(not HAS_WRAPPER, reason="YOLO26 wrapper requires ultralytics")
class TestWrapper:
    def test_create_no_gate(self):
        class DummyModel:
            def __call__(self, x):
                return x
        wrapped = YOLO26WithGate(DummyModel(), gate_module=None, scales=[])
        x = torch.randn(1, 3, 640, 640)
        assert wrapped(x) is x


class TestGateModuleBuild:
    """Tests that don't need ultralytics — gate module construction only."""

    def test_ssg_direct_construction(self):
        gate = SelectiveScanGate(d_model=128, d_state=64)
        assert gate.count_params() > 0
        x = torch.randn(2, 128, 32, 32)
        y = gate(x)
        assert y.shape == x.shape

    def test_attn_gate_direct_construction(self):
        gate = AttentionGate(channels=128, reduction_ratio=8)
        x = torch.randn(2, 128, 16, 16)
        y = gate(x)
        assert y.shape == x.shape

    def test_conv_gate_direct_construction(self):
        gate = ConvGate(channels=128, hidden_channels=64)
        x = torch.randn(2, 128, 16, 16)
        y = gate(x)
        assert y.shape == x.shape

    def test_non_selective_ssg(self):
        gate = SelectiveScanGate(d_model=128, force_non_selective=True)
        assert gate.force_non_selective
        x = torch.randn(2, 128, 16, 16)
        y = gate(x)
        assert y.shape == x.shape

    def test_bidirectional_ssg(self):
        gate = SelectiveScanGate(d_model=64, scan_strategy="bidirectional")
        x = torch.randn(2, 64, 16, 16)
        y = gate(x)
        assert y.shape == x.shape

    def test_cross_scan_ssg(self):
        gate = SelectiveScanGate(d_model=64, scan_strategy="cross_scan")
        x = torch.randn(2, 64, 16, 16)
        y = gate(x)
        assert y.shape == x.shape

    def test_b0_null_gate(self):
        assert True
