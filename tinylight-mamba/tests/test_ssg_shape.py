"""Tests for SSG module — shape, gradient flow, param count."""

import torch
import pytest
from tinylight_mamba.modules.ssg import SelectiveScanGate


class TestSSGShape:
    @pytest.mark.parametrize("H,W", [(16, 16), (32, 32), (16, 32), (8, 64)])
    def test_row_major_shape(self, H, W):
        gate = SelectiveScanGate(d_model=32, d_state=64)
        x = torch.randn(2, 32, H, W)
        y = gate(x)
        assert y.shape == x.shape

    def test_bidirectional_shape(self):
        gate = SelectiveScanGate(d_model=16, scan_strategy="bidirectional")
        x = torch.randn(2, 16, 32, 32)
        y = gate(x)
        assert y.shape == x.shape

    def test_cross_scan_shape(self):
        gate = SelectiveScanGate(d_model=16, scan_strategy="cross_scan")
        x = torch.randn(2, 16, 16, 16)
        y = gate(x)
        assert y.shape == x.shape

    def test_non_selective_shape(self):
        gate = SelectiveScanGate(d_model=16, force_non_selective=True)
        x = torch.randn(2, 16, 16, 16)
        y = gate(x)
        assert y.shape == x.shape


class TestSSGChannelMismatch:
    def test_channel_mismatch_raises(self):
        gate = SelectiveScanGate(d_model=16)
        x = torch.randn(2, 32, 8, 8)
        with pytest.raises(AssertionError):
            gate(x)


class TestSSGParamCount:
    def test_params_positive(self):
        gate = SelectiveScanGate(d_model=32, d_state=64)
        n = gate.count_params()
        assert n > 0

    def test_bidirectional_more_params(self):
        g1 = SelectiveScanGate(d_model=32, scan_strategy="row_major")
        g2 = SelectiveScanGate(d_model=32, scan_strategy="bidirectional")
        assert g2.count_params() > g1.count_params()
