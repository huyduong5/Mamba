"""Tests for AttentionGate (B1) and ConvGate (B2) baseline modules."""

import torch
import pytest
from tinylight_mamba.modules.attn_gate import AttentionGate
from tinylight_mamba.modules.conv_gate import ConvGate
from tinylight_mamba.modules.ssg import SelectiveScanGate


class TestAttentionGate:
    def test_output_shape(self):
        gate = AttentionGate(channels=64)
        x = torch.randn(2, 64, 32, 32)
        y = gate(x)
        assert y.shape == x.shape

    def test_different_channels(self):
        gate = AttentionGate(channels=128)
        x = torch.randn(2, 128, 16, 16)
        y = gate(x)
        assert y.shape == x.shape

    def test_different_reduction(self):
        gate = AttentionGate(channels=64, reduction_ratio=4)
        x = torch.randn(2, 64, 32, 32)
        y = gate(x)
        assert y.shape == x.shape

    def test_params_positive(self):
        gate = AttentionGate(channels=64)
        n = sum(p.numel() for p in gate.parameters())
        assert n > 0


class TestConvGate:
    def test_output_shape(self):
        gate = ConvGate(channels=64)
        x = torch.randn(2, 64, 32, 32)
        y = gate(x)
        assert y.shape == x.shape

    def test_custom_hidden(self):
        gate = ConvGate(channels=64, hidden_channels=128)
        x = torch.randn(2, 64, 32, 32)
        y = gate(x)
        assert y.shape == x.shape
        n = sum(p.numel() for p in gate.parameters())
        assert n > 0

    def test_different_channels(self):
        gate = ConvGate(channels=128)
        x = torch.randn(2, 128, 16, 16)
        y = gate(x)
        assert y.shape == x.shape


class TestMatchedCapacityStructure:
    """Verify B1/B2 share the same residual+gate pattern as B3."""

    def test_same_pattern(self):
        channels = 64
        x = torch.randn(2, channels, 16, 16)

        b1 = AttentionGate(channels=channels)
        b2 = ConvGate(channels=channels)
        b3 = SelectiveScanGate(d_model=channels, d_state=64)

        for module in [b1, b2, b3]:
            y = module(x)
            assert y.shape == x.shape
            diff = (y - x).abs().mean().item()
            assert diff > 1e-6, (
                f"{type(module).__name__} output should differ from input "
                "(gate may be initialized too close to zero)"
            )

    def test_all_have_gate(self):
        for cls in [AttentionGate, ConvGate, SelectiveScanGate]:
            if cls is SelectiveScanGate:
                m = cls(d_model=64, d_state=64)
            else:
                m = cls(channels=64)
            assert hasattr(m, "gate"), f"{cls.__name__} missing gate attribute"
