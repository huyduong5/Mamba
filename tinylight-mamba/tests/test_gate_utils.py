import torch
import sys
sys.path.insert(0, "src")
from tinylight_mamba.modules.gate_utils import ChannelGate


def test_gate_init_near_zero():
    gate = ChannelGate(64)
    dummy = torch.randn(2, 64, 32, 32)
    val = gate(dummy)
    assert 0.01 < val.mean().item() < 0.03


def test_gate_output_shape():
    gate = ChannelGate(32)
    dummy = torch.randn(2, 32, 16, 16)
    val = gate(dummy)
    assert val.shape == (1, 32, 1, 1)
