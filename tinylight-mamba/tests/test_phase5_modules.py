"""Tests for Phase 5 architecture modules + hybrid_h ≠ B5."""

import torch

from tinylight_mamba.modules.shallow_ssg import ShallowSSGStack
from tinylight_mamba.modules.local_ssg import LocalSSGBlock
from tinylight_mamba.modules.dynamic_rf import DynamicRFPool
from tinylight_mamba.modules.neck_vss import NeckVSSBlock
from tinylight_mamba.models.registry import build_gate_module


def test_shallow_ssg_stack():
    stack = ShallowSSGStack(
        channels_map={"p2": 32, "p3": 32},
        d_state=16,
        scan_strategy="row_major",
    )
    x = torch.randn(1, 32, 16, 16)
    y = stack(x, "p2")
    assert y.shape == x.shape
    assert stack.count_params() > 0


def test_local_ssg_block():
    blk = LocalSSGBlock(d_model=32, d_state=16, local_ratio=0.5)
    x = torch.randn(2, 32, 8, 8)
    y = blk(x)
    assert y.shape == x.shape


def test_dynamic_rf_pool():
    m = DynamicRFPool(channels=32)
    x = torch.randn(1, 32, 24, 24)
    y = m(x)
    assert y.shape == x.shape


def test_neck_vss():
    m = NeckVSSBlock(channels=32, d_state=16, scan_strategy="row_major")
    x = torch.randn(1, 32, 8, 8)
    assert m(x).shape == x.shape


def test_build_neck_vss_gate():
    gate = build_gate_module({
        "name": "neck_vss",
        "scale": "p4",
        "gate_module": "neck_vss",
        "d_state": 16,
        "scan_strategy": "row_major",
    })
    assert gate is not None
    x = torch.randn(1, 128, 8, 8)  # p4 nano = 128
    assert gate(x).shape == x.shape


def test_build_dynamic_rf_gate():
    gate = build_gate_module({
        "name": "dynamic_rf",
        "scale": "p5",
        "gate_module": "dynamic_rf",
    })
    assert gate is not None
    x = torch.randn(1, 256, 8, 8)
    assert gate(x).shape == x.shape


def test_hybrid_h_cfg_not_shallow_only():
    """hybrid_h YAML must request full stack flags (≠ B5 shallow-only)."""
    import yaml
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    hybrid = yaml.safe_load((root / "configs/model/hybrid_h.yaml").read_text())["model"]
    b5 = yaml.safe_load((root / "configs/model/b5_shallow_ssg.yaml").read_text())["model"]
    assert hybrid["name"] == "hybrid_h"
    assert hybrid.get("gate_module") == "hybrid_h"
    assert hybrid.get("use_neck_vss") is True
    assert hybrid.get("use_dynamic_rf") is True
    assert b5["name"] == "b5_shallow_ssg"
    assert b5.get("gate_module") != "hybrid_h"
