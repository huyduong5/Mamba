"""Ultralytics train-arg and TinyLight loss overrides."""

import pytest

from tinylight_mamba.losses import TinyLightLossConfig
from tinylight_mamba.train import apply_loss_overrides, parse_overrides


def test_cli_overrides_config_block_and_parses_types():
    merged = parse_overrides({"lr0": 0.002, "mosaic": 1.0}, ["lr0=0.0005", "cos_lr=true"])
    assert merged == {"lr0": 0.0005, "mosaic": 1.0, "cos_lr": True}


def test_reserved_keys_are_refused():
    with pytest.raises(ValueError, match="dedicated flags"):
        parse_overrides({}, ["epochs=5"])


def test_unknown_ultralytics_key_is_refused():
    with pytest.raises(ValueError, match="Unknown Ultralytics"):
        parse_overrides({}, ["lr_0=0.001"])


def test_loss_overrides_replace_fields():
    cfg = apply_loss_overrides(TinyLightLossConfig(), ["kappa=2.0", "box_type=nwd"])
    assert cfg.kappa == 2.0
    assert cfg.box_type == "nwd"
    with pytest.raises(ValueError, match="Unknown TinyLight"):
        apply_loss_overrides(TinyLightLossConfig(), ["kapa=2.0"])
