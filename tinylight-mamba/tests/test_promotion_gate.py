"""Promotion rule for the four candidate models."""

import importlib.util
from pathlib import Path


def _decision():
    path = Path(__file__).resolve().parents[1] / "scripts" / "promotion_gate.py"
    spec = importlib.util.spec_from_file_location("promotion_gate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.decision


def test_wait_without_baseline():
    decision = _decision()
    assert decision(None, 0.6, 2.5) == "wait"


def test_promote_inside_budget():
    decision = _decision()
    assert decision(0.50, 0.53, 2.60, b0_params_m=2.54) == "promote"


def test_gain_over_budget_does_not_promote():
    decision = _decision()
    assert decision(0.50, 0.55, 3.05, b0_params_m=2.54) == "gain_over_budget"


def test_no_gain():
    decision = _decision()
    assert decision(0.50, 0.51, 2.55, b0_params_m=2.54) == "no_gain"
