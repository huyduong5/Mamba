"""B4/B5 helpers: final sweep files and the comparison table."""

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_final_sweep_files_carry_recipe_batch_and_seeds():
    mod = _load("make_final_sweeps")
    y12 = yaml.safe_load(mod.sweep_text("yolo12n", 1536))
    assert y12["base"]["batch"] == 4 and y12["base"]["imgsz"] == 1536 and y12["base"]["epochs"] == 100
    assert [r["seed"] for r in y12["runs"]] == [0, 1, 2]
    assert {r["group"] for r in y12["runs"]} == {"yolo12n_100ep"}
    v8 = yaml.safe_load(mod.sweep_text("yolov8n", 1280))
    assert v8["base"]["batch"] == 8 and v8["base"]["config"].endswith("baselines/yolov8n.yaml")
    mt = yaml.safe_load(mod.sweep_text("mamba_t", 1280))
    assert mt["base"]["external"] is True and mt["base"]["imgsz"] == 1280 and mt["base"]["batch"] == 2


def test_table_compares_with_yolo26n_at_same_size(monkeypatch):
    mod = _load("baseline_table")

    def fake(stage):
        base = {"p6_b0_100ep": 0.59, "p6_winner_100ep": 0.585, "bl_final_x": 0.60}[stage]
        size = {"p6_b0_100ep": 1280, "p6_winner_100ep": 1536, "bl_final_x": 1280}[stage]
        vals = {k: [base, base + 0.01, base - 0.01] for k in mod.METRICS}
        return {"stage": stage, "imgsz": size, "n": 3, "values": vals, "val_map50": [],
                "efficiency": {"params_m": 2.5, "gflops": 6.5, "ms_per_image": 12.0}}

    monkeypatch.setattr(mod, "collect", fake)
    out = mod.build({"YOLO26n (1280)": "p6_b0_100ep", "X": "bl_final_x"})
    x = next(r for r in out["rows"] if r["model"] == "X")
    assert x["tiny_cls50_vs_yolo26n"]["delta"] == pytest.approx(0.01)
    assert "tiny_cls50_vs_yolo26n" not in next(r for r in out["rows"] if r["model"].startswith("YOLO26n"))
    assert "| X | 3 | 1280 |" in mod.markdown(out)
