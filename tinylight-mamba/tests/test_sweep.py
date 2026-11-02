"""Sweep runner: spec merging, command lines, and keep/no-gain verdicts."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("sweep", ROOT / "scripts" / "sweep.py")
sweep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sweep)


def _write(tmp_path, text):
    p = tmp_path / "s.yaml"
    p.write_text(text)
    return p


def test_runs_inherit_base_and_merge_set(tmp_path, monkeypatch):
    monkeypatch.setenv("TUNE_YAML", "/data/data_tune.yaml")
    spec = sweep.load_sweep(_write(tmp_path, """
stage: t
base:
  config: configs/model/b0_yolo26.yaml
  data_yaml: ${TUNE_YAML}
  set: {optimizer: AdamW, lr0: 0.001}
runs:
  - name: base
  - name: low
    set: {lr0: 0.0005}
  - name: s1
    group: base
    seed: 1
"""))
    base, low, s1 = spec["runs"]
    assert base["data_yaml"] == "/data/data_tune.yaml"
    assert low["set"] == {"optimizer": "AdamW", "lr0": 0.0005}
    assert s1["group"] == "base" and s1["seed"] == 1

    cmd = sweep.train_cmd(low, tmp_path / "out")
    assert cmd[cmd.index("--data-yaml") + 1] == "/data/data_tune.yaml"
    assert "lr0=0.0005" in cmd and "optimizer=AdamW" in cmd
    ev = sweep.eval_cmd(low, tmp_path / "best.pt", tmp_path / "ev")
    assert ev[ev.index("--split") + 1] == "val"


def _row(group, tiny, map50):
    return {"group": group, "status": "done", sweep.OBJECTIVE: tiny,
            "tiny_cls75": tiny / 2, sweep.GUARD: map50}


def test_verdicts_use_noise_and_map_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "stage_dir", lambda spec: tmp_path)
    rows = [
        _row("ref", 0.60, 0.65), _row("ref", 0.62, 0.66),
        _row("small_gain", 0.615, 0.66),
        _row("big_gain", 0.66, 0.66),
        _row("gain_but_map_drop", 0.66, 0.62),
    ]
    spec = {"stage": "t", "reference": "ref", "noise_floor": 0.02}
    s = sweep.summarize(spec, rows)
    assert s["groups"]["ref"]["n"] == 2
    assert s["verdicts"]["small_gain"] == "no_gain"
    assert s["verdicts"]["big_gain"] == "keep"
    assert s["verdicts"]["gain_but_map_drop"] == "guard_fail"


def test_ap75_objective_guards_tiny_ap50(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "stage_dir", lambda spec: tmp_path)
    rows = [
        {"group": "ref", "status": "done", sweep.OBJECTIVE: 0.56, "tiny_cls75": 0.22, sweep.GUARD: 0.65},
        {"group": "loc", "status": "done", sweep.OBJECTIVE: 0.55, "tiny_cls75": 0.26, sweep.GUARD: 0.65},
        {"group": "loc_but_ap50_drop", "status": "done", sweep.OBJECTIVE: 0.52,
         "tiny_cls75": 0.26, sweep.GUARD: 0.65},
    ]
    spec = {"stage": "t", "reference": "ref", "objective": "tiny_cls75", "noise_floor": 0.017}
    s = sweep.summarize(spec, rows)
    assert s["objective"] == "tiny_cls75"
    assert s["verdicts"]["loc"] == "keep"
    assert s["verdicts"]["loc_but_ap50_drop"] == "guard_fail"


def test_reference_group_can_come_from_another_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "ROOT", tmp_path)
    monkeypatch.setattr(sweep, "stage_dir", lambda spec: tmp_path / "results" / "sweeps" / spec["stage"])
    base_spec = {"stage": "p2", "runs": []}
    sweep.write_leaderboard(base_spec, [
        {**{c: "" for c in sweep.COLUMNS}, "group": "b0", "status": "done",
         sweep.OBJECTIVE: 0.60, "tiny_cls75": 0.3, sweep.GUARD: 0.65},
    ])
    spec = {"stage": "p3", "reference": "b0", "reference_stage": "p2", "noise_floor": 0.01}
    (tmp_path / "results" / "sweeps" / "p3").mkdir(parents=True)
    s = sweep.summarize(spec, [_row("lr_hi", 0.63, 0.66)])
    assert s["groups"]["b0"]["n"] == 1
    assert s["verdicts"]["lr_hi"] == "keep"


def test_choose_recipe_needs_gain_over_noise_and_map_guard():
    spec = importlib.util.spec_from_file_location("choose_recipe", ROOT / "scripts" / "choose_recipe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def r(t, m):
        return {"tiny_cls50": t, "tiny_cls75": 0.2, "map50": m}

    rows = {
        "a_1280": r(0.50, 0.64), "a_1536": r(0.53, 0.65),   # clear gain -> 1536
        "b_1280": r(0.50, 0.64), "b_1536": r(0.51, 0.66),   # gain below noise -> 1280
        "c_1280": r(0.50, 0.64), "c_1536": r(0.53, 0.62),   # gain but mAP drop -> 1280
        "d_1280": r(0.50, 0.64),                             # missing 1536 run
    }
    out = mod.choose(rows, 0.013)
    assert out["a"]["imgsz"] == 1536
    assert out["b"]["imgsz"] == 1280
    assert out["c"]["imgsz"] == 1280
    assert out["d"]["imgsz"] is None


def test_include_groups_pools_seeds_across_stages(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "ROOT", tmp_path)
    monkeypatch.setattr(sweep, "stage_dir", lambda spec: tmp_path / "results" / "sweeps" / spec["stage"])
    blank = {c: "" for c in sweep.COLUMNS}
    sweep.write_leaderboard({"stage": "old"}, [
        {**blank, "group": "cfg", "status": "done", sweep.OBJECTIVE: 0.56,
         "tiny_cls75": 0.22, sweep.GUARD: 0.65},
    ])
    spec = {"stage": "confirm", "reference": "cfg", "include_groups": ["old:cfg"]}
    (tmp_path / "results" / "sweeps" / "confirm").mkdir(parents=True)
    s = sweep.summarize(spec, [_row("cfg", 0.54, 0.65), _row("cfg", 0.55, 0.66)])
    assert s["groups"]["cfg"]["n"] == 3
    assert s["groups"]["cfg"][sweep.OBJECTIVE]["mean"] == 0.55
