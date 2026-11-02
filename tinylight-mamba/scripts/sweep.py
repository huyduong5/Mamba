#!/usr/bin/env python3
"""Run a tuning sweep: train each variant, evaluate it on the held-out val split,
and keep a leaderboard. Test is never touched here.

Sweep file (configs/sweeps/*.yaml):

  stage: p3a_lr
  reference: base            # group the others are compared with
  reference_stage: null      # read the reference group from another stage instead
  noise_floor: results/sweeps/noise_floor.json   # or a number
  base:
    config: configs/model/b0_yolo26.yaml
    data_yaml: ${BOSCH_TUNE_YAML}
    epochs: 30
    batch: 8
    imgsz: 1280
    seed: 0
    set: {}            # Ultralytics train args (train.py --set)
    loss_config: null  # e.g. configs/loss/tinylight.yaml
    loss_set: {}       # TinyLight loss fields (train.py --loss-set)
  runs:
    - name: base
    - name: lr0005
      set: {optimizer: AdamW, lr0: 0.0005}

Each run inherits ``base``; ``set`` / ``loss_set`` are merged key by key.
``group`` defaults to ``name`` and lets seeds of one variant be averaged.

Usage:
  python scripts/sweep.py configs/sweeps/p2_baseline.yaml --gpu 1
  python scripts/sweep.py configs/sweeps/p2_baseline.yaml --summary
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

OBJECTIVE = "tiny_cls50"
GUARD = "map50"
GUARD_DROP = 0.01

COLUMNS = [
    "stage", "run", "group", "seed", "status", OBJECTIVE, "tiny_cls75", "small_cls50",
    "medium_cls50", "tiny_cls50_no_off", "map50", "map50_no_off", "map50_95",
    "tiny_agn50", "off_map50", "params_m", "epochs", "set", "loss_config", "loss_set",
]


def _expand(value):
    return os.path.expandvars(value) if isinstance(value, str) else value


def load_sweep(path: Path) -> dict:
    spec = yaml.safe_load(path.read_text()) or {}
    base = {k: _expand(v) for k, v in (spec.get("base") or {}).items()}
    runs = []
    for raw in spec.get("runs") or []:
        run = {**base, **{k: _expand(v) for k, v in raw.items()}}
        run["set"] = {**(base.get("set") or {}), **(raw.get("set") or {})}
        run["loss_set"] = {**(base.get("loss_set") or {}), **(raw.get("loss_set") or {})}
        run.setdefault("group", run["name"])
        runs.append(run)
    names = [r["name"] for r in runs]
    if len(set(names)) != len(names):
        raise SystemExit(f"Duplicate run names in {path}")
    spec["runs"] = runs
    spec.setdefault("stage", path.stem)
    return spec


def stage_dir(spec: dict) -> Path:
    return ROOT / "results" / "sweeps" / spec["stage"]


def _kv(d: dict) -> list:
    out = []
    for k, v in (d or {}).items():
        out.append(f"{k}={json.dumps(v) if isinstance(v, (bool, dict, list)) else v}")
    return out


def train_cmd(run: dict, out_dir: Path) -> list:
    cmd = [
        sys.executable, "-m", "tinylight_mamba.train",
        "--config", str(run["config"]),
        "--data-yaml", str(run["data_yaml"]),
        "--output-dir", str(out_dir),
        "--epochs", str(run.get("epochs", 30)),
        "--batch-size", str(run.get("batch", 8)),
        "--image-size", str(run.get("imgsz", 1280)),
        "--seed", str(run.get("seed", 0)),
        "--device", str(run.get("device", "0")),
        "--workers", str(run.get("workers", 4)),
    ]
    if run.get("fraction"):
        cmd += ["--fraction", str(run["fraction"])]
    for item in _kv(run.get("set")):
        cmd += ["--set", item]
    if run.get("loss_config"):
        cmd += ["--loss-config", str(run["loss_config"])]
        for item in _kv(run.get("loss_set")):
            cmd += ["--loss-set", item]
    elif run.get("loss_set"):
        raise SystemExit(f"{run['name']}: loss_set without loss_config")
    return cmd


def eval_cmd(run: dict, weights: Path, eval_dir: Path) -> list:
    return [
        sys.executable, "-m", "tinylight_mamba.evaluate",
        "--model", str(weights),
        "--config", str(run["config"]),
        "--data-yaml", str(run["data_yaml"]),
        "--split", "val",
        "--output-dir", str(eval_dir),
        "--image-size", str(run.get("imgsz", 1280)),
        "--batch", str(run.get("eval_batch", 8)),
        "--conf-threshold", "0.001",
        "--iou-threshold", "0.7",
        # Val DataLoader workers deadlocked twice on sol1 (8 and 2 workers).
        "--workers", "0",
        "--seed", str(run.get("seed", 0)),
    ]


def wait_for_memory(gpu: str | None, need_mib: int, log) -> None:
    if gpu is None or shutil.which("nvidia-smi") is None:
        return
    while True:
        out = subprocess.run(
            ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True,
        ).stdout.strip()
        free = int(out.splitlines()[0]) if out else 0
        if free >= need_mib:
            return
        log(f"GPU {gpu} has {free} MiB free, need {need_mib}; waiting")
        time.sleep(300)


def _run_logged(cmd, log_path: Path, env, timeout=None) -> int:
    with open(log_path, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        try:
            return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env,
                                  cwd=str(ROOT), timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            f.write("TIMEOUT\n")
            return 124


def run_one(run: dict, spec: dict, gpu: str | None, log) -> str:
    run_dir = stage_dir(spec) / run["name"]
    weights = run_dir / "weights" / "best.pt"
    eval_dir = run_dir / "eval_val"
    if (eval_dir / "metrics.json").exists():
        return "done"
    if run.get("external"):
        # Trained and scored outside this pipeline (scripts/run_mamba_yolo.sh).
        log(f"{run['name']} is external and has no metrics yet")
        return "external_pending"

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{env.get('PYTHONPATH', '')}"
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)

    status = run_dir / "status.json"
    trained = weights.exists() and status.exists() and \
        json.loads(status.read_text()).get("status") == "SUCCESS"
    if not trained:
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        wait_for_memory(gpu, int(run.get("train_min_free_mib", 14000)), log)
        log(f"TRAIN {run['name']}")
        rc = _run_logged(train_cmd(run, run_dir), run_dir / "train.log", env)
        if rc != 0 or not weights.exists():
            log(f"TRAIN FAILED {run['name']} rc={rc}")
            return "train_failed"
    if run.get("train_only"):
        return "trained"

    wait_for_memory(gpu, int(run.get("eval_min_free_mib", 3000)), log)
    log(f"EVAL {run['name']}")
    if eval_dir.exists():
        shutil.rmtree(eval_dir)
    rc = _run_logged(eval_cmd(run, weights, eval_dir), run_dir / "eval.log", env,
                     timeout=3 * 3600)
    if rc != 0 or not (eval_dir / "metrics.json").exists():
        log(f"EVAL FAILED {run['name']} rc={rc}")
        return "eval_failed"
    return "done"


def row_for(run: dict, spec: dict, status: str) -> dict:
    run_dir = stage_dir(spec) / run["name"]
    row = {c: "" for c in COLUMNS}
    row.update({
        "stage": spec["stage"], "run": run["name"], "group": run["group"],
        "seed": run.get("seed", 0), "status": status, "epochs": run.get("epochs", 30),
        "set": json.dumps(run.get("set") or {}, sort_keys=True),
        "loss_config": run.get("loss_config") or "",
        "loss_set": json.dumps(run.get("loss_set") or {}, sort_keys=True),
    })
    mpath = run_dir / "eval_val" / "metrics.json"
    if not mpath.exists():
        return row
    data = json.loads(mpath.read_text())
    m = data["metrics"]
    cls50 = m.get("ap_by_bucket_cls") or {}
    cls75 = m.get("ap75_by_bucket_cls") or {}
    no_off = m.get("ap_by_bucket_cls_no_off") or {}
    row.update({
        "status": "done",
        OBJECTIVE: cls50.get("tiny"),
        "tiny_cls75": cls75.get("tiny"),
        "small_cls50": cls50.get("small"),
        "medium_cls50": cls50.get("medium"),
        "tiny_cls50_no_off": no_off.get("tiny"),
        "map50": round(m.get("map50", 0.0), 4),
        "map50_no_off": m.get("map50_no_off"),
        "map50_95": round(m.get("map50_95", 0.0), 4),
        "tiny_agn50": (m.get("ap_by_bucket") or {}).get("tiny"),
        "off_map50": (m.get("map50_per_class") or {}).get("off"),
        "params_m": (data.get("efficiency") or {}).get("params_m"),
    })
    return row


def write_leaderboard(spec: dict, rows: list) -> Path:
    path = stage_dir(spec) / "leaderboard.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: -(r[OBJECTIVE] if isinstance(r[OBJECTIVE], float) else -1))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return path


def resolve_noise(spec: dict, metric: str = OBJECTIVE) -> float:
    value = spec.get("noise_floor", 0.01)
    if isinstance(value, (int, float)):
        return max(float(value), 0.01)
    path = Path(_expand(value))
    if not path.is_absolute():
        path = ROOT / path
    if path.exists():
        floor = json.loads(path.read_text())
        if metric in floor and floor[metric].get("std") is not None:
            return max(float(floor[metric]["std"]), 0.01)
    return 0.01


def group_stats(rows: list) -> dict:
    groups = {}
    for r in rows:
        if r["status"] != "done":
            continue
        g = groups.setdefault(r["group"], {"n": 0, OBJECTIVE: [], "tiny_cls75": [], GUARD: []})
        g["n"] += 1
        for k in (OBJECTIVE, "tiny_cls75", GUARD):
            if isinstance(r[k], (int, float)):
                g[k].append(float(r[k]))

    def agg(vals):
        if not vals:
            return {"mean": None, "std": None}
        return {"mean": round(statistics.mean(vals), 4),
                "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0}

    return {name: {"n": g["n"], **{k: agg(g[k]) for k in (OBJECTIVE, "tiny_cls75", GUARD)}}
            for name, g in groups.items()}


def _stage_rows(stage: str, group: str) -> list:
    path = ROOT / "results" / "sweeps" / stage / "leaderboard.csv"
    if not path.exists():
        return []
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if r.get("group") != group or r.get("status") != "done":
                continue
            for k in (OBJECTIVE, "tiny_cls75", GUARD):
                r[k] = float(r[k]) if r.get(k) not in (None, "") else None
            rows.append(r)
    return rows


def reference_rows(spec: dict) -> list:
    """Rows from other stages: the ``reference`` group of ``reference_stage``, plus every
    ``stage:group`` listed in ``include_groups`` (e.g. seed 0 of a confirmed config)."""
    rows = []
    if spec.get("reference_stage"):
        rows += _stage_rows(spec["reference_stage"], spec.get("reference"))
    for item in spec.get("include_groups") or []:
        stage, group = item.split(":", 1)
        rows += _stage_rows(stage, group)
    return rows


def summarize(spec: dict, rows: list) -> dict:
    """Verdict per group against ``reference``.

    The objective defaults to class-aware tiny AP50. A stage may set
    ``objective: tiny_cls75`` (Phase 4); tiny AP50 then becomes a guard that may
    not drop by more than its own noise floor. mAP50 is always guarded.
    """
    stats = group_stats(rows + reference_rows(spec))
    objective = spec.get("objective", OBJECTIVE)
    noise = resolve_noise(spec, objective)
    noise50 = resolve_noise(spec, OBJECTIVE)
    ref_name = spec.get("reference")
    ref = stats.get(ref_name) if ref_name else None
    verdicts = {}
    for name, s in stats.items():
        if ref is None or name == ref_name or s[objective]["mean"] is None:
            verdicts[name] = "reference" if name == ref_name else "n/a"
            continue
        gain = s[objective]["mean"] - ref[objective]["mean"]
        guard_ok = s[GUARD]["mean"] >= ref[GUARD]["mean"] - GUARD_DROP
        if objective != OBJECTIVE:
            guard_ok &= s[OBJECTIVE]["mean"] >= ref[OBJECTIVE]["mean"] - noise50
        verdicts[name] = "keep" if gain > noise and guard_ok else (
            "guard_fail" if gain > noise else "no_gain")
    summary = {"stage": spec["stage"], "objective": objective, "noise": noise,
               "reference": ref_name, "groups": stats, "verdicts": verdicts}
    (stage_dir(spec) / "summary.json").write_text(json.dumps(summary, indent=2))
    if spec.get("writes_noise_floor") and ref is not None and ref["n"] >= 2:
        floor = {**ref, "stage": spec["stage"], "group": ref_name}
        (ROOT / "results" / "sweeps" / "noise_floor.json").write_text(json.dumps(floor, indent=2))
    return summary


def collect_rows(spec: dict, statuses: dict | None = None) -> list:
    statuses = statuses or {}
    return [row_for(r, spec, statuses.get(r["name"], "pending")) for r in spec["runs"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sweep", type=Path)
    ap.add_argument("--gpu", default=os.environ.get("CUDA_DEVICE"),
                    help="Physical GPU index (CUDA_VISIBLE_DEVICES); omit on CPU")
    ap.add_argument("--only", nargs="*", default=None, help="Run names to run")
    ap.add_argument("--summary", action="store_true", help="Only rebuild leaderboard/summary")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    spec = load_sweep(args.sweep)
    sdir = stage_dir(spec)
    sdir.mkdir(parents=True, exist_ok=True)
    log_path = sdir / "sweep.log"

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    statuses = {}
    if not args.summary:
        for run in spec["runs"]:
            if args.only and run["name"] not in args.only:
                continue
            if args.dry_run:
                if run.get("external"):
                    log(f"DRY {run['name']}: external, trained by scripts/run_mamba_yolo.sh")
                else:
                    log("DRY " + " ".join(train_cmd(run, sdir / run["name"])))
                continue
            statuses[run["name"]] = run_one(run, spec, args.gpu, log)
            write_leaderboard(spec, collect_rows(spec, statuses))

    rows = collect_rows(spec, statuses)
    lb = write_leaderboard(spec, rows)
    summary = summarize(spec, rows)
    log(f"leaderboard: {lb}")
    log(json.dumps({"noise": summary["noise"], "verdicts": summary["verdicts"],
                    "groups": summary["groups"]}))


if __name__ == "__main__":
    main()
