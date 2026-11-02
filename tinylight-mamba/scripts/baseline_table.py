#!/usr/bin/env python3
"""Build the B5 baseline table from the one-time test results (results/final_test).

Every number comes from scripts/score_predictions.py (metrics_scorer.json for Ultralytics
models, metrics.json for Mamba-YOLO-T), so all rows share one predict path and one
matcher. model.val() mAP50 is added as a separate column where it exists.
Each model is compared with YOLO26n at the same input size: paired t-test over seeds
(seed i vs seed i) and Cohen's d from tinylight_mamba.eval_extra.statistics.

Usage: python scripts/baseline_table.py
Writes results/final_test/baseline_table.{json,md}.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import sweep  # noqa: E402
from tinylight_mamba.eval_extra.statistics import compare_models  # noqa: E402

FINAL = ROOT / "results" / "final_test"
REFERENCE = {1280: ("p6_b0_100ep", "YOLO26n"), 1536: ("p6_winner_100ep", "YOLO26n")}
METRICS = {
    "tiny_cls50": lambda m: (m.get("ap_by_bucket_cls") or {}).get("tiny"),
    "tiny_cls75": lambda m: (m.get("ap75_by_bucket_cls") or {}).get("tiny"),
    "small_cls50": lambda m: (m.get("ap_by_bucket_cls") or {}).get("small"),
    "medium_cls50": lambda m: (m.get("ap_by_bucket_cls") or {}).get("medium"),
    "map50": lambda m: m.get("map50"),
    "map50_no_off": lambda m: m.get("map50_no_off"),
    "map50_95": lambda m: m.get("map50_95"),
}
LABELS = {"yolov8n": "YOLOv8n", "yolov9t": "YOLOv9t", "yolov10n": "YOLOv10n", "yolo11n": "YOLO11n",
          "yolo12n": "YOLO12n", "mamba_t": "Mamba-YOLO-T"}


def seed_files(stage: str) -> list:
    spec = sweep.load_sweep(ROOT / "configs" / "sweeps" / f"{stage}.yaml")
    out = []
    for run in spec["runs"]:
        d = FINAL / stage / run["name"]
        scorer = d / "metrics_scorer.json" if (d / "metrics_scorer.json").exists() else None
        if scorer is None and (d / "metrics.json").exists():
            m = json.loads((d / "metrics.json").read_text())
            if (m.get("provenance") or {}).get("scored_by") == "scripts/score_predictions.py":
                scorer = d / "metrics.json"
        val_metrics = d / "metrics.json" if (d / "metrics.json").exists() else None
        out.append({"run": run["name"], "seed": run.get("seed", 0), "imgsz": run.get("imgsz"),
                    "scorer": scorer, "val": val_metrics})
    return out


def collect(stage: str) -> dict:
    rows = seed_files(stage)
    vals = {k: [] for k in METRICS}
    val_map50, eff = [], {}
    for r in sorted(rows, key=lambda r: r["seed"]):
        if r["scorer"] is None:
            continue
        d = json.loads(r["scorer"].read_text())
        for k, fn in METRICS.items():
            v = fn(d["metrics"])
            if v is not None:
                vals[k].append(float(v))
        eff = d.get("efficiency") or eff
        if r["val"] is not None and r["val"] != r["scorer"]:
            val_map50.append(float(json.loads(r["val"].read_text())["metrics"]["map50"]))
    imgsz = next((r["imgsz"] for r in rows if r["imgsz"]), None)
    return {"stage": stage, "imgsz": imgsz, "n": len(vals["tiny_cls50"]), "values": vals,
            "val_map50": val_map50, "efficiency": eff}


def mean_std(v):
    if not v:
        return None, None
    return round(statistics.mean(v), 4), round(statistics.stdev(v), 4) if len(v) > 1 else 0.0


def complexity(stage: str) -> dict:
    """params/GFLOPs at 640 from scripts/model_complexity.py (seed-0 checkpoint)."""
    path = FINAL / "complexity.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    for key, v in data.items():
        if key.startswith(f"{stage}/"):
            return v
    return {}


def build(models: dict) -> dict:
    refs = {size: collect(stage) for size, (stage, _) in REFERENCE.items()}
    table = []
    for label, stage in models.items():
        c = collect(stage)
        if c["n"] == 0:
            continue
        ref = refs.get(c["imgsz"])
        cx = complexity(stage)
        params = round(cx["params"] / 1e6, 3) if cx.get("params") else c["efficiency"].get("params_m")
        row = {"model": label, "stage": stage, "imgsz": c["imgsz"], "n": c["n"],
               "params_m": params, "gflops_640": cx.get("gflops_640") or c["efficiency"].get("gflops"),
               "ms_per_image": c["efficiency"].get("ms_per_image"),
               "val_api_map50": mean_std(c["val_map50"])}
        for k, v in c["values"].items():
            row[k] = mean_std(v)
            if ref and ref["n"] == len(v) == 3 and stage != ref["stage"]:
                cmp = compare_models(ref["values"][k], v, "yolo26n", label)
                row[f"{k}_vs_yolo26n"] = {
                    "delta": round(statistics.mean(v) - statistics.mean(ref["values"][k]), 4),
                    "p_paired_t": cmp["paired_ttest"].get("p_value"),
                    "cohens_d": cmp["cohens_d"],
                }
        table.append(row)
    return {"rows": table}


def markdown(result: dict) -> str:
    head = ("| Model | seeds | imgsz | params M | GFLOPs@640 | ms/img | tiny AP50 | tiny AP75 | small AP50 | "
            "medium AP50 | mAP50 | mAP50 no off | mAP50-95 | Δ tiny vs YOLO26n (p) |")
    lines = [head, "|" + "---|" * 14]
    for r in result["rows"]:
        def f(ms, n=r["n"]):
            if ms is None or ms[0] is None:
                return "—"
            return f"{ms[0]:.4f}" if n == 1 else f"{ms[0]:.4f} ± {ms[1]:.4f}"

        d = r.get("tiny_cls50_vs_yolo26n")
        dtxt = "—" if not d else f"{d['delta']:+.4f} (p={d['p_paired_t']:.3f})" if d["p_paired_t"] is not None else f"{d['delta']:+.4f}"
        lines.append(
            f"| {r['model']} | {r['n']} | {r['imgsz']} | {r['params_m']} | {r['gflops_640']} | {r['ms_per_image']} | "
            f"{f(r['tiny_cls50'])} | {f(r['tiny_cls75'])} | {f(r['small_cls50'])} | {f(r['medium_cls50'])} | "
            f"{f(r['map50'])} | {f(r['map50_no_off'])} | {f(r['map50_95'])} | {dtxt} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    models = {"YOLO26n (1280)": "p6_b0_100ep", "YOLO26n (1536)": "p6_winner_100ep"}
    for path in sorted((ROOT / "configs" / "sweeps").glob("bl_final_*.yaml")):
        key = path.stem.removeprefix("bl_final_")
        models[LABELS.get(key, key)] = path.stem
    result = build(models)
    FINAL.mkdir(parents=True, exist_ok=True)
    (FINAL / "baseline_table.json").write_text(json.dumps(result, indent=2))
    md = markdown(result)
    (FINAL / "baseline_table.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
