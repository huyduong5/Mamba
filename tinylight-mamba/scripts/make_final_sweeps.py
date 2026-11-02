#!/usr/bin/env python3
"""Write the B4 sweep files (100 epochs x 3 seeds) from results/sweeps/bl_recipes.json.

One file per model, configs/sweeps/bl_final_<model>.yaml, with the imgsz chosen in B3 and
the batch used in screening (YOLO12n and Mamba-YOLO-T run at batch 4). Mamba-YOLO-T runs
are external (scripts/run_mamba_yolo.sh). Prints a per-GPU plan of --only run lists.

Usage: python scripts/make_final_sweeps.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = "/mnt/data8tb/huydq/datasets/bosch/data_tune.yaml"
BATCH = {"yolo12n": 4, "mamba_t": 2}  # Mamba-YOLO-T OOMs at batch 4 and 1536
# Peak GPU_mem at imgsz 1536 batch 8 from the B1 probe, plus headroom; 1280 needs ~0.7x.
MIN_FREE_1536 = {"yolov8n": 8000, "yolov9t": 9000, "yolov10n": 10500, "yolo11n": 9000, "yolo12n": 9000}


def sweep_text(model: str, imgsz: int) -> str:
    external = model == "mamba_t"
    batch = BATCH.get(model, 8)
    min_free = 11000 if external else int(MIN_FREE_1536.get(model, 9000) * (1.0 if imgsz == 1536 else 0.8))
    lines = [
        f"# B4 final arm for {model}: imgsz {imgsz} (chosen on val in B3, results/sweeps/bl_recipes.json),",
        f"# 100 epochs x 3 seeds on train_tune, best.pt on val_seq. Batch {batch}.",
        f"stage: bl_final_{model}",
        f"reference: {model}_100ep",
        "base:",
    ]
    if external:
        lines += ["  external: true", f"  imgsz: {imgsz}", f"  batch: {batch}"]
    else:
        lines += [
            f"  config: configs/model/baselines/{model}.yaml",
            f"  data_yaml: {DATA}",
            "  epochs: 100",
            f"  batch: {batch}",
            f"  eval_batch: {batch}",
            f"  imgsz: {imgsz}",
            f"  train_min_free_mib: {min_free}",
        ]
    lines.append("runs:")
    for seed in (0, 1, 2):
        lines.append(f"  - {{name: {model}_100ep_s{seed}, group: {model}_100ep, seed: {seed}}}")
    return "\n".join(lines) + "\n"


def main() -> None:
    recipes = json.loads((ROOT / "results" / "sweeps" / "bl_recipes.json").read_text())["models"]
    for model, d in recipes.items():
        if d.get("imgsz") is None:
            print(f"{model}: no recipe ({d.get('reason')}), skipped")
            continue
        path = ROOT / "configs" / "sweeps" / f"bl_final_{model}.yaml"
        path.write_text(sweep_text(model, d["imgsz"]))
        print(f"wrote {path.name}: imgsz {d['imgsz']}")


if __name__ == "__main__":
    main()
