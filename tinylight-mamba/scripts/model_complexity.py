#!/usr/bin/env python3
"""Parameters and GFLOPs at 640x640 for checkpoints, the way the papers report them.

Runs in either env (Ultralytics 8.4 or the Mamba-YOLO 8.2 fork). Merges into
results/final_test/complexity.json keyed by "<stage>/<run>".

Usage: python scripts/model_complexity.py <stage>/<run>=<best.pt> [...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    out = ROOT / "results" / "final_test" / "complexity.json"
    data = json.loads(out.read_text()) if out.exists() else {}
    for item in sys.argv[1:]:
        key, weights = item.split("=", 1)
        model = YOLO(weights).model
        data[key] = {
            "params": int(sum(p.numel() for p in model.parameters())),
            "gflops_640": round(float(get_flops(model, 640)), 2),
        }
        print(key, data[key])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
