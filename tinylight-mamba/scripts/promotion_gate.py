#!/usr/bin/env python3
"""Decide whether a candidate may take the 100-epoch slot or unlock sevss_neck.

Win rule: tiny AP50 >= B0 tiny + 0.02 and params within ±5% of B0.
sevss_neck / AS-NWD train only when shallow_lgh or gmsppf clears the tiny-AP bar.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def decision(
    b0_tiny: float | None,
    candidate_tiny: float | None,
    candidate_params_m: float | None,
    b0_params_m: float = 2.54,
    tiny_margin: float = 0.02,
    param_tol: float = 0.05,
) -> str:
    if b0_tiny is None or candidate_tiny is None:
        return "wait"
    gain = candidate_tiny - b0_tiny
    if candidate_params_m is None:
        param_ok = False
    else:
        param_ok = abs(candidate_params_m - b0_params_m) / b0_params_m <= param_tol
    if gain >= tiny_margin and param_ok:
        return "promote"
    if gain >= tiny_margin and not param_ok:
        return "gain_over_budget"
    return "no_gain"


def _tiny(path: Path) -> tuple[float | None, float | None]:
    if not path.is_file():
        return None, None
    data = json.loads(path.read_text())
    metrics = data.get("metrics") or data
    buckets = metrics.get("ap_by_bucket") or {}
    tiny = buckets.get("tiny")
    params = (data.get("efficiency") or {}).get("params_m")
    return tiny, params


def main() -> None:
    parser = argparse.ArgumentParser(description="Promotion gate for candidate models")
    parser.add_argument("--b0-metrics", type=str, required=True)
    parser.add_argument("--candidate-metrics", type=str, nargs="*", default=[])
    parser.add_argument("--names", type=str, nargs="*", default=[])
    args = parser.parse_args()

    b0_tiny, b0_params = _tiny(Path(args.b0_metrics))
    print(f"b0_tiny={b0_tiny} b0_params_m={b0_params}")
    if b0_tiny is None:
        print("wait: B0 tiny AP missing")
        sys.exit(0)

    unlock_neck = False
    for name, raw in zip(args.names, args.candidate_metrics):
        tiny, params = _tiny(Path(raw))
        verdict = decision(b0_tiny, tiny, params, b0_params_m=b0_params or 2.54)
        print(f"{name}: tiny={tiny} params_m={params} -> {verdict}")
        if name in ("shallow_lgh", "gmsppf") and verdict in ("promote", "gain_over_budget"):
            unlock_neck = True
    print(f"sevss_neck={'train' if unlock_neck else 'skip'}")


if __name__ == "__main__":
    main()
