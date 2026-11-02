"""Param/FLOPs matched-capacity verification (P0.3).

B1 (AttentionGate) and B2 (ConvGate) MUST be within ±5% params of B3 (SSG)
at the same scale, as pre-registered in the Research Contract.

This script auto-tunes B1's reduction_ratio and B2's channel width
via binary search to achieve matched-capacity.

If after max iterations the tolerance is still not met, it reports
the actual numbers rather than silently passing.
"""

import json
import math
from pathlib import Path

import torch


def count_params(module):
    return sum(p.numel() for p in module.parameters())


def auto_match_attention_gate(ref_params, channels, max_iter=20, tol=0.05):
    """Binary search reduction_ratio to match AttentionGate params to SSG.

    Args:
        ref_params: target param count (from SSG)
        channels: feature channels at the scale
        max_iter: maximum binary search iterations
        tol: tolerance fraction (0.05 = ±5%)

    Returns:
        (reduction_ratio, actual_params, delta_pct, converged)
    """
    from tinylight_mamba.modules.attn_gate import AttentionGate

    lo, hi = 2, 64
    best_ratio, best_delta = 4, float("inf")

    for _ in range(max_iter):
        ratio = (lo + hi) // 2
        gate = AttentionGate(channels=channels, reduction_ratio=ratio)
        params = count_params(gate)
        delta = abs(params - ref_params) / max(ref_params, 1)

        if delta < best_delta:
            best_ratio, best_delta = ratio, delta

        if delta <= tol:
            return ratio, params, delta * 100, True

        if params > ref_params:
            lo = ratio + 1
        else:
            hi = ratio - 1

        if lo > hi:
            break

    gate = AttentionGate(channels=channels, reduction_ratio=best_ratio)
    params = count_params(gate)
    delta = abs(params - ref_params) / max(ref_params, 1)
    return best_ratio, params, delta * 100, delta <= tol


def auto_match_conv_gate(ref_params, channels, max_iter=20, tol=0.05):
    """Binary search hidden_channels to match ConvGate params to SSG.

    Returns:
        (hidden_channels, actual_params, delta_pct, converged)
    """
    from tinylight_mamba.modules.conv_gate import ConvGate

    lo, hi = channels // 8, channels * 4
    best_hidden, best_delta = channels, float("inf")

    for _ in range(max_iter):
        hidden = (lo + hi) // 2
        hidden = max(1, hidden)
        gate = ConvGate(channels=channels, hidden_channels=hidden)
        params = count_params(gate)
        delta = abs(params - ref_params) / max(ref_params, 1)

        if delta < best_delta:
            best_hidden, best_delta = hidden, delta

        if delta <= tol:
            return hidden, params, delta * 100, True

        if params > ref_params:
            hi = hidden - 1
        else:
            lo = hidden + 1

        if lo > hi:
            break

    gate = ConvGate(channels=channels, hidden_channels=best_hidden)
    params = count_params(gate)
    delta = abs(params - ref_params) / max(ref_params, 1)
    return best_hidden, params, delta * 100, delta <= tol


def run_check(scale="p3", channels=None, d_state=64, d_conv=4, expand=2):
    """Run the full matched-capacity check for a given scale.

    Args:
        scale: backbone scale name (for labeling only)
        channels: feature channels at this scale
        d_state, d_conv, expand: SSG hyperparams

    Returns:
        dict with report
    """
    if channels is None:
        # YOLO26n channel map (must match registry.SCALE_CHANNELS_NANO)
        channels = {"p2": 64, "p3": 128, "p4": 128, "p5": 256}.get(scale, 64)

    from tinylight_mamba.modules.ssg import SelectiveScanGate

    ssg = SelectiveScanGate(
        d_model=channels, d_state=d_state, d_conv=d_conv, expand=expand
    )
    ref_params = count_params(ssg)

    attn_ratio, attn_params, attn_delta, attn_ok = auto_match_attention_gate(
        ref_params, channels
    )
    conv_hidden, conv_params, conv_delta, conv_ok = auto_match_conv_gate(
        ref_params, channels
    )

    report = {
        "scale": scale,
        "channels": channels,
        "ssg_params": ref_params,
        "tolerance": "±5%",
        "b1_attention_gate": {
            "reduction_ratio": attn_ratio,
            "params": attn_params,
            "delta_pct": round(attn_delta, 2),
            "within_tolerance": attn_ok,
        },
        "b2_conv_gate": {
            "hidden_channels": conv_hidden,
            "params": conv_params,
            "delta_pct": round(conv_delta, 2),
            "within_tolerance": conv_ok,
        },
        "both_passed": attn_ok and conv_ok,
    }
    return report


def main():
    report_path = Path("results/param_flop_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)

    results = {}
    for scale, channels in [("p2", 64), ("p3", 64), ("p4", 128), ("p5", 256)]:
        report = run_check(scale=scale, channels=channels)
        results[scale] = report

        attn_ok = report["b1_attention_gate"]["within_tolerance"]
        conv_ok = report["b2_conv_gate"]["within_tolerance"]
        status = "PASS" if (attn_ok and conv_ok) else "FAIL"
        a_ratio = report["b1_attention_gate"]["reduction_ratio"]
        c_hidden = report["b2_conv_gate"]["hidden_channels"]
        a_d = report["b1_attention_gate"]["delta_pct"]
        c_d = report["b2_conv_gate"]["delta_pct"]

        print(f"[{scale:3s}] SSG params={report['ssg_params']:>10d}  "
              f"B1(r={a_ratio},p={report['b1_attention_gate']['params']:>10d},Δ={a_d:5.1f}%)  "
              f"B2(h={c_hidden},p={report['b2_conv_gate']['params']:>10d},Δ={c_d:5.1f}%)  "
              f"[{status}]")

    all_pass = all(r["both_passed"] for r in results.values())
    summary = {
        "title": "Matched Capacity Check — B1/B2 vs B3 (SSG)",
        "tolerance": "±5%",
        "overall_pass": all_pass,
        "scales": results,
    }
    report_path.write_text(json.dumps(summary, indent=2))
    print(f"\nReport saved to {report_path}")
    print(f"Overall: {'ALL PASSED' if all_pass else 'SOME FAILED'}")

    if not all_pass:
        print("WARNING: Not all scales passed matched-capacity check!")
        print("Do NOT use B1/B2 as evidence without manual review.")


if __name__ == "__main__":
    main()
