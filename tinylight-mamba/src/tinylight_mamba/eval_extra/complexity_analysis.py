"""Complexity analysis — theoretical Big-O for Conv, Attention, Selective Scan (P0.12).

Compares the asymptotic complexity of three context-mixing mechanisms
at typical feature map sizes from YOLO26 backbone scales.

References:
  Implementation Plan Mục 23
  Research Plan Mục 6.3 (architecture rationale)
"""

def theoretical_complexity(H, W, C, kernel_size=3, d_state=64):
    N = H * W
    k = kernel_size

    conv_flops = k * k * N * C * C
    attn_flops = N * N * C
    ss_flops = N * C * d_state

    return {
        "input": {"H": H, "W": W, "N": N, "C": C},
        "conv": {
            "formula": f"O(k²·H·W·C²) = O({k}²·{N}·{C}²)",
            "flops_order": conv_flops,
        },
        "self_attention": {
            "formula": f"O((H·W)²·C) = O({N}²·{C})",
            "flops_order": attn_flops,
        },
        "selective_scan": {
            "formula": f"O(H·W·C·d_state) = O({N}·{C}·{d_state})",
            "flops_order": ss_flops,
        },
    }


def generate_report(output_path="docs/complexity_analysis.md"):
    scales = [
        ("P2", 160, 160, 64),
        ("P3", 80, 80, 128),
        ("P4", 40, 40, 256),
        ("P5", 20, 20, 512),
    ]

    lines = [
        "# Complexity Analysis — Conv vs Attention vs Selective Scan",
        "",
        "| Scale | H×W | N | C | Conv O(k²·N·C²) | Self-Attn O(N²·C) | SelectiveScan O(N·C·d_state) | Ratio Attn/SS |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for name, H, W, C in scales:
        r = theoretical_complexity(H, W, C)
        c_conv = r["conv"]["flops_order"]
        c_attn = r["self_attention"]["flops_order"]
        c_ss = r["selective_scan"]["flops_order"]
        ratio = c_attn / c_ss if c_ss > 0 else float("inf")
        lines.append(
            f"| {name} | {H}×{W} | {r['input']['N']} | {C} | "
            f"{c_conv:.1e} | {c_attn:.1e} | {c_ss:.1e} | "
            f"{ratio:.0f}x |"
        )

    lines.append("")
    lines.append("**Key insight**: Selective Scan is O(N·C·d_state), linear in N,")
    lines.append("while Self-Attention is O(N²·C), quadratic in N. For P2 (N=25600),")
    lines.append("the ratio is already substantial; for larger inputs, the gap widens.")
    lines.append("")
    lines.append("Conv operates in O(k²·N·C²) which is linear in N but quadratic")
    lines.append("in C, so it depends on channel depth vs spatial size.")

    content = "\n".join(lines)
    if output_path:
        from pathlib import Path
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(content)
    return content
