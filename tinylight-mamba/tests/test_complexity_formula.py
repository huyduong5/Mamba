"""Tests for complexity analysis formulas (P0.12)."""

import math
from tinylight_mamba.eval_extra.complexity_analysis import theoretical_complexity


class TestComplexity:
    def test_conv_basic(self):
        r = theoretical_complexity(10, 10, 64)
        expected = 3 * 3 * 100 * 64 * 64
        assert r["conv"]["flops_order"] == expected

    def test_attention_quadratic_in_N(self):
        r1 = theoretical_complexity(10, 10, 64)
        r2 = theoretical_complexity(20, 20, 64)
        ratio = r2["self_attention"]["flops_order"] / r1["self_attention"]["flops_order"]
        assert math.isclose(ratio, 16.0, rel_tol=0.01)

    def test_ss_linear_in_N(self):
        r1 = theoretical_complexity(10, 10, 64)
        r2 = theoretical_complexity(20, 20, 64)
        ratio = r2["selective_scan"]["flops_order"] / r1["selective_scan"]["flops_order"]
        assert math.isclose(ratio, 4.0, rel_tol=0.01)

    def test_attention_vs_ss_ratio(self):
        r = theoretical_complexity(160, 160, 64)
        ratio = r["self_attention"]["flops_order"] / r["selective_scan"]["flops_order"]
        assert ratio > 100

    def test_generate_report(self):
        from tinylight_mamba.eval_extra.complexity_analysis import generate_report
        content = generate_report(output_path=None)
        assert "Complexity Analysis" in content
        assert "P2" in content
        assert "P5" in content

    def test_all_scales(self):
        for H, W, C in [(160, 160, 64), (80, 80, 128), (40, 40, 256), (20, 20, 512)]:
            r = theoretical_complexity(H, W, C)
            assert r["selective_scan"]["flops_order"] > 0
            assert r["self_attention"]["flops_order"] > r["selective_scan"]["flops_order"]
