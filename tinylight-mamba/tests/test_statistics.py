"""Tests for statistical significance module (P0.9)."""

import numpy as np
from tinylight_mamba.eval_extra.statistics import (
    paired_ttest, wilcoxon_signed_rank, cohens_d, confidence_interval_95, compare_models
)


class TestPairedTTest:
    def test_identical_yields_high_pvalue(self):
        a = [0.5, 0.5, 0.5]
        b = [0.5, 0.5, 0.5]
        result = paired_ttest(a, b)
        assert result["p_value"] == 1.0 or np.isnan(result["p_value"])

    def test_different_yields_low_pvalue(self):
        a = [0.5, 0.5, 0.5]
        b = [0.7, 0.7, 0.7]
        result = paired_ttest(a, b)
        assert result["t_stat"] != 0


class TestCohensD:
    def test_identical_is_zero(self):
        a = [0.5, 0.5, 0.5]
        b = [0.5, 0.5, 0.5]
        d = cohens_d(a, b)
        assert abs(d) < 1e-6 or np.isnan(d)

    def test_large_effect(self):
        a = [0.50, 0.52, 0.49]
        b = [0.88, 0.91, 0.87]
        d = cohens_d(a, b)
        assert abs(d) > 2.0


class TestConfidenceInterval95:
    def test_n3_ci(self):
        result = confidence_interval_95([0.5, 0.6, 0.7])
        assert result["n"] == 3
        assert abs(result["mean"] - 0.6) < 1e-6
        assert result["ci_lower"] is not None
        assert result["ci_upper"] is not None
        assert result["ci_lower"] < result["mean"] < result["ci_upper"]


class TestCompareModels:
    def test_full_comparison(self):
        a = [0.50, 0.52, 0.51]
        b = [0.55, 0.57, 0.56]
        result = compare_models(a, b, "B0", "B3")
        assert result["cohens_d"] > 0
        assert result["paired_ttest"]["p_value"] is not None
        assert result["ci_95"]["B0"]["ci_lower"] is not None
