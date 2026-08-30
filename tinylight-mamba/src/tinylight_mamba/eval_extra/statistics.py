"""Statistical significance testing (P0.9).

Paired t-test, Wilcoxon signed-rank, Cohen's d effect size.
For n=3 (minimum registered), Cohen's d + 95% CI are primary evidence;
p_value is supplementary only.
"""

import numpy as np
from scipy import stats


def paired_ttest(scores_a, scores_b):
    a = np.array(scores_a, dtype=float)
    b = np.array(scores_b, dtype=float)
    assert len(a) == len(b), "Paired test requires equal number of observations"
    if len(a) < 2:
        return {"test": "paired_ttest", "t_stat": None, "p_value": None, "n": len(a)}
    t_stat, p_value = stats.ttest_rel(a, b)
    return {"test": "paired_ttest", "t_stat": float(t_stat), "p_value": float(p_value), "n": len(a)}


def wilcoxon_signed_rank(scores_a, scores_b):
    a = np.array(scores_a, dtype=float)
    b = np.array(scores_b, dtype=float)
    assert len(a) == len(b), "Paired test requires equal number of observations"
    if len(a) < 3:
        return {
            "test": "wilcoxon_signed_rank",
            "statistic": None,
            "p_value": None,
            "n": len(a),
            "warning": "n < 3: Wilcoxon requires at least 3 pairs",
        }
    try:
        stat, p_value = stats.wilcoxon(a, b)
        return {"test": "wilcoxon_signed_rank", "statistic": float(stat), "p_value": float(p_value), "n": len(a)}
    except Exception:
        return {"test": "wilcoxon_signed_rank", "statistic": None, "p_value": None, "n": len(a), "error": "all zero differences"}


def cohens_d(scores_a, scores_b):
    a = np.array(scores_a, dtype=float)
    b = np.array(scores_b, dtype=float)
    diff = np.mean(b) - np.mean(a)
    var_a = np.var(a, ddof=1)
    var_b = np.var(b, ddof=1)
    pooled_std = np.sqrt((var_a + var_b) / 2)
    if pooled_std < 1e-10:
        return float("nan")
    return float(diff / pooled_std)


def confidence_interval_95(scores):
    arr = np.array(scores, dtype=float)
    n = len(arr)
    if n < 2:
        return {"mean": float(arr[0]) if n > 0 else None, "ci_lower": None, "ci_upper": None}
    mean = np.mean(arr)
    sem = np.std(arr, ddof=1) / np.sqrt(n)
    ci = stats.t.interval(0.95, df=n - 1, loc=mean, scale=sem)
    return {"mean": float(mean), "ci_lower": float(ci[0]), "ci_upper": float(ci[1]), "n": n}


def compare_models(scores_a, scores_b, name_a="model_a", name_b="model_b"):
    d = cohens_d(scores_a, scores_b)
    d_interpretation = (
        "negligible" if abs(d) < 0.2 else
        "small" if abs(d) < 0.5 else
        "medium" if abs(d) < 0.8 else
        "large"
    )
    return {
        "comparison": f"{name_a} vs {name_b}",
        "cohens_d": d,
        "cohens_d_interpretation": d_interpretation,
        "paired_ttest": paired_ttest(scores_a, scores_b),
        "wilcoxon": wilcoxon_signed_rank(scores_a, scores_b),
        "ci_95": {
            name_a: confidence_interval_95(scores_a),
            name_b: confidence_interval_95(scores_b),
        },
    }
