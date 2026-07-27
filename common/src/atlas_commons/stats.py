"""Statistical helpers shared across atlas-rl experiments.

Non-parametric tests, effect sizes, BCa bootstrap CIs, and multiple-comparison
corrections suitable for small-sample (n=5..25) RL seed comparisons. Names are
kept aligned with the historical ``src/analysis/statistics.py`` modules so
import sites in exp-0/2/3/4 carry over verbatim.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats


def bootstrap_ci(
    data: Sequence[float],
    n_boot: int = 10000,
    ci: float = 0.95,
    statistic: Callable[[np.ndarray], float] = np.mean,
    seed: int = 42,
) -> Tuple[float, float]:
    """BCa bootstrap confidence interval.

    Uses the bias-corrected and accelerated method, which has better coverage
    than the percentile bootstrap on small samples.
    """
    rng = np.random.default_rng(seed)
    arr = np.asarray(data, dtype=float)
    n = len(arr)

    if n < 2:
        val = float(statistic(arr)) if n == 1 else float("nan")
        return (val, val)

    theta_hat = statistic(arr)

    boot_indices = rng.integers(0, n, size=(n_boot, n))
    boot_stats = np.array([statistic(arr[idx]) for idx in boot_indices])

    prop_less = np.mean(boot_stats < theta_hat)
    prop_less = np.clip(prop_less, 1e-10, 1.0 - 1e-10)
    z0 = stats.norm.ppf(prop_less)

    jackknife_stats = np.array([statistic(np.delete(arr, i)) for i in range(n)])
    jack_mean = np.mean(jackknife_stats)
    diffs = jack_mean - jackknife_stats
    a_hat_num = np.sum(diffs**3)
    a_hat_den = 6.0 * (np.sum(diffs**2)) ** 1.5
    a_hat = a_hat_num / a_hat_den if a_hat_den != 0 else 0.0

    alpha = 1.0 - ci
    z_alpha_lo = stats.norm.ppf(alpha / 2.0)
    z_alpha_hi = stats.norm.ppf(1.0 - alpha / 2.0)

    def _bca_percentile(z_alpha: float) -> float:
        numerator = z0 + z_alpha
        adjusted = z0 + numerator / (1.0 - a_hat * numerator)
        return float(stats.norm.cdf(adjusted) * 100.0)

    pct_lo = np.clip(_bca_percentile(z_alpha_lo), 0.0, 100.0)
    pct_hi = np.clip(_bca_percentile(z_alpha_hi), 0.0, 100.0)

    return (
        float(np.percentile(boot_stats, pct_lo)),
        float(np.percentile(boot_stats, pct_hi)),
    )


def kruskal_wallis_test(groups: Sequence[Sequence[float]]) -> Tuple[float, float]:
    """Kruskal-Wallis H-test (non-parametric ANOVA)."""
    arrays = [np.asarray(g, dtype=float) for g in groups]
    if len(arrays) < 2:
        return (0.0, 1.0)
    H, p = stats.kruskal(*arrays)
    return (float(H), float(p))


def wilcoxon_ranksum(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    """Wilcoxon rank-sum (Mann-Whitney U) for two independent samples."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    U, p = stats.mannwhitneyu(a_arr, b_arr, alternative="two-sided")
    return (float(U), float(p))


def paired_wilcoxon(
    a: Sequence[float],
    b: Sequence[float],
    alternative: str = "two-sided",
) -> Tuple[float, float]:
    """Wilcoxon signed-rank test for paired samples."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"paired_wilcoxon: shape mismatch {a_arr.shape} vs {b_arr.shape}")
    W, p = stats.wilcoxon(a_arr, b_arr, alternative=alternative)
    return (float(W), float(p))


def cohens_d_hedges(a: Sequence[float], b: Sequence[float]) -> float:
    """Cohen's d with Hedges' g correction for small samples.

    Pooled SD with Bessel's correction. Positive => mean(a) > mean(b).
    """
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    n1, n2 = len(a_arr), len(b_arr)

    if n1 < 2 or n2 < 2:
        return 0.0

    mean_diff = np.mean(a_arr) - np.mean(b_arr)
    var1 = np.var(a_arr, ddof=1)
    var2 = np.var(b_arr, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

    if pooled_std == 0:
        return 0.0

    d = mean_diff / pooled_std
    df = n1 + n2 - 2
    correction = 1.0 - 3.0 / (4.0 * df - 1.0)
    return float(d * correction)


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """Cliff's delta non-parametric effect size in [-1, 1]."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    n1, n2 = len(a_arr), len(b_arr)

    if n1 == 0 or n2 == 0:
        return 0.0

    more = int(np.sum(a_arr[:, None] > b_arr[None, :]))
    less = int(np.sum(a_arr[:, None] < b_arr[None, :]))
    return float((more - less) / (n1 * n2))


def brown_forsythe(groups: Sequence[Sequence[float]]) -> Tuple[float, float]:
    """Brown-Forsythe test for equality of variances (median-centered Levene)."""
    arrays = [np.asarray(g, dtype=float) for g in groups]
    F, p = stats.levene(*arrays, center="median")
    return (float(F), float(p))


def bonferroni_correction(p_values: Sequence[float]) -> List[float]:
    """Bonferroni: multiply each p-value by the number of comparisons."""
    k = len(p_values)
    return [min(float(p) * k, 1.0) for p in p_values]


def holm_bonferroni_correction(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down correction (more powerful than Bonferroni)."""
    k = len(p_values)
    if k == 0:
        return []

    sorted_indices = np.argsort(p_values)
    sorted_p = np.array(p_values, dtype=float)[sorted_indices]

    corrected = np.zeros(k)
    cumulative_max = 0.0
    for rank, idx in enumerate(sorted_indices):
        adjusted = sorted_p[rank] * (k - rank)
        cumulative_max = max(cumulative_max, adjusted)
        corrected[idx] = min(cumulative_max, 1.0)
    return corrected.tolist()


def summarize_condition(
    values: Sequence[float],
    label: str = "",
    ci_level: float = 0.95,
) -> Dict[str, Any]:
    """Descriptive stats + bootstrap CI for one group."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)

    if n == 0:
        nan = float("nan")
        return {
            "label": label,
            "mean": nan,
            "std": nan,
            "median": nan,
            "iqr": nan,
            "min": nan,
            "max": nan,
            "n": 0,
            "ci_lower": nan,
            "ci_upper": nan,
        }

    ci_lower, ci_upper = bootstrap_ci(arr, ci=ci_level)
    q25, q75 = np.percentile(arr, [25, 75])

    return {
        "label": label,
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(arr)),
        "iqr": float(q75 - q25),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n": n,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
    }


def pairwise_comparison(
    groups: Dict[str, Sequence[float]],
    correction: str = "holm",
) -> List[Dict[str, Any]]:
    """All pairwise Mann-Whitney U + effect sizes, with multiple-comparison correction."""
    names = sorted(groups.keys())
    comparisons: List[Dict[str, Any]] = []
    raw_p_values: List[float] = []

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = np.asarray(groups[names[i]], dtype=float)
            b = np.asarray(groups[names[j]], dtype=float)

            U, p = wilcoxon_ranksum(a, b)
            d = cohens_d_hedges(a, b)
            delta = cliffs_delta(a, b)

            comparisons.append(
                {
                    "group_a": names[i],
                    "group_b": names[j],
                    "U": U,
                    "p_raw": p,
                    "cohens_d": d,
                    "cliffs_delta": delta,
                }
            )
            raw_p_values.append(p)

    if correction == "holm":
        corrected = holm_bonferroni_correction(raw_p_values)
    elif correction == "bonferroni":
        corrected = bonferroni_correction(raw_p_values)
    else:
        corrected = list(raw_p_values)

    for comp, p_corr in zip(comparisons, corrected):
        comp["p_corrected"] = p_corr

    return comparisons


def full_analysis(groups: Dict[str, Sequence[float]]) -> Dict[str, Any]:
    """Omnibus + pairwise + per-group summaries."""
    arrays = [np.asarray(v, dtype=float) for v in groups.values()]
    H, p_omnibus = kruskal_wallis_test(arrays)
    pairwise = pairwise_comparison(groups, correction="holm")
    summaries = {
        name: summarize_condition(np.asarray(values, dtype=float), label=name)
        for name, values in groups.items()
    }
    return {
        "omnibus": {"H": H, "p": p_omnibus},
        "pairwise": pairwise,
        "summaries": summaries,
        "significant": p_omnibus < 0.05,
        "n_groups": len(groups),
        "n_comparisons": len(pairwise),
    }
