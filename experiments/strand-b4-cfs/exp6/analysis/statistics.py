"""Bootstrap CIs, Hedges' g, Welch t-test, Holm-Bonferroni, Pearson r.

Ported from exp-1 conventions; kept dependency-light (numpy + scipy only).
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 10000,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> Tuple[float, float, float]:
    """Bootstrap percentile CI on the mean. Returns (mean, lo, hi)."""
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return 0.0, 0.0, 0.0
    rng = rng or np.random.default_rng(0)
    boot = rng.choice(x, size=(n_boot, x.size), replace=True).mean(axis=1)
    lo = float(np.percentile(boot, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boot, 100.0 * (1.0 - alpha / 2.0)))
    return float(x.mean()), lo, hi


def hedges_g(a: Sequence[float], b: Sequence[float]) -> float:
    """Hedges' g: Cohen's d with small-sample correction."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2 or b.size < 2:
        return 0.0
    na, nb = a.size, b.size
    sa, sb = a.std(ddof=1), b.std(ddof=1)
    sp_num = (na - 1) * sa**2 + (nb - 1) * sb**2
    sp = np.sqrt(sp_num / (na + nb - 2)) if na + nb > 2 else 0.0
    # Guard against degenerate variance (e.g. constant inputs) where sp is
    # numerically tiny but nonzero.
    if sp <= 1e-9:
        return 0.0
    d = (a.mean() - b.mean()) / sp
    j = 1.0 - 3.0 / (4.0 * (na + nb) - 9.0)
    return float(j * d)


def welch_t(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    """Welch's two-sample t-test. Returns (t, two-sided p)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2 or b.size < 2:
        return 0.0, 1.0
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return float(t), float(p)


def holm_bonferroni(pvalues: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjustment for family-wise error control."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = p.size
    if m == 0:
        return []
    order = np.argsort(p)
    adj = np.zeros_like(p)
    running_max = 0.0
    for rank, idx in enumerate(order):
        factor = m - rank
        val = min(1.0, factor * p[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def pearson_r(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3 or y.size < 3:
        return 0.0, 1.0
    r, p = stats.pearsonr(x, y)
    return float(r), float(p)


def pairwise_stats(groups: Dict[str, Sequence[float]], reference: str | None = None) -> List[Dict]:
    """Pairwise Hedges' g + Welch-t + Holm-adjusted p.

    If reference is set, only compare each group to the reference. Otherwise
    compute the full triangle.
    """
    names = list(groups.keys())
    rows: List[Dict] = []
    if reference is not None and reference in groups:
        others = [n for n in names if n != reference]
        for other in others:
            a, b = groups[other], groups[reference]
            g = hedges_g(a, b)
            t, p = welch_t(a, b)
            rows.append({"a": other, "b": reference, "g": g, "t": t, "p": p})
    else:
        for i, a_name in enumerate(names):
            for b_name in names[i + 1 :]:
                a, b = groups[a_name], groups[b_name]
                g = hedges_g(a, b)
                t, p = welch_t(a, b)
                rows.append({"a": a_name, "b": b_name, "g": g, "t": t, "p": p})
    adj = holm_bonferroni([r["p"] for r in rows])
    for r, ap in zip(rows, adj):
        r["p_holm"] = ap
    return rows
