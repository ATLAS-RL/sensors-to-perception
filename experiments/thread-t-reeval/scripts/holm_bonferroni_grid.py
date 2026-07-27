"""21-pair Holm--Bonferroni pairwise grid on per-method winner's-curse gaps.

Reproducibility artefact for the 5-D reward-weight space (Phase 1). Reads the
per-seed paired-offset reevaluation JSONs that back ``exp6_wc_gap_cis.csv`` and
``exp6_wc_post_fitness_cis.csv``, builds one per-seed gap array per
single-fidelity method, and emits every unordered pair (C(7,2) = 21) with a
Welch two-sided t-test p-value, Hedges' g effect size, and a Holm--Bonferroni
adjusted p-value.

STDLIB ONLY. No numpy, no scipy. Welch's t, Hedges' g, the Student-t survival
function (via the regularised incomplete beta, Lentz continued fraction), and
the Holm--Bonferroni step-down are all implemented here so the grid reproduces
without a scientific-Python stack. The Welch t-distribution p-value matches
``scipy.stats.ttest_ind(..., equal_var=False)`` to <1e-6; the per-seed gap
construction is byte-identical to ``bootstrap_gap_cis.per_seed_mean_gaps``
(mean over all protocol reeval reads per candidate: the two sub-seed-0 offset
reads plus the ``paired_offset_*.json`` sub-seed-1/2 reads, up to six).

Per-seed gap for candidate (method, seed):
    gap_i = mean over the available reeval reads' ["gap"] values
            (reevaluation.json, reevaluation_b.json, paired_offset_*.json).

Usage:
    ATLAS_ROOT=/path/to/workspace python scripts/holm_bonferroni_grid.py
    # writes figures/exp6_wc_holm_bonferroni.csv (21 rows) and prints the grid.
    # ATLAS_ROOT is the parent dir holding the experiment sub-projects; if unset,
    # it is inferred as the grandparent of this script's repo.

Output columns:
    method_a, method_b, delta_mean_gap_pp, hedges_g, raw_p, holm_p
``delta_mean_gap_pp`` is (mean_gap_a - mean_gap_b) * 100, in percentage points,
signed so a positive value means method_a has the larger gap.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from itertools import combinations
from pathlib import Path

# ---------------------------------------------------------------------------
# Data location. ATLAS_ROOT mirrors bootstrap_gap_cis.py / post_fitness_cis.py:
# it points at the workspace dir that holds the experiment sub-projects. If the
# env var is unset, infer it as the grandparent of this repo (scripts/ -> repo
# -> workspace), so the script runs from a checkout without extra configuration.
# ---------------------------------------------------------------------------
_env_root = os.environ.get("ATLAS_ROOT", "")
ATLAS = Path(_env_root) if _env_root else Path(__file__).resolve().parents[2]
PHASE1_FULL = ATLAS / "exp-1-cross-space-optimizer-comparison" / "tmp" / "phase1-full"

# The seven single-fidelity methods, in the canonical analyze_phase1 order.
# (hyperband_tpe and bohb are multi-fidelity and excluded from this grid; the
# 21-pair battery is the single-fidelity comparison the body claim rests on.)
METHODS_ORDER = [
    "ga",
    "random_search",
    "bayesian_opt",
    "cma_es",
    "extrinsic_only",
    "uniform",
    "hand_tuned",
]
METHOD_LABEL = {
    "ga": "GA",
    "random_search": "Random Search",
    "bayesian_opt": "BO-TPE",
    "cma_es": "CMA-ES",
    "extrinsic_only": "Extrinsic Only",
    "uniform": "Uniform",
    "hand_tuned": "Hand-tuned",
}

OUT = Path(__file__).resolve().parent.parent / "figures" / "exp6_wc_holm_bonferroni.csv"


# ---------------------------------------------------------------------------
# Per-seed gap arrays (byte-identical to bootstrap_gap_cis.per_seed_mean_gaps).
# ---------------------------------------------------------------------------
def per_seed_mean_gaps(method_dir: Path) -> list[float]:
    """For one method, the per-candidate mean gap over all protocol reeval reads
    (the two sub-seed-0 offset reads plus the ``paired_offset_*`` sub-seed-1/2
    reads, up to six per candidate)."""
    mean_gaps: list[float] = []
    for seed_dir in sorted(method_dir.glob("seed_*")):
        read_paths = [seed_dir / "reevaluation.json", seed_dir / "reevaluation_b.json"]
        read_paths += sorted(seed_dir.glob("paired_offset_*.json"))
        gaps = [float(json.loads(p.read_text())["gap"]) for p in read_paths if p.exists()]
        if gaps:
            mean_gaps.append(sum(gaps) / len(gaps))
    return mean_gaps


# ---------------------------------------------------------------------------
# Stdlib statistics.
# ---------------------------------------------------------------------------
def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _var(xs: list[float]) -> float:
    """Sample variance (ddof=1)."""
    n = len(xs)
    if n < 2:
        return 0.0
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / (n - 1)


def hedges_g(a: list[float], b: list[float]) -> float:
    """Hedges' g: small-sample-corrected Cohen's d. Positive means a > b."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    pooled = math.sqrt(((na - 1) * _var(a) + (nb - 1) * _var(b)) / (na + nb - 2))
    if pooled == 0:
        return 0.0
    d = (_mean(a) - _mean(b)) / pooled
    j = 1 - 3 / (4 * (na + nb) - 9)  # small-sample bias correction
    return d * j


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta (Lentz's method, NR style)."""
    MAXIT = 300
    EPS = 3.0e-12
    FPMIN = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


def betai(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_sf_two_sided(t: float, df: float) -> float:
    """Two-sided p-value for Student-t: P(|T| >= |t|) with df degrees of freedom."""
    if df <= 0 or math.isnan(t):
        return float("nan")
    x = df / (df + t * t)
    # P(|T| > |t|) = I_{x}(df/2, 1/2)
    return betai(df / 2.0, 0.5, x)


def welch_t_p(a: list[float], b: list[float]) -> float:
    """Welch's unequal-variance two-sided t-test p-value (exact t-distribution)."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    va, vb = _var(a), _var(b)
    se2 = va / na + vb / nb
    if se2 == 0:
        return 1.0
    t = (_mean(a) - _mean(b)) / math.sqrt(se2)
    # Welch--Satterthwaite degrees of freedom.
    denom = (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
    if denom == 0:
        return 1.0
    df = se2 * se2 / denom
    return student_t_sf_two_sided(t, df)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm--Bonferroni step-down. Returns adjusted p-values (same order as input)."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        adj_i = min(1.0, (m - rank) * p_values[idx])
        running = max(running, adj_i)  # enforce monotonicity
        adj[idx] = running
    return adj


# ---------------------------------------------------------------------------
# Main.
# ---------------------------------------------------------------------------
def main() -> int:
    if not PHASE1_FULL.exists():
        print(f"[fatal] phase1-full data dir not found: {PHASE1_FULL}", file=sys.stderr)
        return 1

    gaps: dict[str, list[float]] = {}
    for m in METHODS_ORDER:
        arr = per_seed_mean_gaps(PHASE1_FULL / m)
        if not arr:
            print(f"[fatal] no per-seed gaps for method {m}", file=sys.stderr)
            return 1
        gaps[m] = arr
        print(f"[ok] {METHOD_LABEL[m]:16s} n={len(arr):2d} "
              f"mean_gap={_mean(arr) * 100:+.2f} pp")

    methods = [m for m in METHODS_ORDER if m in gaps]
    entries: list[dict] = []
    raw_ps: list[float] = []
    for a, b in combinations(methods, 2):
        ga_, gb_ = gaps[a], gaps[b]
        delta_pp = (_mean(ga_) - _mean(gb_)) * 100.0
        g = hedges_g(ga_, gb_)
        p = welch_t_p(ga_, gb_)
        entries.append({"a": a, "b": b, "delta_pp": delta_pp, "g": g, "p": p})
        raw_ps.append(p if not math.isnan(p) else 1.0)

    holm_ps = holm_bonferroni(raw_ps)
    for e, hp in zip(entries, holm_ps):
        e["holm_p"] = hp

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method_a", "method_b", "delta_mean_gap_pp",
                    "hedges_g", "raw_p", "holm_p"])
        for e in entries:
            w.writerow([
                METHOD_LABEL[e["a"]],
                METHOD_LABEL[e["b"]],
                f"{e['delta_pp']:+.2f}",
                f"{e['g']:+.3f}",
                f"{e['p']:.3e}",
                f"{e['holm_p']:.3e}",
            ])

    print(f"\nWrote {len(entries)} rows to {OUT}\n")
    print(f"{'A':16s} {'B':16s} {'dGap(pp)':>9s} {'g':>7s} "
          f"{'raw_p':>10s} {'holm_p':>10s} {'<.05?':>6s}")
    for e in sorted(entries, key=lambda x: x["holm_p"]):
        sig = "yes" if e["holm_p"] < 0.05 else ""
        print(f"{METHOD_LABEL[e['a']]:16s} {METHOD_LABEL[e['b']]:16s} "
              f"{e['delta_pp']:+9.2f} {e['g']:+7.3f} "
              f"{e['p']:10.3e} {e['holm_p']:10.3e} {sig:>6s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
