import numpy as np
import pytest

from exp6.analysis.floor_lifting import floor_lifting_table
from exp6.analysis.statistics import (
    bootstrap_ci,
    hedges_g,
    holm_bonferroni,
    pairwise_stats,
    pearson_r,
    welch_t,
)


def test_bootstrap_ci_covers_mean():
    rng = np.random.default_rng(0)
    vals = rng.normal(loc=0.5, scale=0.1, size=30)
    mean, lo, hi = bootstrap_ci(vals, n_boot=2000, rng=rng)
    assert lo <= mean <= hi
    assert 0.4 < mean < 0.6


def test_hedges_g_positive():
    a = [0.6] * 10
    b = [0.4] * 10
    # Degenerate SD case: both arrays are constant, guard returns 0.
    assert hedges_g(a, b) == 0.0
    # With noise added, g should be strongly positive.
    rng = np.random.default_rng(0)
    a = 0.6 + 0.1 * rng.standard_normal(30)
    b = 0.4 + 0.1 * rng.standard_normal(30)
    g = hedges_g(a, b)
    assert g > 1.0


def test_welch_t_direction():
    rng = np.random.default_rng(1)
    a = rng.normal(0.7, 0.05, 25)
    b = rng.normal(0.5, 0.05, 25)
    t, p = welch_t(a, b)
    assert t > 0 and p < 1e-4


def test_holm_bonferroni_ordering():
    ps = [0.01, 0.02, 0.5, 0.9]
    adj = holm_bonferroni(ps)
    assert len(adj) == len(ps)
    # Adjusted p-values are monotone non-decreasing when sorted.
    assert all(a >= p for a, p in zip(adj, ps))


def test_pearson_r_perfect_anticorrelation():
    x = [0.2, 0.4, 0.6, 0.8]
    y = [-v for v in x]
    r, _ = pearson_r(x, y)
    assert r == pytest.approx(-1.0, abs=1e-6)


def test_pairwise_stats_against_reference():
    rng = np.random.default_rng(0)
    groups = {
        "baseline": rng.normal(0.5, 0.1, 20).tolist(),
        "a": rng.normal(0.7, 0.1, 20).tolist(),
        "b": rng.normal(0.6, 0.1, 20).tolist(),
    }
    rows = pairwise_stats(groups, reference="baseline")
    assert {r["a"] for r in rows} == {"a", "b"}
    # Adjusted p-values present and finite.
    for r in rows:
        assert 0.0 <= r["p_holm"] <= 1.0


def test_floor_lifting_r_is_uncoupled_association():
    # A genuinely anti-correlated treatment: high-baseline seeds do worse.
    base = {s: 0.2 + 0.05 * s for s in range(10)}  # rising baseline
    treat = {s: 0.7 - 0.05 * s for s in range(10)}  # falling treatment
    table = floor_lifting_table({"pixel_baseline": base, "tx": treat}, baseline="pixel_baseline")
    row = next(r for r in table if r["condition"] == "tx")
    assert row["r"] < -0.9
    assert row["delta_lower_half"] > row["delta_upper_half"]


def test_floor_lifting_coupled_artifact_quarantined():
    # A CONSTANT treatment carries no association with the baseline, yet
    # r(base, delta) ~ -1 because delta = const - base (the audit-F2 coupling
    # artifact; the pre-2026-07-12 code reported this as "floor-lifting").
    # The artifact value must land in r_coupled only, never in r.
    base = {s: 0.2 + 0.05 * s for s in range(10)}
    treat = {s: 0.5 for s in range(10)}
    table = floor_lifting_table({"pixel_baseline": base, "tx": treat}, baseline="pixel_baseline")
    row = next(r for r in table if r["condition"] == "tx")
    assert row["r_coupled"] < -0.9
    assert not row["r"] < -0.5  # nan or ~0 for a constant treatment
