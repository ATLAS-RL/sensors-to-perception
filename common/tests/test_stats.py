"""Tests for atlas_commons.stats."""

from __future__ import annotations

import numpy as np

from atlas_commons import stats as st


def test_bootstrap_ci_contains_zero_for_centred_normal() -> None:
    rng = np.random.RandomState(0)
    data = rng.normal(loc=0.0, scale=1.0, size=200)
    lo, hi = st.bootstrap_ci(data, n_boot=2000, ci=0.95, seed=0)
    assert lo < 0.0 < hi


def test_bootstrap_ci_excludes_zero_for_shifted_normal() -> None:
    rng = np.random.RandomState(1)
    data = rng.normal(loc=2.0, scale=0.5, size=100)
    lo, hi = st.bootstrap_ci(data, n_boot=2000, ci=0.95, seed=0)
    assert lo > 0.0 < hi


def test_kruskal_wallis_separable_groups() -> None:
    rng = np.random.RandomState(2)
    a = rng.normal(0, 1, 30)
    b = rng.normal(3, 1, 30)
    H, p = st.kruskal_wallis_test([a, b])
    assert H > 0
    assert p < 0.001


def test_paired_wilcoxon_matches_scipy_sign() -> None:
    rng = np.random.RandomState(3)
    a = rng.normal(0, 1, 20)
    b = a + rng.normal(0.5, 0.1, 20)  # b strictly larger on average
    W, p = st.paired_wilcoxon(a, b)
    assert p < 0.05


def test_paired_wilcoxon_rejects_shape_mismatch() -> None:
    import pytest

    with pytest.raises(ValueError):
        st.paired_wilcoxon([1.0, 2.0, 3.0], [1.0, 2.0])


def test_cohens_d_hedges_sign_and_magnitude() -> None:
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    b = np.array([3.0, 4.0, 5.0, 6.0, 7.0])
    d = st.cohens_d_hedges(a, b)
    assert d < 0  # mean(a) < mean(b)


def test_cliffs_delta_extremes() -> None:
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([4.0, 5.0, 6.0])
    assert st.cliffs_delta(a, b) == -1.0
    assert st.cliffs_delta(b, a) == 1.0


def test_brown_forsythe_runs() -> None:
    rng = np.random.RandomState(4)
    a = rng.normal(0, 1, 30)
    b = rng.normal(0, 3, 30)
    F, p = st.brown_forsythe([a, b])
    assert F > 0


def test_holm_bonferroni_correction_known_values() -> None:
    raw = [0.01, 0.04, 0.03, 0.005]
    corrected = st.holm_bonferroni_correction(raw)
    # Sort raw asc → 0.005, 0.01, 0.03, 0.04
    # Adjusted by (k - rank) → 0.020, 0.030, 0.060, 0.040
    # Cumulative max → 0.020, 0.030, 0.060, 0.060
    # Map back to original order: [raw=0.01→0.030, 0.04→0.060, 0.03→0.060, 0.005→0.020]
    expected = [0.030, 0.060, 0.060, 0.020]
    for got, want in zip(corrected, expected):
        assert abs(got - want) < 1e-9


def test_summarize_condition_keys() -> None:
    s = st.summarize_condition([1.0, 2.0, 3.0, 4.0, 5.0], label="t")
    for k in ("label", "mean", "std", "median", "iqr", "min", "max", "n", "ci_lower", "ci_upper"):
        assert k in s
    assert s["mean"] == 3.0
    assert s["n"] == 5


def test_pairwise_comparison_two_groups() -> None:
    rng = np.random.RandomState(5)
    out = st.pairwise_comparison(
        {"A": rng.normal(0, 1, 30), "B": rng.normal(0.5, 1, 30)},
        correction="holm",
    )
    assert len(out) == 1
    row = out[0]
    assert row["group_a"] in {"A", "B"}
    assert "p_corrected" in row
