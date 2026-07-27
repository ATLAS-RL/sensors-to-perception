"""Tests for statistical analysis functions."""

import numpy as np
from atlas_commons import (
    bonferroni_correction,
    bootstrap_ci,
    cliffs_delta,
    cohens_d_hedges,
    kruskal_wallis_test,
    summarize_condition,
)


class TestBootstrapCI:
    def test_ci_contains_mean(self):
        data = [1.0, 2.0, 3.0, 4.0, 5.0]
        lower, upper = bootstrap_ci(data)
        mean = np.mean(data)
        assert lower <= mean <= upper

    def test_narrow_ci_for_constant(self):
        data = [5.0, 5.0, 5.0, 5.0, 5.0]
        lower, upper = bootstrap_ci(data)
        assert abs(lower - 5.0) < 0.01
        assert abs(upper - 5.0) < 0.01

    def test_single_element(self):
        lower, upper = bootstrap_ci([3.0])
        assert lower == upper == 3.0


class TestKruskalWallis:
    def test_identical_groups(self):
        a = [1.0, 2.0, 3.0]
        _, p = kruskal_wallis_test([a, a.copy()])
        assert p > 0.05  # Should not be significant

    def test_different_groups(self):
        a = [1.0, 2.0, 3.0]
        b = [10.0, 11.0, 12.0]
        _, p = kruskal_wallis_test([a, b])
        assert p < 0.05  # Should be significant


class TestCohensD:
    def test_zero_effect(self):
        a = [1.0, 2.0, 3.0, 4.0, 5.0]
        d = cohens_d_hedges(a, a.copy())
        assert abs(d) < 0.01

    def test_large_effect(self):
        a = [1.0, 2.0, 3.0]
        b = [10.0, 11.0, 12.0]
        d = cohens_d_hedges(a, b)
        assert abs(d) > 1.0  # Large effect

    def test_direction(self):
        a = [10.0, 11.0, 12.0]
        b = [1.0, 2.0, 3.0]
        d = cohens_d_hedges(a, b)
        assert d > 0  # a > b means positive


class TestCliffsDelta:
    def test_complete_dominance(self):
        a = [10.0, 11.0, 12.0]
        b = [1.0, 2.0, 3.0]
        delta = cliffs_delta(a, b)
        assert delta == 1.0

    def test_no_difference(self):
        a = [1.0, 2.0, 3.0]
        delta = cliffs_delta(a, a.copy())
        assert abs(delta) < 0.01


class TestBonferroni:
    def test_adjustment(self):
        p_values = [0.01, 0.03, 0.05]
        adjusted = bonferroni_correction(p_values)
        assert adjusted[0] == 0.03
        assert adjusted[1] == 0.09
        assert abs(adjusted[2] - 0.15) < 1e-10

    def test_cap_at_one(self):
        p_values = [0.5, 0.8]
        adjusted = bonferroni_correction(p_values)
        assert all(p <= 1.0 for p in adjusted)


class TestSummarize:
    def test_basic_summary(self):
        data = [1.0, 2.0, 3.0, 4.0, 5.0]
        summary = summarize_condition(data)
        assert summary["mean"] == 3.0
        assert summary["median"] == 3.0
        assert summary["min"] == 1.0
        assert summary["max"] == 5.0
        assert summary["n"] == 5
        assert "ci_lower" in summary
        assert "ci_upper" in summary
