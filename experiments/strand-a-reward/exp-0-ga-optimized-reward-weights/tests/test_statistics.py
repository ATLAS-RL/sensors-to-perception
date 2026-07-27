"""Tests for statistical analysis functions."""

import numpy as np
import pytest
from atlas_commons import (
    bonferroni_correction,
    bootstrap_ci,
    cliffs_delta,
    cohens_d_hedges,
    full_analysis,
    holm_bonferroni_correction,
    kruskal_wallis_test,
    pairwise_comparison,
    wilcoxon_ranksum,
)

# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------


class TestBootstrapCI:
    def test_ci_contains_mean(self):
        """The 95% bootstrap CI should contain the sample mean."""
        rng = np.random.default_rng(42)
        data = rng.normal(5.0, 1.0, size=30)
        lower, upper = bootstrap_ci(data, seed=42)
        mean = np.mean(data)
        assert lower <= mean <= upper

    def test_ci_contains_population_mean(self):
        """For a large sample, the 95% CI should contain the population mean."""
        rng = np.random.default_rng(42)
        data = rng.normal(10.0, 2.0, size=100)
        lower, upper = bootstrap_ci(data, seed=42)
        assert lower <= 10.0 <= upper

    def test_larger_samples_narrower_ci(self):
        """Larger samples should produce narrower confidence intervals."""
        rng = np.random.default_rng(42)
        small = rng.normal(5.0, 1.0, size=10)
        large = rng.normal(5.0, 1.0, size=200)

        lo_small, hi_small = bootstrap_ci(small, seed=42)
        lo_large, hi_large = bootstrap_ci(large, seed=42)

        width_small = hi_small - lo_small
        width_large = hi_large - lo_large
        assert width_large < width_small

    def test_single_element(self):
        """Bootstrap CI of a single element returns (value, value)."""
        data = np.array([7.0])
        lower, upper = bootstrap_ci(data, seed=42)
        assert lower == pytest.approx(7.0)
        assert upper == pytest.approx(7.0)


# ---------------------------------------------------------------------------
# Kruskal-Wallis
# ---------------------------------------------------------------------------


class TestKruskalWallis:
    def test_same_distributions_high_p(self):
        """Identical distributions should produce a high p-value."""
        rng = np.random.default_rng(42)
        g1 = rng.normal(5.0, 1.0, size=30)
        g2 = rng.normal(5.0, 1.0, size=30)
        g3 = rng.normal(5.0, 1.0, size=30)
        H, p = kruskal_wallis_test([g1, g2, g3])
        assert p > 0.05

    def test_different_distributions_low_p(self):
        """Clearly different distributions should produce a low p-value."""
        rng = np.random.default_rng(42)
        g1 = rng.normal(0.0, 0.5, size=30)
        g2 = rng.normal(5.0, 0.5, size=30)
        g3 = rng.normal(10.0, 0.5, size=30)
        H, p = kruskal_wallis_test([g1, g2, g3])
        assert p < 0.01

    def test_single_group_returns_trivial(self):
        """A single group returns H=0, p=1."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        H, p = kruskal_wallis_test([data])
        assert H == 0.0
        assert p == 1.0


# ---------------------------------------------------------------------------
# Wilcoxon rank-sum
# ---------------------------------------------------------------------------


class TestWilcoxonRanksum:
    def test_same_data_high_p(self):
        """Identical data should yield a high p-value."""
        data = np.arange(20, dtype=float)
        U, p = wilcoxon_ranksum(data, data)
        assert p > 0.05

    def test_different_data_low_p(self):
        """Very different data should yield a low p-value."""
        rng = np.random.default_rng(42)
        a = rng.normal(0.0, 0.5, size=30)
        b = rng.normal(10.0, 0.5, size=30)
        U, p = wilcoxon_ranksum(a, b)
        assert p < 0.01


# ---------------------------------------------------------------------------
# Cohen's d / Hedges' g
# ---------------------------------------------------------------------------


class TestCohensD:
    def test_same_samples_near_zero(self):
        """Cohen's d of identical samples is approximately 0."""
        rng = np.random.default_rng(42)
        data = rng.normal(5.0, 1.0, size=30)
        d = cohens_d_hedges(data, data)
        assert abs(d) < 1e-6

    def test_different_means_nonzero(self):
        """Cohen's d should be nonzero when means differ."""
        rng = np.random.default_rng(42)
        a = rng.normal(0.0, 1.0, size=30)
        b = rng.normal(3.0, 1.0, size=30)
        d = cohens_d_hedges(a, b)
        assert abs(d) > 1.0  # large effect

    def test_direction(self):
        """d > 0 when a has higher mean than b."""
        rng = np.random.default_rng(42)
        a = rng.normal(10.0, 1.0, size=50)
        b = rng.normal(5.0, 1.0, size=50)
        d = cohens_d_hedges(a, b)
        assert d > 0


# ---------------------------------------------------------------------------
# Cliff's delta
# ---------------------------------------------------------------------------


class TestCliffsDelta:
    def test_range(self):
        """Cliff's delta is always in [-1, 1]."""
        rng = np.random.default_rng(42)
        for _ in range(10):
            a = rng.normal(rng.uniform(-5, 5), 1.0, size=20)
            b = rng.normal(rng.uniform(-5, 5), 1.0, size=20)
            delta = cliffs_delta(a, b)
            assert -1.0 <= delta <= 1.0

    def test_identical_data(self):
        """Cliff's delta of identical data is 0."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        delta = cliffs_delta(data, data)
        assert delta == pytest.approx(0.0)

    def test_perfectly_separated(self):
        """When all a > b, delta should be 1.0."""
        a = np.array([10, 11, 12, 13], dtype=float)
        b = np.array([1, 2, 3, 4], dtype=float)
        delta = cliffs_delta(a, b)
        assert delta == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Multiple comparison corrections
# ---------------------------------------------------------------------------


class TestBonferroni:
    def test_corrected_geq_raw(self):
        """Bonferroni-corrected p-values are >= the raw p-values."""
        raw = [0.01, 0.04, 0.05]
        corrected = bonferroni_correction(raw)
        for r, c in zip(raw, corrected):
            assert c >= r

    def test_capped_at_one(self):
        """Corrected p-values are capped at 1.0."""
        raw = [0.5, 0.6, 0.7]
        corrected = bonferroni_correction(raw)
        for c in corrected:
            assert c <= 1.0

    def test_single_p_value(self):
        """Single p-value is unchanged by Bonferroni correction."""
        raw = [0.03]
        corrected = bonferroni_correction(raw)
        assert corrected[0] == pytest.approx(0.03)


class TestHolmBonferroni:
    def test_corrected_geq_raw(self):
        """Holm-corrected p-values are >= the raw p-values."""
        raw = [0.01, 0.04, 0.05]
        corrected = holm_bonferroni_correction(raw)
        for r, c in zip(raw, corrected):
            assert c >= r

    def test_less_conservative_than_bonferroni(self):
        """Holm correction is <= Bonferroni correction (or equal)."""
        raw = [0.01, 0.03, 0.05, 0.10]
        bonf = bonferroni_correction(raw)
        holm = holm_bonferroni_correction(raw)
        for h, b in zip(holm, bonf):
            assert h <= b + 1e-12

    def test_empty_list(self):
        """Empty input returns empty output."""
        assert holm_bonferroni_correction([]) == []


# ---------------------------------------------------------------------------
# Pairwise comparison
# ---------------------------------------------------------------------------


class TestPairwiseComparison:
    def test_correct_number_of_comparisons(self):
        """n groups yield n*(n-1)/2 pairwise comparisons."""
        rng = np.random.default_rng(42)
        groups = {
            "a": rng.normal(0, 1, 20),
            "b": rng.normal(1, 1, 20),
            "c": rng.normal(2, 1, 20),
        }
        results = pairwise_comparison(groups)
        assert len(results) == 3  # C(3, 2)

    def test_comparison_fields(self):
        """Each comparison result has the expected fields."""
        rng = np.random.default_rng(42)
        groups = {
            "x": rng.normal(0, 1, 15),
            "y": rng.normal(1, 1, 15),
        }
        results = pairwise_comparison(groups)
        assert len(results) == 1
        comp = results[0]
        assert "group_a" in comp
        assert "group_b" in comp
        assert "U" in comp
        assert "p_raw" in comp
        assert "p_corrected" in comp
        assert "cohens_d" in comp
        assert "cliffs_delta" in comp

    def test_four_groups(self):
        """4 groups yield 6 comparisons."""
        rng = np.random.default_rng(42)
        groups = {f"g{i}": rng.normal(i, 1, 10) for i in range(4)}
        results = pairwise_comparison(groups)
        assert len(results) == 6  # C(4, 2)


# ---------------------------------------------------------------------------
# Full analysis
# ---------------------------------------------------------------------------


class TestFullAnalysis:
    def test_returns_expected_keys(self):
        """full_analysis returns omnibus, pairwise, summaries, and significant."""
        rng = np.random.default_rng(42)
        groups = {
            "a": rng.normal(0, 1, 15),
            "b": rng.normal(0, 1, 15),
            "c": rng.normal(0, 1, 15),
        }
        result = full_analysis(groups)
        assert "omnibus" in result
        assert "pairwise" in result
        assert "summaries" in result
        assert "significant" in result
        assert "n_groups" in result
        assert "n_comparisons" in result

    def test_omnibus_structure(self):
        """Omnibus test result has H and p fields."""
        rng = np.random.default_rng(42)
        groups = {
            "a": rng.normal(0, 1, 15),
            "b": rng.normal(5, 1, 15),
        }
        result = full_analysis(groups)
        assert "H" in result["omnibus"]
        assert "p" in result["omnibus"]

    def test_summaries_per_group(self):
        """Summaries dict has one entry per group."""
        rng = np.random.default_rng(42)
        groups = {
            "x": rng.normal(0, 1, 10),
            "y": rng.normal(1, 1, 10),
            "z": rng.normal(2, 1, 10),
        }
        result = full_analysis(groups)
        assert set(result["summaries"].keys()) == {"x", "y", "z"}
        for summary in result["summaries"].values():
            assert "mean" in summary
            assert "std" in summary
            assert "ci_lower" in summary
            assert "ci_upper" in summary

    def test_significant_flag(self):
        """Clearly different groups should produce significant=True."""
        rng = np.random.default_rng(42)
        groups = {
            "low": rng.normal(0, 0.1, 30),
            "high": rng.normal(10, 0.1, 30),
        }
        result = full_analysis(groups)
        assert result["significant"] is True
