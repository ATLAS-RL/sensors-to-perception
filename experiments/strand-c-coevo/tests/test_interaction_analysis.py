"""Unit tests for exp5.analysis.interaction_analysis."""

from __future__ import annotations

import numpy as np
import pytest

from exp5.analysis.interaction_analysis import (
    conditional_hedges_g,
    permutation_p_interaction,
    summarize_x_halves,
    two_way_anova,
)
from scripts.analyze_phase3 import _anova_on_phase1, _interaction_report


def test_two_way_anova_shape_and_sums():
    rng = np.random.default_rng(0)
    n = 200
    r = rng.random(n)
    s = rng.random(n)
    f = r + s + 0.1 * rng.standard_normal(n)  # additive — no interaction
    result = two_way_anova(f, r, s, bins_reward=4, bins_sensory=4)

    # Interaction should be small relative to main effects in an additive surface.
    assert result.eta_sq_interaction < result.eta_sq_reward
    assert result.eta_sq_interaction < result.eta_sq_sensory
    # Adjusted main effects overlap on an unbalanced grid.
    assert result.ss_interaction == pytest.approx(result.rss_additive - result.ss_residual)
    assert result.eta_sq_interaction == pytest.approx(result.ss_interaction / result.ss_total)
    for v in (result.eta_sq_reward, result.eta_sq_sensory, result.eta_sq_interaction):
        assert 0.0 <= v <= 1.0
    assert result.n_obs == n


def test_balanced_grid_agrees_with_marginal_subtraction():
    r, s = np.indices((2, 2)).reshape(2, -1).repeat(2, axis=1)
    y = 4 * r * s + np.tile([-1, 1], 4)
    fit = two_way_anova(y, r, s, 2, 2)
    assert fit.cell_counts == [[2, 2], [2, 2]]
    assert fit.ss_interaction == pytest.approx(8)
    assert fit.ss_interaction == pytest.approx(fit.legacy_ss_interaction)
    assert fit.ss_residual == pytest.approx(8)
    assert fit.eta_sq_interaction == pytest.approx(0.25)


def test_unbalanced_additive_grid_has_no_interaction():
    r, s = np.indices((2, 2)).reshape(2, -1).repeat([1, 3, 3, 1], axis=1)
    fit = two_way_anova(r + s, r, s, 2, 2)
    assert fit.cell_counts == [[1, 3], [3, 1]]
    assert (fit.rank_additive, fit.rank_cell, fit.df_interaction) == (3, 4, 1)
    assert fit.legacy_ss_interaction == pytest.approx(1)
    assert fit.ss_interaction == pytest.approx(0, abs=1e-12)
    assert fit.ss_residual == 0


def test_empty_cells_use_observed_rank_and_constant_fitness_has_no_share():
    x = np.repeat([0, 1], 3)
    fit = two_way_anova(np.full(6, 0.1), x, x, 2, 2)
    assert fit.cell_counts == [[3, 0], [0, 3]]
    assert (fit.rank_additive, fit.rank_cell) == (2, 2)
    assert (fit.df_interaction, fit.df_residual) == (0, 4)
    assert fit.eta_sq_interaction is None


def test_phase1_report_keeps_axes_and_estimators_distinct():
    rng = np.random.default_rng(37)
    xs = rng.random((3200, 18))
    y = rng.random(len(xs))
    report = _anova_on_phase1(y, xs)
    reward, richness = summarize_x_halves(xs)
    for grid, score in [(report, richness), (report["registered_axis"], xs[:, 5:].mean(axis=1))]:
        # Independent reference with treatment coding and explicit cell indicators.
        def indicators(x):
            return np.eye(4)[np.searchsorted(np.percentile(x, [25, 50, 75]), x)]

        a, b = indicators(reward), indicators(score)
        additive = np.column_stack((a, b[:, 1:]))
        cells = (a[:, :, None] * b[:, None, :]).reshape(len(y), 16)

        def rss(design):
            return np.linalg.lstsq(design, y, rcond=None)[1].item()

        assert grid["cell_counts"] == (a.T @ b).tolist()
        assert grid["ss_interaction"] == pytest.approx(rss(additive) - rss(cells))
        assert "permutation_p_interaction" not in grid
    text = "\n".join(_interaction_report(report))
    assert text.count("Previous marginal subtraction") == text.count("Nested SS") == 2
    assert "C-H3 remains unresolved" in text


def test_two_way_anova_detects_interaction():
    """Surface f = (r - 0.5) * (s - 0.5): NO main effect but strong interaction."""
    rng = np.random.default_rng(1)
    n = 400
    r = rng.random(n)
    s = rng.random(n)
    f = (r - 0.5) * (s - 0.5) + 0.05 * rng.standard_normal(n)
    result = two_way_anova(f, r, s, bins_reward=4, bins_sensory=4)
    assert (
        result.eta_sq_interaction > 0.05
    ), f"expected notable interaction η², got {result.eta_sq_interaction}"


def test_summarize_x_halves_shapes():
    xs = np.random.rand(50, 18)
    r, s = summarize_x_halves(xs)
    assert r.shape == (50,)
    assert s.shape == (50,)
    # reward summary ∈ [0,1], sensory summary ∈ [0,1].
    assert 0 <= r.min() <= r.max() <= 1
    assert 0 <= s.min() <= s.max() <= 1


def test_conditional_hedges_g_sign():
    """On an additive surface, both halves should show positive reward effect."""
    rng = np.random.default_rng(2)
    n = 200
    r = rng.random(n)
    s = rng.random(n)
    f = r + 0.2 * s + 0.05 * rng.standard_normal(n)
    g_full = conditional_hedges_g(f, r, s, "full")
    g_poor = conditional_hedges_g(f, r, s, "impoverished")
    assert g_full > 0, "best-reward-bin should exceed worst-reward-bin under full sensors"
    assert g_poor > 0, "same under impoverished sensors"


def test_permutation_p_interaction_returns_valid_probability():
    """Check the simulation helper only. Adaptive trajectories are not exchangeable rows."""
    rng = np.random.default_rng(3)
    n = 200
    r = rng.random(n)
    s = rng.random(n)
    f = r + s + 0.1 * rng.standard_normal(n)
    p = permutation_p_interaction(f, r, s, bins_reward=3, bins_sensory=3, n_permutations=50, seed=0)
    assert 0.0 < p <= 1.0
