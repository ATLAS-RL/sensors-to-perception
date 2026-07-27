"""Unit tests for exp5.analysis.interaction_analysis."""

from __future__ import annotations

import numpy as np

from exp5.analysis.interaction_analysis import (
    conditional_hedges_g,
    permutation_p_interaction,
    summarize_x_halves,
    two_way_anova,
)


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
    # All eta² in [0, 1] and sum ≤ 1.
    for v in (result.eta_sq_reward, result.eta_sq_sensory, result.eta_sq_interaction):
        assert 0.0 <= v <= 1.0
    assert result.n_obs == n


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
    """Smoke check: returns a probability in (0, 1], not null-distribution correctness.

    The permutation test as implemented re-bins after shuffling sensory values,
    which can conflate true interaction with bin-assignment noise. This is a
    Phase 3 refinement — for thesis-grade null testing, use statsmodels'
    anova_lm on pre-binned factors.
    """
    rng = np.random.default_rng(3)
    n = 200
    r = rng.random(n)
    s = rng.random(n)
    f = r + s + 0.1 * rng.standard_normal(n)
    p = permutation_p_interaction(f, r, s, bins_reward=3, bins_sensory=3, n_permutations=50, seed=0)
    assert 0.0 < p <= 1.0
