"""2-way ANOVA + conditional Hedges' g for Phase 3 mechanism study.

Decomposes fitness variance on Phase 1 evals into reward-main effect,
sensory-main effect, and reward × sensory interaction. The 3 numbers are the
primary evidence for H3 (interaction) and H4 (conditional positivity).

Approach: bin the 18-D normalized candidates into k quantiles along a chosen
reward-summary dim and a sensory-summary dim, then fit a standard Type-II
ANOVA decomposition (or compute η² partials directly from sums of squares).

Also exposes a permutation-test fallback for cases where Gaussianity is
dubious.

Scope: this module is ≤200 lines and deliberately does not attempt full
linear-model infrastructure (we don't need it). For thesis-grade statistics,
validate the key findings via statsmodels' `anova_lm` on the same data.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Tuple

import numpy as np


@dataclass
class AnovaResult:
    ss_reward: float
    ss_sensory: float
    ss_interaction: float
    ss_residual: float
    ss_total: float
    df_reward: int
    df_sensory: int
    df_interaction: int
    df_residual: int
    eta_sq_reward: float
    eta_sq_sensory: float
    eta_sq_interaction: float
    f_reward: float
    f_sensory: float
    f_interaction: float
    n_cells: int
    n_obs: int
    bins_reward: int
    bins_sensory: int

    def as_dict(self) -> dict:
        return {
            k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
            for k, v in self.__dict__.items()
        }


def _bin_quantile(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Return bin index in [0, n_bins) for each value in x, split at quantiles."""
    x = np.asarray(x, dtype=float)
    # Handle degenerate case where all values are identical.
    if np.allclose(x, x[0]):
        return np.zeros_like(x, dtype=int)
    qs = np.quantile(x, np.linspace(0, 1, n_bins + 1))
    # np.digitize: right=False → bin i = [qs[i], qs[i+1])
    idx = np.clip(np.digitize(x, qs[1:-1], right=False), 0, n_bins - 1)
    return idx


def two_way_anova(
    fitnesses: np.ndarray,
    reward_summary: np.ndarray,
    sensory_summary: np.ndarray,
    bins_reward: int = 4,
    bins_sensory: int = 4,
) -> AnovaResult:
    """Type-II 2-way ANOVA on binned reward × sensory summaries.

    Args:
        fitnesses: shape (n,) of best_fitness or per-eval fitness values.
        reward_summary: shape (n,) of one scalar per observation (e.g. mean of
            reward genes, or a single reward gene of interest).
        sensory_summary: shape (n,) of one scalar per observation.
        bins_reward / bins_sensory: number of quantile bins per axis.

    Returns:
        AnovaResult with sum-of-squares decomposition and η² partials.
    """
    fitnesses = np.asarray(fitnesses, dtype=float)
    reward_summary = np.asarray(reward_summary, dtype=float)
    sensory_summary = np.asarray(sensory_summary, dtype=float)
    n = len(fitnesses)
    if not (n == len(reward_summary) == len(sensory_summary)):
        raise ValueError("fitnesses, reward_summary, sensory_summary must have equal length")
    if n < bins_reward * bins_sensory:
        raise ValueError(f"too few observations ({n}) for {bins_reward}×{bins_sensory} grid")

    i = _bin_quantile(reward_summary, bins_reward)
    j = _bin_quantile(sensory_summary, bins_sensory)

    grand_mean = float(fitnesses.mean())
    ss_total = float(np.sum((fitnesses - grand_mean) ** 2))

    # Main effects — group means then weighted SSQ.
    ss_reward = 0.0
    for k in range(bins_reward):
        mask = i == k
        if mask.sum() == 0:
            continue
        m_k = fitnesses[mask].mean()
        ss_reward += mask.sum() * (m_k - grand_mean) ** 2

    ss_sensory = 0.0
    for k in range(bins_sensory):
        mask = j == k
        if mask.sum() == 0:
            continue
        m_k = fitnesses[mask].mean()
        ss_sensory += mask.sum() * (m_k - grand_mean) ** 2

    # Interaction SS = group-cell SS − main-effects SS
    ss_cells = 0.0
    n_cells = 0
    for a, b in product(range(bins_reward), range(bins_sensory)):
        mask = (i == a) & (j == b)
        if mask.sum() == 0:
            continue
        m_ab = fitnesses[mask].mean()
        ss_cells += mask.sum() * (m_ab - grand_mean) ** 2
        n_cells += 1

    ss_interaction = max(0.0, ss_cells - ss_reward - ss_sensory)
    ss_residual = max(1e-12, ss_total - ss_cells)

    df_reward = max(1, bins_reward - 1)
    df_sensory = max(1, bins_sensory - 1)
    df_interaction = max(1, df_reward * df_sensory)
    df_residual = max(1, n - bins_reward * bins_sensory)

    ms_residual = ss_residual / df_residual
    return AnovaResult(
        ss_reward=ss_reward,
        ss_sensory=ss_sensory,
        ss_interaction=ss_interaction,
        ss_residual=ss_residual,
        ss_total=ss_total,
        df_reward=df_reward,
        df_sensory=df_sensory,
        df_interaction=df_interaction,
        df_residual=df_residual,
        eta_sq_reward=ss_reward / ss_total if ss_total > 0 else 0.0,
        eta_sq_sensory=ss_sensory / ss_total if ss_total > 0 else 0.0,
        eta_sq_interaction=ss_interaction / ss_total if ss_total > 0 else 0.0,
        f_reward=(ss_reward / df_reward) / ms_residual,
        f_sensory=(ss_sensory / df_sensory) / ms_residual,
        f_interaction=(ss_interaction / df_interaction) / ms_residual,
        n_cells=n_cells,
        n_obs=n,
        bins_reward=bins_reward,
        bins_sensory=bins_sensory,
    )


def permutation_p_interaction(
    fitnesses: np.ndarray,
    reward_summary: np.ndarray,
    sensory_summary: np.ndarray,
    bins_reward: int = 4,
    bins_sensory: int = 4,
    n_permutations: int = 2000,
    seed: int = 0,
) -> float:
    """Permutation-test p-value for the interaction effect.

    Randomly reshuffles the sensory-bin assignment while holding reward bins
    fixed, and counts the fraction of permuted samples whose interaction SS
    exceeds the observed interaction SS.
    """
    rng = np.random.default_rng(seed)
    fitnesses = np.asarray(fitnesses, dtype=float)
    reward_summary = np.asarray(reward_summary, dtype=float)
    sensory_summary = np.asarray(sensory_summary, dtype=float)
    obs = two_way_anova(fitnesses, reward_summary, sensory_summary, bins_reward, bins_sensory)

    count = 0
    for _ in range(n_permutations):
        perm = rng.permutation(len(sensory_summary))
        r = two_way_anova(
            fitnesses,
            reward_summary,
            sensory_summary[perm],
            bins_reward,
            bins_sensory,
        )
        if r.ss_interaction >= obs.ss_interaction:
            count += 1
    return (count + 1) / (n_permutations + 1)


def conditional_hedges_g(
    fitnesses: np.ndarray,
    reward_summary: np.ndarray,
    sensory_summary: np.ndarray,
    sensory_regime: str,  # "full" | "impoverished"
) -> float:
    """Hedges' g between best-reward-bin and worst-reward-bin, conditional on sensor regime.

    H4 test: within a sensor regime, compute |Hedges' g| across reward quartiles.
    A larger effect under "impoverished" than under "full" is evidence for H4.
    """
    i = _bin_quantile(reward_summary, 4)
    if sensory_regime == "full":
        mask = _bin_quantile(sensory_summary, 2) == 1  # top half = fuller sensors
    elif sensory_regime == "impoverished":
        mask = _bin_quantile(sensory_summary, 2) == 0  # bottom half
    else:
        raise ValueError(f"unknown regime: {sensory_regime}")

    if mask.sum() < 4:
        return float("nan")

    f_in = fitnesses[mask]
    i_in = i[mask]
    best = f_in[i_in == i_in.max()]
    worst = f_in[i_in == i_in.min()]
    if len(best) < 2 or len(worst) < 2:
        return float("nan")

    # Hedges' g (positive = best > worst).
    na, nb = len(best), len(worst)
    import math

    pooled = math.sqrt(((na - 1) * best.var(ddof=1) + (nb - 1) * worst.var(ddof=1)) / (na + nb - 2))
    if pooled == 0:
        return 0.0
    d = (best.mean() - worst.mean()) / pooled
    j = 1 - 3 / (4 * (na + nb) - 9)
    return float(d * j)


# Sensory-gene polarity within the 13-gene block (indices relative to the sensory
# slice; joint order = 5 reward genes then these 13, see
# exp5/design_spaces/sensory_schedules.py). Genes are normalized to [0, 1].
#   richness-direct:   resolution_start/end (3, 4), fov_start/end (6, 7),
#                      color_start/end_alpha (9, 10) — higher = richer input
#   richness-inverted: blur_start/end_sigma (0, 1) — higher = more blur = poorer
#   no richness polarity (excluded): the four *_midpoint genes (2, 5, 8, 11) and
#                      sigmoid_k (12), which set curriculum timing/shape only
_SENSORY_RICHNESS_DIRECT = (3, 4, 6, 7, 9, 10)
_SENSORY_RICHNESS_INVERTED = (0, 1)


def summarize_x_halves(
    xs: np.ndarray,
    reward_slice: slice = slice(0, 5),
    sensory_slice: slice = slice(5, 18),
) -> Tuple[np.ndarray, np.ndarray]:
    """Helper: given a (n, d) matrix of x values, return (reward_summary, sensory_summary).

    Used to project 18-D observations into two scalar summaries for the ANOVA and
    the H4 conditional split. The reward summary is the plain mean over the reward
    genes (same-sign weights). The sensory summary is a polarity-aware richness
    score: blur genes are negated (1 - x) and the timing/shape genes are excluded,
    so "top half" genuinely means fuller sensors. The pre-2026-07-12 version took
    a naive mean over all 13 sensory genes, mixing the inverted blur axis against
    the direct axes and diluting with 5 non-polar genes (audit F15), so its
    full-vs-impoverished split was not monotone in sensory richness.
    """
    xs = np.asarray(xs, dtype=float)
    sens = xs[:, sensory_slice]
    richness_cols = [sens[:, i] for i in _SENSORY_RICHNESS_DIRECT]
    richness_cols += [1.0 - sens[:, i] for i in _SENSORY_RICHNESS_INVERTED]
    sensory_summary = np.mean(np.column_stack(richness_cols), axis=1)
    return xs[:, reward_slice].mean(axis=1), sensory_summary
