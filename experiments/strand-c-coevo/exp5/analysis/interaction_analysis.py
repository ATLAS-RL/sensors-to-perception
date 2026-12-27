"""Descriptive reward × sensory projections of the visited Phase 1 candidates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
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
    eta_sq_reward: float | None
    eta_sq_sensory: float | None
    eta_sq_interaction: float | None
    n_cells: int
    n_obs: int
    bins_reward: int
    bins_sensory: int
    cell_counts: list[list[int]]
    rank_additive: int
    rank_cell: int
    rss_additive: float
    legacy_ss_interaction: float
    legacy_eta_sq_interaction: float | None

    def as_dict(self) -> dict:
        return asdict(self)


def _bin_quantile(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Return bin index in [0, n_bins) for each value in x, split at quantiles."""
    x = np.asarray(x, dtype=float)
    # Handle degenerate case where all values are identical.
    if not x.size or np.allclose(x, x[0]):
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
    """Compare additive and occupied-cell models, weighting each evaluation equally.

    Rows of cell_counts index reward quantiles and columns index sensory quantiles.
    Each main effect adjusts for the other in the additive model. Their sums of
    squares need not add to the joint fit. All shares use centred total SS.
    """
    y, reward, sensory = (
        np.asarray(v, dtype=float) for v in (fitnesses, reward_summary, sensory_summary)
    )
    if y.ndim != 1 or y.shape != reward.shape or y.shape != sensory.shape or not y.size:
        raise ValueError("expected non-empty vectors of equal length")
    if not all(np.isfinite(v).all() for v in (y, reward, sensory)):
        raise ValueError("expected finite fitnesses and summaries")
    if min(bins_reward, bins_sensory) < 1:
        raise ValueError("bin counts must be positive")

    i = _bin_quantile(reward, bins_reward)
    j = _bin_quantile(sensory, bins_sensory)
    counts = np.zeros((bins_reward, bins_sensory), dtype=int)
    np.add.at(counts, (i, j), 1)
    # A rounded mean of repeated decimals can leave a spurious nonzero total.
    y = y - (y[0] if np.all(y == y[0]) else y.mean())
    ss_total = float(y @ y)

    def group_means(labels):
        sizes = np.bincount(labels)
        return np.bincount(labels, weights=y)[labels] / sizes[labels]

    reward_means = group_means(i)
    sensory_means = group_means(j)
    cell_means = group_means(i * bins_sensory + j)
    ss_reward_only = float(reward_means @ reward_means)
    ss_sensory_only = float(sensory_means @ sensory_means)
    ss_cells = float(cell_means @ cell_means)
    legacy = max(0.0, ss_cells - ss_reward_only - ss_sensory_only)

    # The full indicator blocks share an intercept. Use the fitted rank even
    # when ties or empty cells make more columns dependent.
    design = np.column_stack((np.eye(bins_reward)[i], np.eye(bins_sensory)[j]))
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    rank = int(rank)
    rank_cell = int(np.count_nonzero(counts))
    fitted = design @ beta
    # Squared distance between nested fits equals RSS(additive) - RSS(cell),
    # without subtracting nearly equal residual sums on an additive surface.
    ss_interaction = float(np.sum((cell_means - fitted) ** 2))
    ss_reward = float(np.sum((fitted - sensory_means) ** 2))
    ss_sensory = float(np.sum((fitted - reward_means) ** 2))

    def share(ss):
        return ss / ss_total if ss_total else None

    return AnovaResult(
        ss_reward=ss_reward,
        ss_sensory=ss_sensory,
        ss_interaction=ss_interaction,
        ss_residual=float(np.sum((y - cell_means) ** 2)),
        ss_total=ss_total,
        df_reward=rank - int(np.count_nonzero(counts.sum(axis=0))),
        df_sensory=rank - int(np.count_nonzero(counts.sum(axis=1))),
        df_interaction=rank_cell - rank,
        df_residual=len(y) - rank_cell,
        eta_sq_reward=share(ss_reward),
        eta_sq_sensory=share(ss_sensory),
        eta_sq_interaction=share(ss_interaction),
        n_cells=rank_cell,
        n_obs=len(y),
        bins_reward=bins_reward,
        bins_sensory=bins_sensory,
        cell_counts=counts.tolist(),
        rank_additive=rank,
        rank_cell=rank_cell,
        rss_additive=float(np.sum((y - fitted) ** 2)),
        legacy_ss_interaction=legacy,
        legacy_eta_sq_interaction=share(legacy),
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
    """Row shuffle for simulations only. Adaptive Phase 1 rows are not exchangeable.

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


def conditional_reward_contrast(
    fitnesses: np.ndarray,
    reward_summary: np.ndarray,
    sensory_summary: np.ndarray,
    sensory_regime: str,
    grouping: str,
) -> dict:
    """Describe Q4 minus Q1 fitness by mean reward weight in one sensory half.

    Global cutoffs reproduce the executed grouping. Within-regime cutoffs
    implement the thesis definition. Never substitute an interior bin for
    an empty tail or compare a single occupied bin with itself.
    """
    if sensory_regime not in ("full", "impoverished"):
        raise ValueError(f"unknown regime: {sensory_regime}")
    mask = _bin_quantile(sensory_summary, 2) == int(sensory_regime == "full")
    if grouping == "global":
        bins = _bin_quantile(reward_summary, 4)[mask]
    elif grouping == "within_regime":
        bins = _bin_quantile(reward_summary[mask], 4)
    else:
        raise ValueError(f"unknown grouping: {grouping}")

    counts = np.bincount(bins, minlength=4).tolist()
    values = fitnesses[mask]
    high, low = values[bins == 3], values[bins == 0]
    nh, nl = len(high), len(low)
    g = None
    if min(nh, nl) >= 2:
        pooled = np.sqrt(((nh - 1) * high.var(ddof=1) + (nl - 1) * low.var(ddof=1)) / (nh + nl - 2))
        if pooled > 0:
            correction = 1 - 3 / (4 * (nh + nl) - 9)
            g = float((high.mean() - low.mean()) / pooled * correction)
    return {"counts_q1_to_q4": counts, "g": g}


def conditional_hedges_g(
    fitnesses: np.ndarray,
    reward_summary: np.ndarray,
    sensory_summary: np.ndarray,
    sensory_regime: str,
    grouping: str = "global",
) -> float:
    """Signed Q4 minus Q1 fitness contrast, defaulting to the executed grouping."""
    result = conditional_reward_contrast(
        fitnesses, reward_summary, sensory_summary, sensory_regime, grouping
    )
    return float("nan") if result["g"] is None else result["g"]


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
