"""BOHB: Bayesian Optimization with HyperBand (Falkner et al. 2018).

Multi-fidelity hyperparameter search combining Hyperband's successive halving
with KDE-based Bayesian optimisation as the model-based sampler. Two-stage
variant calibrated for the AutoML 2026 acceptance-lift experiment on the 5-D
reward-weight space (parallels ``hyperband_tpe.py``):

1. Stage 1 (low fidelity): KDE-BO samples ``budget`` candidates, each evaluated
   by ``eval_fn_low``. The first ``n_warmup`` use random sampling to seed the
   KDE; subsequent candidates are drawn from the "good" KDE and scored by the
   Falkner et al. ratio l(x)/g(x), where l fits the top-gamma-quantile arm
   and g fits the rest.
2. Stage 2 (full fidelity): top ``budget // eta`` candidates re-evaluated by
   ``eval_fn``. Best stage-2 chromosome returned.

If ``eval_fn_low`` is None, the optimizer degrades gracefully to single-stage
KDE-BO at full fidelity (parity baseline; useful for smoke tests). KDE failure
modes (singular bandwidth, fewer than d+1 points per arm, non-finite ratios)
fall back to uniform random sampling rather than aborting the run.
"""

from __future__ import annotations

import time
from copy import deepcopy
from typing import Callable, List, Optional, Tuple

import numpy as np
from exp0.ga.chromosome import RewardWeightChromosome
from exp0.ga.evolution import FitnessResult
from scipy.stats import gaussian_kde

from ._common import EvaluationRecord, OptimizerResult


def _bohb_sample(
    rng: np.random.Generator,
    observations: List[Tuple[np.ndarray, float]],
    d: int,
    *,
    gamma: float,
    n_samples: int,
    g_floor: float = 1e-12,
) -> Tuple[np.ndarray, str]:
    """Draw one candidate via BOHB's KDE-based BO rule.

    Falls back to uniform sampling under: fewer than d+1 points in either arm,
    KDE bandwidth singularity, non-finite ratio scores.
    """
    arr = np.array([o[0] for o in observations])
    fits = np.array([o[1] for o in observations])
    n = len(observations)
    n_good = max(1, int(np.ceil(gamma * n)))
    sorted_idx = np.argsort(-fits)
    good = arr[sorted_idx[:n_good]]
    bad = arr[sorted_idx[n_good:]]

    if len(good) < d + 1 or len(bad) < d + 1:
        return rng.uniform(0.0, 1.0, size=d), "random_arm_size"

    try:
        kde_good = gaussian_kde(good.T, bw_method="silverman")
        kde_bad = gaussian_kde(bad.T, bw_method="silverman")
    except (np.linalg.LinAlgError, ValueError):
        return rng.uniform(0.0, 1.0, size=d), "random_kde_singular"

    try:
        candidates = kde_good.resample(n_samples, seed=rng).T
    except (np.linalg.LinAlgError, ValueError):
        return rng.uniform(0.0, 1.0, size=d), "random_kde_singular"
    candidates = np.clip(candidates, 0.0, 1.0)

    l_scores = kde_good(candidates.T)
    g_scores = np.maximum(kde_bad(candidates.T), g_floor)
    ratios = l_scores / g_scores
    if not np.all(np.isfinite(ratios)):
        return rng.uniform(0.0, 1.0, size=d), "random_nonfinite"

    return candidates[int(np.argmax(ratios))], "kde"


def optimize(
    eval_fn: Callable[[RewardWeightChromosome], FitnessResult],
    space,
    budget: int = 50,
    seed: int = 42,
    *,
    eval_fn_low: Optional[Callable[[RewardWeightChromosome], FitnessResult]] = None,
    eta: int = 3,
    survivors_high: Optional[int] = None,
    n_warmup: Optional[int] = None,
    gamma: float = 0.15,
    n_samples: int = 24,
    **_,
) -> OptimizerResult:
    """Two-stage Hyperband with KDE-based BO sampling.

    Args:
        eval_fn: Full-fidelity evaluator (stage 2). Always used.
        space: Design space exposing ``gene_configs``.
        budget: Number of stage-1 KDE-BO candidates.
        seed: RNG seed.
        eval_fn_low: Low-fidelity evaluator (stage 1). If None, single-stage at full fidelity.
        eta: Successive-halving factor; survivors = max(1, budget // eta) by default.
        survivors_high: Explicit stage-2 survivor count; overrides eta when set.
        n_warmup: Stage-1 random-sample warmup size. Defaults to max(d + 1, 10).
        gamma: Top-fraction quantile for the "good" KDE. Falkner 2018 default 0.15.
        n_samples: Per-trial KDE candidates scored by l/g ratio. Falkner default 24.

    Returns:
        OptimizerResult; ``method="bohb"``, ``extra`` carries stage budgets and sampler counts.
    """
    gene_configs = deepcopy(space.gene_configs)
    d = len(gene_configs)
    rng = np.random.default_rng(seed)
    if n_warmup is None:
        n_warmup = max(d + 1, 10)

    history: List[EvaluationRecord] = []
    eval_idx = 0
    stage1_records: List[Tuple[RewardWeightChromosome, float, FitnessResult]] = []
    observations: List[Tuple[np.ndarray, float]] = []
    n_random = 0
    n_kde = 0
    fallback_counts: dict = {}
    stage1_eval_fn = eval_fn_low if eval_fn_low is not None else eval_fn

    t0 = time.monotonic()

    for _ in range(budget):
        if len(observations) < n_warmup:
            genes = rng.uniform(0.0, 1.0, size=d)
            sampler_tag = "warmup"
            n_random += 1
        else:
            genes, sampler_tag = _bohb_sample(
                rng,
                observations,
                d,
                gamma=gamma,
                n_samples=n_samples,
            )
            if sampler_tag == "kde":
                n_kde += 1
            else:
                n_random += 1
                fallback_counts[sampler_tag] = fallback_counts.get(sampler_tag, 0) + 1

        chrom = RewardWeightChromosome.from_array(genes, deepcopy(gene_configs))
        result = stage1_eval_fn(chrom)
        fitness = float(result.compute_fitness())
        eval_idx += 1
        history.append(
            EvaluationRecord(
                eval_idx=eval_idx,
                genes=[float(g) for g in chrom.to_array()],
                fitness=fitness,
                success_rate=float(result.success_rate),
            )
        )
        stage1_records.append((chrom.copy(), fitness, result))
        observations.append((np.array(chrom.to_array(), dtype=float), fitness))

    if eval_fn_low is None:
        wall = time.monotonic() - t0
        best_chrom, best_fit, best_res = max(stage1_records, key=lambda r: r[1])
        return OptimizerResult(
            best_chromosome=best_chrom,
            best_fitness=best_fit,
            best_fitness_result=best_res,
            n_evaluations=eval_idx,
            wall_time_s=wall,
            method="bohb",
            seed=seed,
            history=history,
            extra={
                "two_stage": False,
                "stage1_budget": budget,
                "stage2_budget": 0,
                "eta": eta,
                "n_random": n_random,
                "n_kde": n_kde,
                "fallback_counts": fallback_counts,
                "gamma": gamma,
                "n_samples": n_samples,
                "n_warmup": n_warmup,
            },
        )

    n_survivors = survivors_high if survivors_high is not None else max(1, budget // eta)
    n_survivors = min(n_survivors, len(stage1_records))
    stage1_sorted = sorted(stage1_records, key=lambda r: r[1], reverse=True)
    survivors = stage1_sorted[:n_survivors]

    stage2_records: List[Tuple[RewardWeightChromosome, float, FitnessResult]] = []
    for chrom, _s1_fit, _s1_res in survivors:
        result_high = eval_fn(chrom)
        fitness_high = float(result_high.compute_fitness())
        eval_idx += 1
        history.append(
            EvaluationRecord(
                eval_idx=eval_idx,
                genes=[float(g) for g in chrom.to_array()],
                fitness=fitness_high,
                success_rate=float(result_high.success_rate),
            )
        )
        stage2_records.append((chrom.copy(), fitness_high, result_high))

    wall = time.monotonic() - t0
    best_chrom, best_fit, best_res = max(stage2_records, key=lambda r: r[1])
    return OptimizerResult(
        best_chromosome=best_chrom,
        best_fitness=best_fit,
        best_fitness_result=best_res,
        n_evaluations=eval_idx,
        wall_time_s=wall,
        method="bohb",
        seed=seed,
        history=history,
        extra={
            "two_stage": True,
            "stage1_budget": budget,
            "stage2_budget": n_survivors,
            "eta": eta,
            "n_random": n_random,
            "n_kde": n_kde,
            "fallback_counts": fallback_counts,
            "gamma": gamma,
            "n_samples": n_samples,
            "n_warmup": n_warmup,
        },
    )
