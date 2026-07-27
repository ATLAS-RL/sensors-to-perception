"""Bayesian optimization (TPE) — wraps exp-0's `BayesianOptimizer` (Optuna)."""

from __future__ import annotations

import time
from typing import Callable

from exp0.baselines.bayesian_opt import BayesianOptimizer
from exp0.ga.chromosome import RewardWeightChromosome
from exp0.ga.evolution import FitnessResult

from ._common import OptimizerResult, _Tracer


def optimize(
    eval_fn: Callable[[RewardWeightChromosome], FitnessResult],
    space,
    budget: int = 92,
    seed: int = 42,
    **_,
) -> OptimizerResult:
    tracer = _Tracer(eval_fn)
    bo = BayesianOptimizer(gene_configs=space.gene_configs, n_trials=budget, seed=seed)

    t0 = time.monotonic()
    bo.run(tracer)
    wall = time.monotonic() - t0

    return OptimizerResult(
        best_chromosome=tracer.best_chromosome,
        best_fitness=tracer.best_fitness,
        best_fitness_result=tracer.best_result,
        n_evaluations=len(tracer.history),
        wall_time_s=wall,
        method="bayesian_opt",
        seed=seed,
        history=tracer.history,
    )
