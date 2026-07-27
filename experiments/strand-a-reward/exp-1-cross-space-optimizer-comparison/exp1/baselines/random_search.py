"""Random search — wraps exp-0's `RandomSearchOptimizer`."""

from __future__ import annotations

import time
from typing import Callable

from exp0.baselines.random_search import RandomSearchOptimizer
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
    rs = RandomSearchOptimizer(gene_configs=space.gene_configs, n_evaluations=budget, seed=seed)

    t0 = time.monotonic()
    rs.run(tracer)
    wall = time.monotonic() - t0

    return OptimizerResult(
        best_chromosome=tracer.best_chromosome,
        best_fitness=tracer.best_fitness,
        best_fitness_result=tracer.best_result,
        n_evaluations=len(tracer.history),
        wall_time_s=wall,
        method="random_search",
        seed=seed,
        history=tracer.history,
    )
