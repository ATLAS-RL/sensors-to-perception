"""GA optimizer — wraps exp-0's `EvolutionEngine`.

Maps a flat `budget` (total evaluations) onto population_size × generations. Defaults
mirror Run 014 for reproducibility: pop=12, elite=2, cx=0.7, mut=0.3, σ=0.1.
"""

from __future__ import annotations

import time
from typing import Callable

from exp0.ga.chromosome import RewardWeightChromosome
from exp0.ga.evolution import EvolutionEngine, FitnessResult

from ._common import OptimizerResult, _Tracer


def optimize(
    eval_fn: Callable[[RewardWeightChromosome], FitnessResult],
    space,
    budget: int = 92,
    seed: int = 42,
    population_size: int = 12,
    elite_size: int = 2,
    crossover_prob: float = 0.7,
    mutation_prob: float = 0.3,
    mutation_sigma: float = 0.1,
    tournament_size: int = 3,
    **_,
) -> OptimizerResult:
    if budget < population_size:
        population_size = max(2, budget)
    generations = max(1, budget // population_size)

    tracer = _Tracer(eval_fn)
    engine = EvolutionEngine(
        population_size=population_size,
        elite_size=min(elite_size, population_size - 1),
        crossover_prob=crossover_prob,
        mutation_prob=mutation_prob,
        mutation_sigma=mutation_sigma,
        tournament_size=min(tournament_size, population_size),
        gene_configs=space.gene_configs,
        seed=seed,
    )

    t0 = time.monotonic()
    engine.run(tracer, generations=generations)
    wall = time.monotonic() - t0

    return OptimizerResult(
        best_chromosome=tracer.best_chromosome,
        best_fitness=tracer.best_fitness,
        best_fitness_result=tracer.best_result,
        n_evaluations=len(tracer.history),
        wall_time_s=wall,
        method="ga",
        seed=seed,
        history=tracer.history,
        extra={
            "population_size": population_size,
            "generations": generations,
            "elite_size": elite_size,
        },
    )
