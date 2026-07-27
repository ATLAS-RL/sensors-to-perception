"""CMA-ES optimizer — **new for exp-1** (not in exp-0).

Uses pycma (`cma` package). Operates on the normalized [0, 1] gene encoding; the space
decodes each candidate into a `RewardWeightChromosome` before calling eval_fn.

Popsize defaults to CMA's default (4 + floor(3 ln(d))) unless overridden. The fitness
is negated because CMA minimizes; exp-0's fitness is maximized.
"""

from __future__ import annotations

import time
from typing import Callable

import cma
import numpy as np
from exp0.ga.chromosome import RewardWeightChromosome
from exp0.ga.evolution import FitnessResult

from ._common import OptimizerResult, _Tracer


def optimize(
    eval_fn: Callable[[RewardWeightChromosome], FitnessResult],
    space,
    budget: int = 92,
    seed: int = 42,
    sigma0: float = 0.25,
    x0: np.ndarray | None = None,
    popsize: int | None = None,
    **_,
) -> OptimizerResult:
    d = space.dimensionality
    if x0 is None:
        x0 = np.full(d, 0.5)

    opts = {
        "bounds": [[0.0] * d, [1.0] * d],
        "seed": int(seed) + 1,  # cma requires seed > 0
        "maxfevals": budget,
        "verbose": -9,
    }
    if popsize is not None:
        opts["popsize"] = popsize

    tracer = _Tracer(eval_fn)
    es = cma.CMAEvolutionStrategy(list(x0), sigma0, opts)
    mu = es.sp.weights.mu

    t0 = time.monotonic()
    evals = 0
    while not es.stop() and evals < budget:
        solutions = es.ask()
        remaining = budget - evals
        if len(solutions) > remaining:
            solutions = solutions[:remaining]

        costs = []
        for x in solutions:
            chromo = space.decode(np.asarray(x))
            result = tracer(chromo)
            costs.append(-result.compute_fitness())
            evals += 1

        if len(costs) >= mu and len(solutions) == len(costs):
            es.tell(solutions, costs)
        else:
            # Final partial generation: evaluations are counted in tracer,
            # but pycma's tell() needs >= mu solutions to update state.
            break
    wall = time.monotonic() - t0

    return OptimizerResult(
        best_chromosome=tracer.best_chromosome,
        best_fitness=tracer.best_fitness,
        best_fitness_result=tracer.best_result,
        n_evaluations=len(tracer.history),
        wall_time_s=wall,
        method="cma_es",
        seed=seed,
        history=tracer.history,
        extra={"sigma0": sigma0, "popsize": es.popsize},
    )
