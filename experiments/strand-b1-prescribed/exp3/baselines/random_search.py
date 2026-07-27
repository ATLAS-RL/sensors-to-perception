"""Random search baseline over a DesignSpace."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

from ._common import FitnessResult, OptimizerResult, Tracer


def optimize(
    eval_fn: Callable[[np.ndarray], FitnessResult],
    space,
    budget: int = 48,
    seed: int = 0,
    **_,
) -> OptimizerResult:
    tracer = Tracer(eval_fn, space)
    rng = np.random.default_rng(seed)
    dim = int(space.dimensionality)

    t0 = time.monotonic()
    for _ in range(budget):
        x = rng.random(dim)
        tracer(x)
    wall = time.monotonic() - t0

    assert tracer.best_candidate is not None
    return OptimizerResult(
        best_candidate=tracer.best_candidate,
        best_decoded=tracer.best_decoded,
        best_fitness=tracer.best_fitness,
        best_fitness_result=tracer.best_result,
        n_evaluations=len(tracer.history),
        wall_time_s=wall,
        method="random_search",
        seed=seed,
        history=tracer.history,
    )
