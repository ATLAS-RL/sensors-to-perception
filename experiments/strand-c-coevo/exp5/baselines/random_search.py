"""Uniform random search — generic over any DesignSpace."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ._common import EvalFn, OptimizerResult, _Tracer


def optimize(
    eval_fn: EvalFn,
    space: Any,
    budget: int = 150,
    seed: int = 42,
    **_: Any,
) -> OptimizerResult:
    d = int(space.dimensionality)
    lo, hi = space.bounds()
    rng = np.random.default_rng(seed)
    tracer = _Tracer(eval_fn, budget=budget)

    t0 = time.monotonic()
    for _i in range(budget):
        x = rng.uniform(lo, hi)
        tracer(x)
    wall = time.monotonic() - t0

    return OptimizerResult(
        best_x=tracer.best_x if tracer.best_x is not None else np.full(d, 0.5),
        best_fitness=tracer.best_fitness,
        best_fitness_result=tracer.best_result,
        n_evaluations=len(tracer.history),
        wall_time_s=wall,
        method="random_search",
        seed=seed,
        dimensionality=d,
        history=tracer.history,
    )
