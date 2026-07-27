"""CMA-ES on the [0, 1]^d box via pycma.

Defaults tuned for 18-D (joint reward × sensory):
  - popsize=20 (vs pycma default ~13 at d=18)
  - sigma0=0.3

These can be overridden via keyword args from optimizer configs.
"""

from __future__ import annotations

import time
from typing import Any, List

import cma
import numpy as np

from ._common import EvalFn, OptimizerResult, _Tracer


def optimize(
    eval_fn: EvalFn,
    space: Any,
    budget: int = 150,
    seed: int = 42,
    sigma0: float = 0.3,
    popsize: int = 20,
    x0: List[float] | None = None,
    **_: Any,
) -> OptimizerResult:
    d = int(space.dimensionality)
    lo, hi = space.bounds()
    x0_vec = x0 if x0 is not None else [0.5] * d
    tracer = _Tracer(eval_fn, budget=budget)

    es = cma.CMAEvolutionStrategy(
        x0_vec,
        sigma0,
        {
            "bounds": [list(lo), list(hi)],
            "popsize": popsize,
            "seed": int(seed) + 1,  # pycma requires seed > 0
            "verbose": -9,
            "maxfevals": budget,
        },
    )

    t0 = time.monotonic()
    while not es.stop() and not tracer.budget_exhausted:
        solutions = es.ask()
        # pycma minimises; we negate fitness.
        fits = [-tracer(np.asarray(x, dtype=float)).compute_fitness() for x in solutions]
        es.tell(solutions, fits)
    wall = time.monotonic() - t0

    return OptimizerResult(
        best_x=tracer.best_x if tracer.best_x is not None else np.full(d, 0.5),
        best_fitness=tracer.best_fitness,
        best_fitness_result=tracer.best_result,
        n_evaluations=len(tracer.history),
        wall_time_s=wall,
        method="cma_es",
        seed=seed,
        dimensionality=d,
        history=tracer.history,
        extra={"sigma0": sigma0, "popsize": popsize, "x0": list(x0_vec)},
    )
