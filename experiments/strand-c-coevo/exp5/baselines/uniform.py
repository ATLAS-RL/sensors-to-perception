"""Uniform fixed baseline — every gene at 0.5 in normalized space.

For the 5-D reward subspace: every intrinsic weight at half its max.
For the 13-D sensory subspace: midpoint schedule (moderate degradation).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ._common import EvalFn, OptimizerResult, _Tracer


def optimize(
    eval_fn: EvalFn,
    space: Any,
    budget: int = 1,
    seed: int = 42,
    **_: Any,
) -> OptimizerResult:
    d = int(space.dimensionality)
    x = np.full(d, 0.5)
    tracer = _Tracer(eval_fn, budget=budget)

    t0 = time.monotonic()
    tracer(x)
    wall = time.monotonic() - t0

    return OptimizerResult(
        best_x=tracer.best_x if tracer.best_x is not None else x,
        best_fitness=tracer.best_fitness,
        best_fitness_result=tracer.best_result,
        n_evaluations=len(tracer.history),
        wall_time_s=wall,
        method="uniform",
        seed=seed,
        dimensionality=d,
        history=tracer.history,
        extra={"fixed_point_label": "x = 0.5 everywhere"},
    )
