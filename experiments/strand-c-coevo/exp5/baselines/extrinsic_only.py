"""Extrinsic-only fixed baseline.

Zeros out every intrinsic reward weight; sensors at full fidelity throughout.
In the joint space, this corresponds to the exp-1 Phase 1 winner's regime —
the headline falsification target for H2 (does extrinsic-only still win when
the search also covers sensors?).

Encoding on the joint 18-D space: reward weights = all zeros, sensory schedule
= "full_perception" (blur=0, resolution=max, fov=1, color=1, sigmoid_k≈10).
"""

from __future__ import annotations

import time
from typing import Any

from ._common import EvalFn, OptimizerResult, _Tracer
from ._fixed_points import extrinsic_only_joint_x


def optimize(
    eval_fn: EvalFn,
    space: Any,
    budget: int = 1,
    seed: int = 42,
    **_: Any,
) -> OptimizerResult:
    d = int(space.dimensionality)
    x = extrinsic_only_joint_x(space)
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
        method="extrinsic_only",
        seed=seed,
        dimensionality=d,
        history=tracer.history,
        extra={"fixed_point_label": "extrinsic_only + full_perception"},
    )
