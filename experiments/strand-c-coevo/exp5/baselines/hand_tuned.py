"""Hand-tuned fixed baseline.

Reward: domain-expert mid-range values (curiosity=1.0, exploration=0.5, skill=2.0,
death=5.0, entropy=0.05) normalized against exp-0's gene bounds.
Sensory: moderate mild-degradation schedule (blur_end=1, resolution=55,
fov=0.85, color=0.75) — matches exp-2's `fixed_mild` condition.
"""

from __future__ import annotations

import time
from typing import Any

from ._common import EvalFn, OptimizerResult, _Tracer
from ._fixed_points import hand_tuned_joint_x


def optimize(
    eval_fn: EvalFn,
    space: Any,
    budget: int = 1,
    seed: int = 42,
    **_: Any,
) -> OptimizerResult:
    d = int(space.dimensionality)
    x = hand_tuned_joint_x(space)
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
        method="hand_tuned",
        seed=seed,
        dimensionality=d,
        history=tracer.history,
        extra={"fixed_point_label": "hand_tuned_reward + fixed_mild_sensory"},
    )
