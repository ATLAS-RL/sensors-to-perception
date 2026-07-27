"""Shared logic for fixed-chromosome baselines (extrinsic-only, uniform, hand-tuned).

These are single-point evaluations — the "budget" is ignored because there's nothing
to optimize. Conceptually they're a no-op optimizer that just reports what the fixed
chromosome scores.
"""

from __future__ import annotations

import time
from typing import Callable

from exp0.ga.chromosome import RewardWeightChromosome
from exp0.ga.evolution import FitnessResult

from ._common import OptimizerResult, _Tracer


def run_fixed(
    name: str,
    fixed_config: str,
    eval_fn: Callable[[RewardWeightChromosome], FitnessResult],
    space,
    seed: int,
) -> OptimizerResult:
    # Route through the space so reward-weight and sensory-schedule spaces
    # can provide their own fixed-baseline semantics.
    chromosome = space.fixed_chromosome(fixed_config)

    tracer = _Tracer(eval_fn)
    t0 = time.monotonic()
    tracer(chromosome)
    wall = time.monotonic() - t0

    return OptimizerResult(
        best_chromosome=tracer.best_chromosome,
        best_fitness=tracer.best_fitness,
        best_fitness_result=tracer.best_result,
        n_evaluations=len(tracer.history),
        wall_time_s=wall,
        method=name,
        seed=seed,
        history=tracer.history,
        extra={"fixed_config": fixed_config},
    )
