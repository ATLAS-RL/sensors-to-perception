"""Uniform baseline — equal weight (0.5 normalized) across all genes."""

from typing import Callable

from exp0.ga.chromosome import RewardWeightChromosome
from exp0.ga.evolution import FitnessResult

from ._common import OptimizerResult
from ._fixed import run_fixed


def optimize(
    eval_fn: Callable[[RewardWeightChromosome], FitnessResult],
    space,
    budget: int = 1,
    seed: int = 42,
    **_,
) -> OptimizerResult:
    return run_fixed("uniform", "uniform", eval_fn, space, seed)
