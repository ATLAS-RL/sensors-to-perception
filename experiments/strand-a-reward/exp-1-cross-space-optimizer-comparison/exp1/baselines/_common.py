"""Shared types for the unified `optimize(eval_fn, space, budget, seed)` interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from exp0.ga.chromosome import RewardWeightChromosome
from exp0.ga.evolution import FitnessResult


@dataclass
class EvaluationRecord:
    """One (genes, fitness) evaluation trace entry — used for anytime curves."""

    eval_idx: int
    genes: List[float]
    fitness: float
    success_rate: float


@dataclass
class OptimizerResult:
    """Unified result shape across all 7 optimizers.

    Consumers write results.json from this; anytime curves and cross-method comparisons
    read from `history`.
    """

    best_chromosome: RewardWeightChromosome
    best_fitness: float
    best_fitness_result: FitnessResult
    n_evaluations: int
    wall_time_s: float
    method: str
    seed: int
    history: List[EvaluationRecord] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "seed": self.seed,
            "best_chromosome": self.best_chromosome.to_dict(),
            "best_fitness": float(self.best_fitness),
            "best_fitness_result": {
                "success_rate": float(self.best_fitness_result.success_rate),
                "efficiency": float(self.best_fitness_result.efficiency),
                "average_reward": float(self.best_fitness_result.average_reward),
                "episodes_completed": int(self.best_fitness_result.episodes_completed),
                "total_steps": int(self.best_fitness_result.total_steps),
                "extra_metrics": dict(self.best_fitness_result.extra_metrics),
            },
            "n_evaluations": int(self.n_evaluations),
            "wall_time_s": float(self.wall_time_s),
            "history": [
                {"i": r.eval_idx, "fitness": r.fitness, "success_rate": r.success_rate}
                for r in self.history
            ],
            "extra": self.extra,
        }


class _Tracer:
    """Wraps an eval_fn to capture (genes, fitness) for history.

    Must be used by every optimizer wrapper so anytime curves are populated uniformly.
    """

    def __init__(self, inner_eval_fn):
        self._inner = inner_eval_fn
        self.history: List[EvaluationRecord] = []
        self.best_fitness: float = -np.inf
        self.best_chromosome: Optional[RewardWeightChromosome] = None
        self.best_result: Optional[FitnessResult] = None

    def __call__(self, chromosome: RewardWeightChromosome) -> FitnessResult:
        result = self._inner(chromosome)
        fitness = result.compute_fitness()
        self.history.append(
            EvaluationRecord(
                eval_idx=len(self.history) + 1,
                genes=[float(g) for g in chromosome.to_array()],
                fitness=float(fitness),
                success_rate=float(result.success_rate),
            )
        )
        if fitness > self.best_fitness:
            self.best_fitness = float(fitness)
            self.best_chromosome = chromosome
            self.best_result = result
        return result
