"""Shared types for the unified `optimize(eval_fn, space, budget, seed)` interface.

Every exp-5 optimizer operates in the normalized box `x ∈ [0, 1]^d`, where
`d = space.dimensionality`. The eval_fn is responsible for decoding `x` to
whatever concrete object (chromosome, schedule, or both) is needed for
training, and for returning a `FitnessResult`.

This contract generalises cleanly across the three spaces used in the thesis:
  - 5-D reward weights (exp-0 / exp-1 legacy)
  - 13-D sensory schedules (exp-2)
  - 18-D joint (exp-5)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np
from exp0.ga.evolution import FitnessResult

EvalFn = Callable[[np.ndarray], FitnessResult]


@dataclass
class EvaluationRecord:
    """One (x, fitness) evaluation trace entry — used for anytime curves."""

    eval_idx: int
    x: List[float]  # normalized [0, 1]^d encoding
    fitness: float
    success_rate: float


@dataclass
class OptimizerResult:
    """Unified result shape across all 7 optimizers, space-agnostic."""

    best_x: np.ndarray
    best_fitness: float
    best_fitness_result: FitnessResult
    n_evaluations: int
    wall_time_s: float
    method: str
    seed: int
    dimensionality: int
    history: List[EvaluationRecord] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "seed": self.seed,
            "dimensionality": int(self.dimensionality),
            "best_x": [float(v) for v in self.best_x],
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
                {
                    "i": r.eval_idx,
                    "x": list(r.x),
                    "fitness": r.fitness,
                    "success_rate": r.success_rate,
                }
                for r in self.history
            ],
            "extra": self.extra,
        }


class _Tracer:
    """Wraps an eval_fn to capture (x, fitness) for history + best-so-far.

    Also enforces budget: once `budget` evals have been recorded, subsequent
    calls short-circuit and return the last FitnessResult without invoking
    the inner eval_fn. This lets optimizers like CMA-ES (which evaluate in
    population batches) stop at the exact budget boundary without custom
    per-optimizer logic.
    """

    def __init__(self, inner_eval_fn: EvalFn, budget: Optional[int] = None):
        self._inner = inner_eval_fn
        self._budget = budget
        self.history: List[EvaluationRecord] = []
        self.best_fitness: float = -np.inf
        self.best_x: Optional[np.ndarray] = None
        self.best_result: Optional[FitnessResult] = None
        self._last_result: Optional[FitnessResult] = None

    @property
    def budget_exhausted(self) -> bool:
        return self._budget is not None and len(self.history) >= self._budget

    def __call__(self, x: np.ndarray) -> FitnessResult:
        x = np.asarray(x, dtype=float)
        if self.budget_exhausted:
            # Short-circuit without consuming compute.
            return self._last_result  # type: ignore[return-value]

        result = self._inner(x)
        fitness = result.compute_fitness()
        self.history.append(
            EvaluationRecord(
                eval_idx=len(self.history) + 1,
                x=[float(v) for v in x],
                fitness=float(fitness),
                success_rate=float(result.success_rate),
            )
        )
        if fitness > self.best_fitness:
            self.best_fitness = float(fitness)
            self.best_x = np.asarray(x, dtype=float).copy()
            self.best_result = result
        self._last_result = result
        return result
