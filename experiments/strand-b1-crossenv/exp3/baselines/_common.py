"""Generic types for the unified `optimize(eval_fn, space, budget, seed)` interface.

Decoupled from exp-0's `RewardWeightChromosome` — operates on plain `np.ndarray`
candidates and a `FitnessResult` dataclass with the same fields.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np


@dataclass
class FitnessResult:
    """Canonical fitness tuple. Composite fitness is computed as:
    fitness = 0.4 * success_rate + 0.3 * efficiency + 0.3 * normalized_reward
    """

    success_rate: float
    efficiency: float
    average_reward: float
    episodes_completed: int = 0
    total_steps: int = 0
    extra_metrics: dict = field(default_factory=dict)

    def compute_fitness(self, reward_norm: float = 100.0) -> float:
        """Composite fitness, matching exp-0 / exp-1 for comparability."""
        normalized_reward = float(np.clip(self.average_reward / reward_norm, 0.0, 1.0))
        return float(0.4 * self.success_rate + 0.3 * self.efficiency + 0.3 * normalized_reward)


@dataclass
class EvaluationRecord:
    """One (candidate, fitness) evaluation record used for anytime curves."""

    eval_idx: int
    candidate: List[float]
    fitness: float
    success_rate: float


@dataclass
class OptimizerResult:
    """Unified result shape across optimizers."""

    best_candidate: np.ndarray
    best_decoded: dict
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
            "best_candidate": [float(x) for x in np.asarray(self.best_candidate).ravel()],
            "best_decoded": {
                k: float(v) if isinstance(v, (int, float, np.floating)) else v
                for k, v in self.best_decoded.items()
            },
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
                    "candidate": r.candidate,
                    "fitness": r.fitness,
                    "success_rate": r.success_rate,
                }
                for r in self.history
            ],
            "extra": self.extra,
        }


class Tracer:
    """Wraps an eval_fn to capture (candidate, fitness) history.

    eval_fn signature:   eval_fn(candidate: np.ndarray) -> FitnessResult
    """

    def __init__(self, inner_eval_fn: Callable[[np.ndarray], FitnessResult], space):
        self._inner = inner_eval_fn
        self._space = space
        self.history: List[EvaluationRecord] = []
        self.best_fitness: float = -np.inf
        self.best_candidate: Optional[np.ndarray] = None
        self.best_decoded: Optional[dict] = None
        self.best_result: Optional[FitnessResult] = None

    def __call__(self, candidate: np.ndarray) -> FitnessResult:
        candidate = np.asarray(candidate, dtype=np.float64).ravel()
        result = self._inner(candidate)
        fitness = result.compute_fitness()
        self.history.append(
            EvaluationRecord(
                eval_idx=len(self.history) + 1,
                candidate=[float(x) for x in candidate],
                fitness=float(fitness),
                success_rate=float(result.success_rate),
            )
        )
        if fitness > self.best_fitness:
            self.best_fitness = float(fitness)
            self.best_candidate = candidate.copy()
            self.best_decoded = self._space.decode(candidate)
            self.best_result = result
        return result
