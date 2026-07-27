"""Vendored FitnessResult dataclass — extracted from ga/evolution.py.

The full GA-evolution module is not bundled in this release because the
quick_test orchestrator only needs the result type.
"""

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class FitnessResult:
    """Result of fitness evaluation for a chromosome."""

    success_rate: float
    efficiency: float
    average_reward: float
    episodes_completed: int
    total_steps: int
    extra_metrics: Dict[str, float] = field(default_factory=dict)

    def compute_fitness(
        self,
        success_weight: float = 0.4,
        efficiency_weight: float = 0.3,
        reward_weight: float = 0.3,
        early_learning_weight: float = 0.0,
    ) -> float:
        """Compute weighted fitness score."""
        fitness = (
            success_weight * self.success_rate
            + efficiency_weight * self.efficiency
            + reward_weight * self.average_reward
        )
        if early_learning_weight > 0.0:
            early_learning = self.extra_metrics.get("early_learning", 0.0)
            fitness += early_learning_weight * early_learning
        return fitness
