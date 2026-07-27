"""18-gene joint design space = 5-gene reward weights × 13-gene sensory schedule.

Composes `RewardWeightSpace` and `SensoryScheduleSpace`. The normalized
encoding is `x ∈ [0, 1]^18` with the 5 reward genes first, followed by the
13 sensory genes. Decoding yields a `(RewardWeightChromosome, SensorySchedule)`
tuple.

Optimizers treat this exactly like any other `DesignSpace` — they only see
an 18-dimensional [0,1] box. Only the evaluator knows the structural split.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np
from exp0.ga.chromosome import RewardWeightChromosome

from exp5.design_spaces.reward_weights import RewardWeightSpace
from exp5.design_spaces.sensory_schedules import SensoryScheduleSpace
from exp5.sensory.schedule import SensorySchedule


@dataclass
class JointDesignSpace:
    """Cartesian product of the reward-weight and sensory-schedule spaces."""

    reward_space: RewardWeightSpace = field(default_factory=RewardWeightSpace)
    sensory_space: SensoryScheduleSpace = field(default_factory=SensoryScheduleSpace)

    @property
    def dimensionality(self) -> int:
        return self.reward_space.dimensionality + self.sensory_space.dimensionality

    @property
    def reward_slice(self) -> slice:
        return slice(0, self.reward_space.dimensionality)

    @property
    def sensory_slice(self) -> slice:
        return slice(
            self.reward_space.dimensionality,
            self.reward_space.dimensionality + self.sensory_space.dimensionality,
        )

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        r_lo, r_hi = self.reward_space.bounds()
        s_lo, s_hi = self.sensory_space.bounds()
        return np.concatenate([r_lo, s_lo]), np.concatenate([r_hi, s_hi])

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        r = rng.random(self.reward_space.dimensionality)
        s = self.sensory_space.sample(rng)
        return np.concatenate([r, s])

    def decode(self, x: np.ndarray) -> Tuple[RewardWeightChromosome, SensorySchedule]:
        x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
        if x.shape != (self.dimensionality,):
            raise ValueError(
                f"JointDesignSpace.decode expected shape ({self.dimensionality},), got {x.shape}"
            )
        chromosome = self.reward_space.decode(x[self.reward_slice])
        schedule = self.sensory_space.decode(x[self.sensory_slice])
        return chromosome, schedule

    def encode(self, chromosome: RewardWeightChromosome, schedule: SensorySchedule) -> np.ndarray:
        r = self.reward_space.encode(chromosome)
        s = self.sensory_space.encode(schedule)
        return np.concatenate([r, s])
