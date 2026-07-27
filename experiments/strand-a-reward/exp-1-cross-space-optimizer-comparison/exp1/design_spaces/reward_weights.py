"""5-gene reward-weight design space.

Thin wrapper around exp-0's `RewardWeightChromosome`. The `DesignSpace` abstraction
exists so Phase 2's sensory-schedule space can plug into the same optimizer interface
without optimizers caring about encoding details.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
from exp0.baselines.fixed_weights import get_fixed_chromosome
from exp0.ga.chromosome import ChromosomeFactory, GeneConfig, RewardWeightChromosome


@dataclass
class RewardWeightSpace:
    """5-gene continuous space: curiosity, exploration, skill, death_penalty, action_entropy."""

    dimensionality: int = 5
    _factory: ChromosomeFactory = field(init=False, repr=False)
    _gene_configs: List[GeneConfig] = field(init=False, repr=False)

    def __post_init__(self):
        self._factory = ChromosomeFactory()
        self._gene_configs = list(self._factory.gene_configs)

    @property
    def gene_configs(self) -> List[GeneConfig]:
        return self._gene_configs

    def bounds(self):
        """Native [0, 1] bounds for normalized genes."""
        return np.zeros(self.dimensionality), np.ones(self.dimensionality)

    def sample(self, rng: np.random.Generator) -> RewardWeightChromosome:
        genes = rng.random(self.dimensionality)
        return RewardWeightChromosome.from_array(genes, self._gene_configs)

    def decode(self, x: np.ndarray) -> RewardWeightChromosome:
        """Convert a normalized vector into a chromosome."""
        x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
        return RewardWeightChromosome.from_array(x, self._gene_configs)

    def encode(self, chromosome: RewardWeightChromosome) -> np.ndarray:
        return np.asarray(chromosome.to_array(), dtype=float)

    def fixed_chromosome(self, name: str) -> RewardWeightChromosome:
        """Return a named fixed-weight chromosome (extrinsic_only, uniform, hand_tuned, …).

        Mirrors `SensoryScheduleSpace.fixed_chromosome()` so
        `exp1/baselines/_fixed.py` can route through the space uniformly.
        """
        return get_fixed_chromosome(name, gene_configs=self._gene_configs)
