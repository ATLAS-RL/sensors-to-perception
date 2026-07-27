"""13-gene sensory-schedule design space.

The 13 genes map 1:1 to exp-2's `SensorySchedule` fields:

    1  blur_start_sigma       in [0.0, 4.0]   — Gaussian blur sigma at p=0
    2  blur_end_sigma         in [0.0, 4.0]   — Gaussian blur sigma at p=1
    3  blur_midpoint          in [0.05, 0.95] — sigmoid center for blur
    4  resolution_start       in [8.0, 63.0]  — downsample target at p=0
    5  resolution_end         in [8.0, 63.0]  — downsample target at p=1
    6  resolution_midpoint    in [0.05, 0.95] — sigmoid center for resolution
    7  fov_start              in [0.2, 1.0]   — FOV fraction at p=0
    8  fov_end                in [0.2, 1.0]   — FOV fraction at p=1
    9  fov_midpoint           in [0.05, 0.95] — sigmoid center for FOV
    10 color_start_alpha      in [0.0, 1.0]   — color-mix at p=0 (0 = grayscale)
    11 color_end_alpha        in [0.0, 1.0]   — color-mix at p=1
    12 color_midpoint         in [0.05, 0.95] — sigmoid center for color
    13 sigmoid_k              in [4.0, 20.0]  — shared transition steepness

Bounds encompass exp-2's 50+ named conditions with headroom. An optimizer
that places `end < start` is expressing an anti-curriculum (degradation
over training) — deliberately kept in the search space so the paper can
distinguish curricular from anti-curricular optima.

The 13-gene vector rides on exp-0's generic `RewardWeightChromosome`
container (which is gene-count-agnostic). The sensory-space-specific
fixed baselines live on `SensoryScheduleSpace.fixed_chromosome()` so
`exp1/baselines/_fixed.py` can stay space-agnostic.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List

import numpy as np
from exp0.ga.chromosome import ChromosomeFactory, GeneConfig, RewardWeightChromosome

if TYPE_CHECKING:
    from exp1.sensory import SensorySchedule


SENSORY_GENE_CONFIGS: List[GeneConfig] = [
    # Blur (3): higher sigma = more blur
    GeneConfig(
        "blur_start_sigma", min_scaled=0.0, max_scaled=4.0, initial_mean=0.5, initial_std=0.2
    ),
    GeneConfig(
        "blur_end_sigma", min_scaled=0.0, max_scaled=4.0, initial_mean=0.0, initial_std=0.15
    ),
    GeneConfig(
        "blur_midpoint", min_scaled=0.05, max_scaled=0.95, initial_mean=0.3, initial_std=0.2
    ),
    # Resolution (3): 8 px (heavy downsample) → 63 px (native)
    GeneConfig(
        "resolution_start", min_scaled=8.0, max_scaled=63.0, initial_mean=0.5, initial_std=0.2
    ),
    GeneConfig(
        "resolution_end", min_scaled=8.0, max_scaled=63.0, initial_mean=1.0, initial_std=0.15
    ),
    GeneConfig(
        "resolution_midpoint", min_scaled=0.05, max_scaled=0.95, initial_mean=0.3, initial_std=0.2
    ),
    # FOV (3): 0.2 (tunnel) → 1.0 (full)
    GeneConfig("fov_start", min_scaled=0.2, max_scaled=1.0, initial_mean=0.5, initial_std=0.2),
    GeneConfig("fov_end", min_scaled=0.2, max_scaled=1.0, initial_mean=1.0, initial_std=0.15),
    GeneConfig("fov_midpoint", min_scaled=0.05, max_scaled=0.95, initial_mean=0.3, initial_std=0.2),
    # Color (3): 0 (grayscale) → 1 (full color)
    GeneConfig(
        "color_start_alpha", min_scaled=0.0, max_scaled=1.0, initial_mean=0.5, initial_std=0.2
    ),
    GeneConfig(
        "color_end_alpha", min_scaled=0.0, max_scaled=1.0, initial_mean=1.0, initial_std=0.15
    ),
    GeneConfig(
        "color_midpoint", min_scaled=0.05, max_scaled=0.95, initial_mean=0.3, initial_std=0.2
    ),
    # Shared sigmoid steepness
    GeneConfig("sigmoid_k", min_scaled=4.0, max_scaled=20.0, initial_mean=0.5, initial_std=0.2),
]


# Sensory-space analogues of Phase 1's fixed baselines. Reward-weight
# analogies don't carry over (rewards are frozen to extrinsic-only during
# Phase 2), so the mapping uses exp-2's named schedules as the natural
# domain-expert anchors.
#
#   extrinsic_only → full_perception  (no sensory degradation at any p)
#   uniform        → all 13 normalized genes = 0.5 (midpoint schedule)
#   hand_tuned     → exp-2 early_clearing(0.2) (bio-inspired curriculum)
#
# Reported in results.json under the Phase-1 method names so anytime
# curves and per-method tables stay directly comparable across spaces.
_FULL_PERCEPTION_SCALED = {
    "blur_start_sigma": 0.0,
    "blur_end_sigma": 0.0,
    "blur_midpoint": 0.5,
    "resolution_start": 63.0,
    "resolution_end": 63.0,
    "resolution_midpoint": 0.5,
    "fov_start": 1.0,
    "fov_end": 1.0,
    "fov_midpoint": 0.5,
    "color_start_alpha": 1.0,
    "color_end_alpha": 1.0,
    "color_midpoint": 0.5,
    "sigmoid_k": 10.0,
}
_EARLY_CLEARING_SCALED = {
    # Bio-inspired midpoints: FOV first, then resolution, blur, color last.
    # Matches exp-2/src/sensory/conditions.py:early_clearing(clear_by=0.2).
    "blur_start_sigma": 2.0,
    "blur_end_sigma": 0.0,
    "blur_midpoint": 0.2 * 0.65,
    "resolution_start": 48.0,
    "resolution_end": 63.0,
    "resolution_midpoint": 0.2 * 0.45,
    "fov_start": 0.7,
    "fov_end": 1.0,
    "fov_midpoint": 0.2 * 0.25,
    "color_start_alpha": 0.5,
    "color_end_alpha": 1.0,
    "color_midpoint": 0.2 * 0.85,
    "sigmoid_k": 15.0,
}


@dataclass
class SensoryScheduleSpace:
    """13-gene continuous space over exp-2's sensory-schedule parameterization."""

    dimensionality: int = 13
    _gene_configs: List[GeneConfig] = field(init=False, repr=False)

    def __post_init__(self):
        self._gene_configs = deepcopy(SENSORY_GENE_CONFIGS)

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

    def materialize(self, chromosome: RewardWeightChromosome) -> "SensorySchedule":
        """Decode a 13-gene chromosome into an exp-2 `SensorySchedule`.

        Imports exp-2's vendored dataclass locally so optimizer modules
        never pay the cv2 import cost at collection time.
        """
        from exp1.sensory import SensorySchedule

        scaled = chromosome.get_scaled_weights()
        return SensorySchedule(**scaled)

    def fixed_chromosome(self, name: str) -> RewardWeightChromosome:
        """Return the Phase-1-named fixed baseline as a sensory-space chromosome.

        See module docstring for the mapping. Unknown names raise KeyError
        with the full list of supported fixed configs.
        """
        if name == "extrinsic_only":
            scaled = _FULL_PERCEPTION_SCALED
        elif name == "hand_tuned":
            scaled = _EARLY_CLEARING_SCALED
        elif name == "uniform":
            # Direct-set normalized genes at 0.5 — bypasses the scaled lookup
            # because uniform has no natural scaled dict (each gene has its
            # own bounds, and "midpoint" means different things across them).
            factory = ChromosomeFactory(gene_configs=deepcopy(self._gene_configs))
            chromosome = factory.create_random()
            chromosome.genes = np.full(self.dimensionality, 0.5, dtype=float)
            return chromosome
        else:
            raise KeyError(
                f"Unknown sensory fixed config '{name}'. "
                f"Available: extrinsic_only, uniform, hand_tuned"
            )

        factory = ChromosomeFactory(gene_configs=deepcopy(self._gene_configs))
        return factory.create_from_weights(scaled)
