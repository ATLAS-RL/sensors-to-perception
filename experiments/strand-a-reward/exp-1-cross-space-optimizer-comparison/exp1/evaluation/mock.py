"""Mock evaluator used only for local smoke tests (no training, no GPU).

Produces deterministic, chromosome-dependent FitnessResult values so that optimizer
logic (selection, sampling, crossover, CMA-ES covariance updates) can be exercised
end-to-end in <10 seconds without JAX/Craftax.
"""

from __future__ import annotations

import numpy as np
from exp0.ga.chromosome import RewardWeightChromosome
from exp0.ga.evolution import FitnessResult


class MockEvaluator:
    """Synthetic fitness: a tilted parabola peaked at a dim-dependent optimum.

    The 5-D optimum `[0.6, 0.4, 0.5, 0.3, 0.5]` matches Phase-1 smoke tests.
    For other dimensionalities (e.g. Phase 2's 13-gene sensory space) an
    optimum vector is derived deterministically from the evaluator seed so
    repeated calls with the same seed produce identical smoke results.

    Adds small per-call Gaussian noise so the space looks realistic to
    BO/GA/CMA-ES. Useful for local smoke testing; never use for real
    results.
    """

    OPTIMUM_5D = np.array([0.6, 0.4, 0.5, 0.3, 0.5])

    def __init__(
        self,
        noise_std: float = 0.02,
        seed: int = 0,
        dimensionality: int = 5,
    ):
        self._rng = np.random.default_rng(seed)
        self.noise_std = noise_std
        self.evaluations_count = 0
        self.dimensionality = int(dimensionality)
        if self.dimensionality == 5:
            self._optimum = self.OPTIMUM_5D
        else:
            # Deterministic optimum from the evaluator seed so smoke tests
            # are reproducible across runs at the same seed+dim.
            opt_rng = np.random.default_rng(seed + 17 * self.dimensionality)
            self._optimum = opt_rng.uniform(0.2, 0.8, size=self.dimensionality)

    def __call__(self, chromosome: RewardWeightChromosome) -> FitnessResult:
        self.evaluations_count += 1
        x = np.asarray(chromosome.to_array(), dtype=float)
        if x.shape[0] != self._optimum.shape[0]:
            raise ValueError(
                f"MockEvaluator dimensionality mismatch: chromosome has {x.shape[0]} "
                f"genes, evaluator was built for {self._optimum.shape[0]}."
            )
        distance = float(np.linalg.norm(x - self._optimum))
        base = max(0.0, 1.0 - distance / np.sqrt(len(self._optimum)))
        noise = float(self._rng.normal(0.0, self.noise_std))
        success_rate = float(np.clip(base + noise, 0.0, 1.0))

        return FitnessResult(
            success_rate=success_rate,
            efficiency=success_rate * 0.9,
            average_reward=success_rate * 1.1,
            episodes_completed=10,
            total_steps=500,
            extra_metrics={"mock": True},
        )

    def close(self):
        pass
