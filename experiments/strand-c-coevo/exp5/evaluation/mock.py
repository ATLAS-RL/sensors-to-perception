"""MockEvaluator for local smoke tests (no training, no GPU, no JAX/Craftax).

Produces deterministic, `x`-dependent FitnessResult values so that all 7 optimizers
can be exercised end-to-end in <10 seconds. Used by `scripts/quick_test.py` and
`tests/test_optimizers.py`.
"""

from __future__ import annotations

import numpy as np
from exp0.ga.evolution import FitnessResult


class MockEvaluator:
    """Synthetic fitness: Gaussian bump peaked at an arbitrary interior `optimum`.

    fitness = exp(-||x - optimum||^2 / scale) + small_noise

    This surface is smooth and unimodal, which is enough for smoke-testing optimizers
    without making the test overly stringent. Never use for real results.
    """

    def __init__(
        self,
        dimensionality: int,
        noise_std: float = 0.01,
        seed: int = 0,
        optimum: np.ndarray | None = None,
        scale: float = 2.0,
    ):
        self.d = int(dimensionality)
        self._rng = np.random.default_rng(seed)
        self.noise_std = float(noise_std)
        self.scale = float(scale)
        if optimum is not None:
            opt = np.asarray(optimum, dtype=float).copy()
            if opt.shape != (self.d,):
                raise ValueError(f"optimum shape {opt.shape} != ({self.d},)")
            self.optimum = np.clip(opt, 0.0, 1.0)
        else:
            self.optimum = self._rng.uniform(0.2, 0.8, size=self.d)
        self.evaluations_count = 0

    def __call__(self, x: np.ndarray) -> FitnessResult:
        self.evaluations_count += 1
        x = np.asarray(x, dtype=float)
        if x.shape != (self.d,):
            raise ValueError(f"MockEvaluator expected shape ({self.d},), got {x.shape}")
        distance_sq = float(np.sum((x - self.optimum) ** 2))
        base = float(np.exp(-distance_sq / self.scale))
        noise = float(self._rng.normal(0.0, self.noise_std))
        success_rate = float(np.clip(base + noise, 0.0, 1.0))

        return FitnessResult(
            success_rate=success_rate,
            efficiency=success_rate * 0.9,
            average_reward=success_rate * 1.1,
            episodes_completed=10,
            total_steps=500,
            extra_metrics={"mock": True, "distance_sq": distance_sq},
        )

    def close(self) -> None:  # parity with real evaluator interface
        pass
