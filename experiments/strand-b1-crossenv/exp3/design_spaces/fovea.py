"""Fovea 4-D continuous design space.

Dimensions (all mapped from [0,1] → real ranges per config/design_space/fovea.yaml):
    0: fovea_radius         [4, 16] pixels, linear
    1: base_blur            [0.1, 1.5] sigma, linear
    2: peripheral_blur      [2.0, 6.0] sigma, linear
    3: gaze_loss_weight     [1e-4, 1e-2], log-uniform
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from exp3.sensory import FoveaHP


@dataclass
class _DimSpec:
    name: str
    low: float
    high: float
    scale: str  # "linear" or "log"

    def decode(self, u: float) -> float:
        u = float(np.clip(u, 0.0, 1.0))
        if self.scale == "log":
            lo, hi = np.log(self.low), np.log(self.high)
            return float(np.exp(lo + u * (hi - lo)))
        return float(self.low + u * (self.high - self.low))

    def encode(self, v: float) -> float:
        if self.scale == "log":
            lo, hi = np.log(self.low), np.log(self.high)
            return float(np.clip((np.log(v) - lo) / (hi - lo), 0.0, 1.0))
        return float(np.clip((v - self.low) / (self.high - self.low), 0.0, 1.0))


class FoveaDesignSpace:
    """4-D continuous space for BO/random search over fovea hyperparameters."""

    def __init__(
        self,
        fovea_radius: Tuple[float, float] = (4.0, 16.0),
        base_blur: Tuple[float, float] = (0.1, 1.5),
        peripheral_blur: Tuple[float, float] = (2.0, 6.0),
        gaze_loss_weight: Tuple[float, float] = (1.0e-4, 1.0e-2),
    ):
        self._dims = [
            _DimSpec("fovea_radius", fovea_radius[0], fovea_radius[1], "linear"),
            _DimSpec("base_blur", base_blur[0], base_blur[1], "linear"),
            _DimSpec("peripheral_blur", peripheral_blur[0], peripheral_blur[1], "linear"),
            _DimSpec("gaze_loss_weight", gaze_loss_weight[0], gaze_loss_weight[1], "log"),
        ]

    @property
    def dimensionality(self) -> int:
        return len(self._dims)

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """Unit-cube bounds for optimizer interface."""
        return np.zeros(self.dimensionality), np.ones(self.dimensionality)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return rng.random(self.dimensionality)

    def decode(self, x: np.ndarray) -> Dict[str, float]:
        """Decode [0,1]^4 vector to named hyperparameters."""
        x = np.asarray(x, dtype=np.float64).ravel()
        if x.size != self.dimensionality:
            raise ValueError(f"expected {self.dimensionality}-D vector, got size {x.size}")
        return {dim.name: dim.decode(x[i]) for i, dim in enumerate(self._dims)}

    def encode(self, params: Dict[str, float]) -> np.ndarray:
        """Inverse of decode(): map named HPs back to a [0,1]^4 vector."""
        out = np.zeros(self.dimensionality, dtype=np.float64)
        for i, dim in enumerate(self._dims):
            if dim.name in params:
                out[i] = dim.encode(params[dim.name])
        return out

    def decode_to_fovea_hp(
        self, x: np.ndarray, num_blur_levels: int = 5, blur_falloff: float = 0.3
    ) -> FoveaHP:
        """Decode a [0,1]^4 vector directly to a FoveaHP (for trainer consumption)."""
        p = self.decode(x)
        return FoveaHP(
            fovea_radius=p["fovea_radius"],
            base_blur=p["base_blur"],
            peripheral_blur=p["peripheral_blur"],
            blur_falloff=blur_falloff,
            num_blur_levels=num_blur_levels,
        )
