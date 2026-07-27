"""Sensory development schedule.

Vendored from exp-2-progressive-sensory-development/src/sensory/schedule.py
at commit 68c8edc09543f01c3c939d83845fea06887fa286 ("integrate ray"). Keep
this file byte-compatible with the source; if exp-2 evolves, re-vendor
rather than diverge so Phase 2 results remain comparable to exp-2's
curriculum runs.
"""

import dataclasses
from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class SensorySchedule:
    """
    Decoded sensory development schedule.

    Each dimension has start, end, and midpoint parameters.
    A shared sigmoid steepness (k) controls transition sharpness.

    The schedule maps training progress p in [0,1] to fidelity values
    using sigmoidal interpolation:
        value(p) = start + (end - start) / (1 + exp(-k * (p - midpoint)))
    """

    # Blur: higher sigma = more blur. Develops from blurry to sharp.
    blur_start_sigma: float
    blur_end_sigma: float
    blur_midpoint: float

    # Resolution: develops from low to high resolution.
    resolution_start: float
    resolution_end: float
    resolution_midpoint: float

    # FOV: fraction of full field of view. Develops from tunnel to full vision.
    fov_start: float
    fov_end: float
    fov_midpoint: float

    # Color: alpha blend between grayscale (0) and full color (1).
    color_start_alpha: float
    color_end_alpha: float
    color_midpoint: float

    # Sigmoid steepness for all dimensions
    sigmoid_k: float

    def to_dict(self) -> dict:
        """Convert to plain dict for serialization."""
        return dataclasses.asdict(self)

    def _sigmoid_interp(self, p: float, start: float, end: float, midpoint: float) -> float:
        """Sigmoidal interpolation from start to end."""
        exponent = -self.sigmoid_k * (p - midpoint)
        # Clamp to avoid overflow
        exponent = max(-50.0, min(50.0, exponent))
        return start + (end - start) / (1.0 + np.exp(exponent))

    def get_fidelity(self, p: float) -> Dict[str, float]:
        """
        Get sensory fidelity parameters for a given training progress.

        Args:
            p: Training progress in [0, 1]. 0 = start, 1 = end.

        Returns:
            Dictionary with keys: blur_sigma, resolution, fov_pct, color_alpha
        """
        p = float(np.clip(p, 0.0, 1.0))

        return {
            "blur_sigma": self._sigmoid_interp(
                p, self.blur_start_sigma, self.blur_end_sigma, self.blur_midpoint
            ),
            "resolution": self._sigmoid_interp(
                p, self.resolution_start, self.resolution_end, self.resolution_midpoint
            ),
            "fov_pct": self._sigmoid_interp(p, self.fov_start, self.fov_end, self.fov_midpoint),
            "color_alpha": self._sigmoid_interp(
                p, self.color_start_alpha, self.color_end_alpha, self.color_midpoint
            ),
        }
