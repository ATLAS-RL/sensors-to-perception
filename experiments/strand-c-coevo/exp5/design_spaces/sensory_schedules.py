"""13-gene sensory-schedule design space.

Maps a normalized vector `x ∈ [0, 1]^13` to a `SensorySchedule` with
native bounds matching the exp-2 sensory-development gene specification.

Gene order (choose once, do not reshuffle — the optimizer state and
results.json history depend on this ordering):

    0  blur_start_sigma      ∈ [0.0, 5.0]
    1  blur_end_sigma        ∈ [0.0, 5.0]
    2  blur_midpoint         ∈ [0.0, 1.0]
    3  resolution_start      ∈ [16.0, 63.0]
    4  resolution_end        ∈ [16.0, 63.0]
    5  resolution_midpoint   ∈ [0.0, 1.0]
    6  fov_start             ∈ [0.25, 1.0]
    7  fov_end               ∈ [0.25, 1.0]
    8  fov_midpoint          ∈ [0.0, 1.0]
    9  color_start_alpha     ∈ [0.0, 1.0]
   10  color_end_alpha       ∈ [0.0, 1.0]
   11  color_midpoint        ∈ [0.0, 1.0]
   12  sigmoid_k             ∈ [1.0, 20.0]

Lower bounds on `resolution` and `fov` were tightened from the exp-2 ranges
([0, 63] and [0, 1]) to avoid degenerate 1-pixel / fully-blind observations
that would make the training signal meaningless. See PLAN.md §Design.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np

from exp5.sensory.schedule import SensorySchedule

# Per-dimension bounds in native (decoded) units.
_BOUNDS_LO: np.ndarray = np.array(
    [
        0.0,  # 0  blur_start_sigma
        0.0,  # 1  blur_end_sigma
        0.0,  # 2  blur_midpoint
        16.0,  # 3  resolution_start
        16.0,  # 4  resolution_end
        0.0,  # 5  resolution_midpoint
        0.25,  # 6  fov_start
        0.25,  # 7  fov_end
        0.0,  # 8  fov_midpoint
        0.0,  # 9  color_start_alpha
        0.0,  # 10 color_end_alpha
        0.0,  # 11 color_midpoint
        1.0,  # 12 sigmoid_k
    ],
    dtype=float,
)

_BOUNDS_HI: np.ndarray = np.array(
    [
        5.0,  # 0  blur_start_sigma
        5.0,  # 1  blur_end_sigma
        1.0,  # 2  blur_midpoint
        63.0,  # 3  resolution_start
        63.0,  # 4  resolution_end
        1.0,  # 5  resolution_midpoint
        1.0,  # 6  fov_start
        1.0,  # 7  fov_end
        1.0,  # 8  fov_midpoint
        1.0,  # 9  color_start_alpha
        1.0,  # 10 color_end_alpha
        1.0,  # 11 color_midpoint
        20.0,  # 12 sigmoid_k
    ],
    dtype=float,
)


GENE_NAMES: Tuple[str, ...] = (
    "blur_start_sigma",
    "blur_end_sigma",
    "blur_midpoint",
    "resolution_start",
    "resolution_end",
    "resolution_midpoint",
    "fov_start",
    "fov_end",
    "fov_midpoint",
    "color_start_alpha",
    "color_end_alpha",
    "color_midpoint",
    "sigmoid_k",
)


@dataclass
class SensoryScheduleSpace:
    """13-gene continuous space for sensory-development schedules."""

    dimensionality: int = 13
    _lo: np.ndarray = field(default_factory=lambda: _BOUNDS_LO.copy(), repr=False)
    _hi: np.ndarray = field(default_factory=lambda: _BOUNDS_HI.copy(), repr=False)

    @property
    def gene_names(self) -> Tuple[str, ...]:
        return GENE_NAMES

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """Normalized [0, 1] bounds — optimizers search in normalized space."""
        return np.zeros(self.dimensionality), np.ones(self.dimensionality)

    def native_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """Native bounds (the ones `decode` maps to). For diagnostics only."""
        return self._lo.copy(), self._hi.copy()

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return rng.random(self.dimensionality)

    def decode(self, x: np.ndarray) -> SensorySchedule:
        x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
        if x.shape != (self.dimensionality,):
            raise ValueError(
                f"SensoryScheduleSpace.decode expected shape "
                f"({self.dimensionality},), got {x.shape}"
            )
        native = self._lo + x * (self._hi - self._lo)
        return SensorySchedule(
            blur_start_sigma=float(native[0]),
            blur_end_sigma=float(native[1]),
            blur_midpoint=float(native[2]),
            resolution_start=float(native[3]),
            resolution_end=float(native[4]),
            resolution_midpoint=float(native[5]),
            fov_start=float(native[6]),
            fov_end=float(native[7]),
            fov_midpoint=float(native[8]),
            color_start_alpha=float(native[9]),
            color_end_alpha=float(native[10]),
            color_midpoint=float(native[11]),
            sigmoid_k=float(native[12]),
        )

    def encode(self, schedule: SensorySchedule) -> np.ndarray:
        native = np.array(
            [
                schedule.blur_start_sigma,
                schedule.blur_end_sigma,
                schedule.blur_midpoint,
                schedule.resolution_start,
                schedule.resolution_end,
                schedule.resolution_midpoint,
                schedule.fov_start,
                schedule.fov_end,
                schedule.fov_midpoint,
                schedule.color_start_alpha,
                schedule.color_end_alpha,
                schedule.color_midpoint,
                schedule.sigmoid_k,
            ],
            dtype=float,
        )
        # Invert the decode mapping. Assumes native ∈ [lo, hi]; clips if out of range.
        x = (native - self._lo) / (self._hi - self._lo)
        return np.clip(x, 0.0, 1.0)
