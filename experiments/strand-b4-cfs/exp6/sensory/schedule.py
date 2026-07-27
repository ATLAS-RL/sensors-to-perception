"""
CFS schedule: sigmoidal interpolation over input-side (freq cutoff) and
network-side (kernel-mask radius, CBS smoothing) axes, plus a legacy
exp-2 blur/resolution/FOV/colour axis for the blur_baseline condition.

All axes share a sigmoid steepness k and midpoint mu. For coupled
schedules the input-side axis is offset by coupling_phase.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Dict

import numpy as np


def _sigmoid(p: float, k: float, midpoint: float) -> float:
    exponent = -k * (p - midpoint)
    exponent = max(-50.0, min(50.0, exponent))
    return 1.0 / (1.0 + np.exp(exponent))


def _interp(p: float, start: float, end: float, k: float, midpoint: float) -> float:
    return start + (end - start) * _sigmoid(p, k, midpoint)


@dataclass
class CFSSchedule:
    """Cortical-Frequency Scaffolding schedule."""

    # Dispatch flags consumed by wrapper / encoder:
    input_mode: str = "identity"  # identity | blur | dct_bandpass
    network_mode: str = "identity"  # identity | kernel_mask | cbs

    # Shared sigmoid shape
    k: float = 12.0
    midpoint: float = 0.5
    coupling_phase: float = 0.0  # offset added to input-side midpoint

    # Input-side: DCT band-pass cutoff (fraction of Nyquist)
    freq_cutoff_start: float = 0.25
    freq_cutoff_end: float = 1.0

    # Network-side: kernel-mask central-ring radius (pixels on first conv kernel)
    kernel_radius_start: float = 1.5
    kernel_radius_end: float = 4.0

    # Network-side (CBS baseline): feature-map Gaussian smoothing sigma
    cbs_sigma_start: float = 1.0
    cbs_sigma_end: float = 0.0

    # Input-side legacy (exp-2 blur curriculum — used only by blur_baseline)
    blur_sigma_start: float = 1.5
    blur_sigma_end: float = 0.0
    resolution_start: float = 32.0
    resolution_end: float = 63.0
    fov_start: float = 0.6
    fov_end: float = 1.0
    color_alpha_start: float = 0.3
    color_alpha_end: float = 1.0

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    # ------------------------------------------------------------------
    # Public fidelity accessors
    # ------------------------------------------------------------------

    def get_freq_cutoff(self, p: float) -> float:
        """DCT high-cutoff (fraction of Nyquist) at progress p."""
        p = float(np.clip(p, 0.0, 1.0))
        mp = self.midpoint + self.coupling_phase
        return _interp(p, self.freq_cutoff_start, self.freq_cutoff_end, self.k, mp)

    def get_kernel_radius(self, p: float) -> float:
        """First-conv kernel-mask central radius at progress p."""
        p = float(np.clip(p, 0.0, 1.0))
        return _interp(
            p,
            self.kernel_radius_start,
            self.kernel_radius_end,
            self.k,
            self.midpoint,
        )

    def get_cbs_sigma(self, p: float) -> float:
        """Feature-map Gaussian smoothing sigma at progress p (linear decay)."""
        p = float(np.clip(p, 0.0, 1.0))
        return max(0.0, self.cbs_sigma_start + p * (self.cbs_sigma_end - self.cbs_sigma_start))

    def get_blur_fidelity(self, p: float) -> Dict[str, float]:
        """Legacy exp-2-style blur pipeline fidelity (used by blur_baseline)."""
        p = float(np.clip(p, 0.0, 1.0))
        return {
            "blur_sigma": _interp(
                p, self.blur_sigma_start, self.blur_sigma_end, self.k, self.midpoint
            ),
            "resolution": _interp(
                p, self.resolution_start, self.resolution_end, self.k, self.midpoint
            ),
            "fov_pct": _interp(p, self.fov_start, self.fov_end, self.k, self.midpoint),
            "color_alpha": _interp(
                p, self.color_alpha_start, self.color_alpha_end, self.k, self.midpoint
            ),
        }


# ----------------------------------------------------------------------
# Condition presets
# ----------------------------------------------------------------------


def schedule_for_condition(condition: str, **overrides) -> CFSSchedule:
    """Return a CFSSchedule preset for the given Phase-1 condition."""
    if condition == "pixel_baseline":
        s = CFSSchedule(input_mode="identity", network_mode="identity")
    elif condition == "blur_baseline":
        s = CFSSchedule(input_mode="blur", network_mode="identity")
    elif condition == "cbs_baseline":
        s = CFSSchedule(input_mode="identity", network_mode="cbs")
    elif condition == "cfs_input":
        s = CFSSchedule(input_mode="dct_bandpass", network_mode="identity")
    elif condition == "cfs_net":
        s = CFSSchedule(input_mode="identity", network_mode="kernel_mask")
    elif condition == "cfs_coupled":
        s = CFSSchedule(input_mode="dct_bandpass", network_mode="kernel_mask")
    else:
        raise ValueError(f"Unknown condition: {condition}")
    for key, value in overrides.items():
        if not hasattr(s, key):
            raise KeyError(f"CFSSchedule has no field {key!r}")
        setattr(s, key, value)
    return s
