"""
2-D DCT radial band-pass transform for CFS input-side curriculum.

A square H×H×3 RGB observation in [0,1] is DCT-II transformed per channel,
multiplied by a radial band-pass mask in frequency space, and inverse-DCT-II
reconstructed. The mask keeps frequencies whose radial index r = sqrt(u^2+v^2)
satisfies f_lo * R <= r <= f_hi * R, where R = H-1 (max DCT frequency index).

scipy.fft.dctn / idctn with norm='ortho' gives a unitary transform.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.fft import dctn, idctn


@lru_cache(maxsize=64)
def _radial_index(size: int) -> np.ndarray:
    """Radial index (frequency magnitude) for an (size, size) DCT grid."""
    idx = np.arange(size, dtype=np.float32)
    uu, vv = np.meshgrid(idx, idx, indexing="ij")
    return np.sqrt(uu**2 + vv**2).astype(np.float32)


def build_radial_mask(size: int, f_lo: float, f_hi: float) -> np.ndarray:
    """Build a hard radial band-pass mask over the DCT grid.

    Args:
        size: grid side length.
        f_lo: low cutoff as a fraction of the max radial index (0..1).
        f_hi: high cutoff as a fraction of the max radial index (0..1).

    Returns:
        (size, size) float32 mask with entries in {0.0, 1.0}.
    """
    if size < 1:
        raise ValueError("size must be >= 1")
    f_lo = float(np.clip(f_lo, 0.0, 1.0))
    f_hi = float(np.clip(f_hi, 0.0, 1.0))
    if f_hi < f_lo:
        f_hi = f_lo
    r = _radial_index(size)
    r_max = (size - 1) * np.sqrt(2.0)  # max radial index in [0, (N-1)*sqrt(2)]
    # Tiny epsilon so the corner pixel is included when f_hi==1.0 despite
    # float32 sqrt noise.
    eps = 1e-4
    r_lo = f_lo * r_max - (eps if f_lo > 0 else 0.0)
    r_hi = f_hi * r_max + eps
    mask = ((r >= r_lo) & (r <= r_hi)).astype(np.float32)
    return mask


def dct_bandpass(obs: np.ndarray, f_lo: float, f_hi: float) -> np.ndarray:
    """Apply a radial DCT band-pass mask to an RGB observation.

    Args:
        obs: (H, W, 3) float32 image in [0, 1]; requires H == W.
        f_lo: low cutoff (fraction of max radial index).
        f_hi: high cutoff (fraction of max radial index).

    Returns:
        (H, W, 3) float32 image clipped to [0, 1].
    """
    if obs.ndim != 3 or obs.shape[0] != obs.shape[1]:
        raise ValueError(f"Expected a square (H, H, C) image, got shape {obs.shape}")
    size = obs.shape[0]
    mask = build_radial_mask(size, f_lo, f_hi)
    out = np.empty_like(obs, dtype=np.float32)
    for c in range(obs.shape[2]):
        coeffs = dctn(obs[:, :, c].astype(np.float64), norm="ortho")
        filtered = coeffs * mask
        out[:, :, c] = idctn(filtered, norm="ortho").astype(np.float32)
    return np.clip(out, 0.0, 1.0)


def dct_lowpass(obs: np.ndarray, f_hi: float) -> np.ndarray:
    """Shortcut for a low-pass schedule (f_lo = 0)."""
    return dct_bandpass(obs, 0.0, f_hi)
