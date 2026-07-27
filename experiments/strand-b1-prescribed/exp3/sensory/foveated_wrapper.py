"""
Foveated observation wrapper for Craftax.

Applies a radially-ramping Gaussian blur centered on a selected tile of a 9x9
grid over the 63x63 RGB observation. At init, 81 precomputed ring-index masks
are cached (one per tile center). `set_gaze(tile_idx)` selects the active mask;
`observation()` then applies N discrete blur levels (one GaussianBlur per level)
and selects the per-pixel output via the ring mask.

The wrapper preserves the observation shape and dtype so it composes with any
downstream CNN encoder.

Tile indexing convention:
    tile_idx = row * grid_size + col,  row, col in [0, grid_size - 1]
    Tile 40 is the geometric center (row=4, col=4) for grid_size=9.

Identity passthrough:
    `set_gaze(-1)` disables blur — useful for baselines and tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import gymnasium as gym
import numpy as np


@dataclass
class FoveaHP:
    """Foveation hyperparameters — shared between wrapper init and design-space decode."""

    fovea_radius: float = 8.0
    base_blur: float = 0.5
    peripheral_blur: float = 4.0
    blur_falloff: float = 0.3
    num_blur_levels: int = 5
    grid_size: int = 9


class FoveatedObservationWrapper(gym.ObservationWrapper):
    """Gym ObservationWrapper applying discrete-ring foveated blur.

    The wrapper must be wrapped AROUND an env producing HxWx3 float32/uint8
    observations (Craftax's native 63x63x3 RGB). observation_space is unchanged.
    """

    NATIVE_SIZE = 63

    def __init__(
        self,
        env: gym.Env,
        hp: Optional[FoveaHP] = None,
    ):
        super().__init__(env)
        self.hp = hp or FoveaHP()
        self.GRID_SIZE = int(self.hp.grid_size)
        if self.NATIVE_SIZE % self.GRID_SIZE != 0:
            raise ValueError(
                f"grid_size={self.GRID_SIZE} must divide NATIVE_SIZE={self.NATIVE_SIZE} evenly. "
                f"Valid choices on a 63x63 substrate: 1, 3, 7, 9, 21, 63."
            )
        self.TILE_SIZE = self.NATIVE_SIZE // self.GRID_SIZE
        self.NUM_TILES = self.GRID_SIZE * self.GRID_SIZE
        self._active_gaze_idx = self.NUM_TILES // 2  # geometric centre tile
        self._identity = False

        # Discrete blur sigmas for levels 0..N-1.
        # Level 0 is "no blur" (inside fovea), ramping to peripheral_blur.
        num_levels = max(2, int(self.hp.num_blur_levels))
        self._blur_sigmas = np.linspace(
            self.hp.base_blur, self.hp.peripheral_blur, num_levels
        ).astype(np.float32)
        self._blur_sigmas[0] = 0.0  # ensure innermost ring is identity

        # Precompute 81 ring-index masks: [num_tiles, H, W] int32 in [0, num_levels-1]
        self._ring_indices = self._precompute_ring_indices(num_levels)

    def _precompute_ring_indices(self, num_levels: int) -> np.ndarray:
        """For each of 81 tile centers, compute a ring-index mask over the image."""
        h = w = self.NATIVE_SIZE
        ys = np.arange(h, dtype=np.float32)
        xs = np.arange(w, dtype=np.float32)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")

        # Distance at which each successive ring begins beyond the fovea.
        # Chosen so the outermost ring is reached at roughly the image diagonal.
        # ring_step controls how fast blur ramps up with pixel distance.
        # blur_falloff is "blur per pixel"; invert to "pixels per blur level step".
        sigma_span = max(self.hp.peripheral_blur - self.hp.base_blur, 1e-3)
        falloff = max(self.hp.blur_falloff, 1e-3)
        ring_step = (sigma_span / max(num_levels - 1, 1)) / falloff  # pixels per level

        out = np.zeros((self.NUM_TILES, h, w), dtype=np.int32)
        for r in range(self.GRID_SIZE):
            for c in range(self.GRID_SIZE):
                idx = r * self.GRID_SIZE + c
                cy = r * self.TILE_SIZE + self.TILE_SIZE / 2.0
                cx = c * self.TILE_SIZE + self.TILE_SIZE / 2.0
                dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

                beyond = np.maximum(0.0, dist - self.hp.fovea_radius)
                level = np.floor(beyond / max(ring_step, 1e-3)).astype(np.int32)
                level = np.clip(level, 0, num_levels - 1)
                # Explicit 0 inside fovea (robust to float noise)
                level[dist < self.hp.fovea_radius] = 0
                out[idx] = level
        return out

    # -- Public API ---------------------------------------------------------

    def set_gaze(self, tile_idx: int) -> None:
        """Select which tile is the fovea center.

        Args:
            tile_idx: Integer in [0, 80]. Special value -1 disables blur
                      (identity passthrough) for baselines.
        """
        if tile_idx == -1:
            self._identity = True
            return
        self._identity = False
        if tile_idx < 0 or tile_idx >= self.NUM_TILES:
            raise ValueError(f"tile_idx {tile_idx} out of range [0, {self.NUM_TILES - 1}]")
        self._active_gaze_idx = int(tile_idx)

    def get_gaze(self) -> int:
        """Return the currently-active tile index, or -1 if identity mode."""
        return -1 if self._identity else self._active_gaze_idx

    def observation(self, obs: np.ndarray) -> np.ndarray:
        """Apply foveated blur to the observation using the active ring mask."""
        if self._identity:
            return obs

        ring_mask = self._ring_indices[self._active_gaze_idx]
        # Work in float32 for cv2 stability; cast back at end.
        in_dtype = obs.dtype
        if in_dtype == np.uint8:
            work = obs.astype(np.float32) / 255.0
        else:
            work = obs.astype(np.float32, copy=True)

        out = work.copy()
        num_levels = len(self._blur_sigmas)
        for level in range(1, num_levels):
            sigma = float(self._blur_sigmas[level])
            if sigma <= 0.0:
                continue
            blurred = cv2.GaussianBlur(work, (0, 0), sigmaX=sigma, sigmaY=sigma)
            mask = ring_mask == level
            out[mask] = blurred[mask]

        if in_dtype == np.uint8:
            out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
        else:
            out = out.astype(in_dtype)
        return out


def make_foveated_wrapper(env: gym.Env, cfg: Optional[dict] = None) -> FoveatedObservationWrapper:
    """Factory that builds a FoveatedObservationWrapper from a Hydra-like dict."""
    if cfg is None:
        hp = FoveaHP()
    else:
        hp = FoveaHP(
            fovea_radius=float(cfg.get("fovea_radius", 8.0)),
            base_blur=float(cfg.get("base_blur", 0.5)),
            peripheral_blur=float(cfg.get("peripheral_blur", 4.0)),
            blur_falloff=float(cfg.get("blur_falloff", 0.3)),
            num_blur_levels=int(cfg.get("num_blur_levels", 5)),
            grid_size=int(cfg.get("grid_size", 9)),
        )
    return FoveatedObservationWrapper(env, hp=hp)
