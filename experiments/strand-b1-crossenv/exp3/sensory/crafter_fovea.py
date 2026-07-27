"""
Foveated observation wrapper (ported from exp-3, generalised for exp-7).

Applies a radially-ramping Gaussian blur centered on a selected tile of a
``grid_size`` x ``grid_size`` grid over the ``native_size`` x ``native_size``
RGB observation. At init, ``grid_size**2`` precomputed ring-index masks are
cached (one per tile center). ``set_gaze(tile_idx)`` selects the active mask;
``observation()`` then applies N discrete blur levels and selects the
per-pixel output via the ring mask.

Generalisation vs the exp-3 port:

  * ``native_size`` and ``grid_size`` are now constructor args. Defaults are
    exp-3's (63 / 9) for backwards compat with the exp-3 winning HP vector.
    Crafter is 64 / 8 (see ``make_crafter_fovea_hp``).

The wrapper preserves observation shape and dtype so it composes with any
downstream encoder — including Δ-IRIS's tokenizer / transformer world model.

Tile indexing:
    tile_idx = row * grid_size + col,  row, col in [0, grid_size - 1]
    Center is ``grid_size**2 // 2``.

Identity passthrough:
    ``set_gaze(-1)`` disables blur — useful for baselines and tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

# gymnasium is only needed for the gymnasium-flavor wrapper subclass below.
# _FoveationCore and crafter_fovea_hp have no gymnasium dependency and are used
# directly by exp7.environments.crafter_wrapper (which works with legacy gym
# 0.21.x, Δ-IRIS's API). Guard the import so environments with only legacy gym
# can still import the core + helper.
try:
    import gymnasium as gym  # type: ignore

    _HAS_GYM = True
except ImportError:  # pragma: no cover
    gym = None  # type: ignore
    _HAS_GYM = False


@dataclass
class FoveaHP:
    """Foveation hyperparameters. Defaults are exp-3's BO-TPE winner."""

    fovea_radius: float = 13.53
    base_blur: float = 0.946
    peripheral_blur: float = 5.63
    blur_falloff: float = 0.3
    num_blur_levels: int = 5
    # Geometry. Default (63, 9) matches exp-3 / Craftax-Classic.
    # For Crafter (64x64), use native_size=64, grid_size=8.
    native_size: int = 63
    grid_size: int = 9


def crafter_fovea_hp(
    fovea_radius: float = 13.53, base_blur: float = 0.946, peripheral_blur: float = 5.63
) -> FoveaHP:
    """Convenience: exp-3 HP envelope scaled to Crafter's 64x64 / 8x8 geometry."""
    return FoveaHP(
        fovea_radius=fovea_radius,
        base_blur=base_blur,
        peripheral_blur=peripheral_blur,
        native_size=64,
        grid_size=8,
    )


class _FoveationCore:
    """Stateless foveation compute, shared by the gym and embodied wrappers."""

    def __init__(self, hp: FoveaHP):
        self.hp = hp
        num_levels = max(2, int(hp.num_blur_levels))
        self._blur_sigmas = np.linspace(hp.base_blur, hp.peripheral_blur, num_levels).astype(
            np.float32
        )
        self._blur_sigmas[0] = 0.0
        self._ring_indices = self._precompute_ring_indices(num_levels)

        self.tile_size = hp.native_size / hp.grid_size  # may be float
        self.num_tiles = hp.grid_size * hp.grid_size
        # Geometric centre of the grid: (row g//2, col g//2). Odd grids get the exact
        # centre tile (40 on 9x9); even grids have no single centre, and (g//2, g//2)
        # is one of the four central tiles (36 on 8x8). The previous num_tiles // 2
        # put even grids at (g//2, 0), the LEFT EDGE (tile 32 on 8x8) — audit F3; see
        # the 2026-07-12 addendum in runs/2026-06-20_01-40_slice02-crafter-crossenv/run.md.
        self.center_tile = (hp.grid_size // 2) * hp.grid_size + (hp.grid_size // 2)

    @property
    def num_blur_levels(self) -> int:
        return int(len(self._blur_sigmas))

    def _precompute_ring_indices(self, num_levels: int) -> np.ndarray:
        h = w = self.hp.native_size
        gs = self.hp.grid_size
        ts = h / gs

        ys = np.arange(h, dtype=np.float32)
        xs = np.arange(w, dtype=np.float32)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")

        sigma_span = max(self.hp.peripheral_blur - self.hp.base_blur, 1e-3)
        falloff = max(self.hp.blur_falloff, 1e-3)
        ring_step = (sigma_span / max(num_levels - 1, 1)) / falloff

        out = np.zeros((gs * gs, h, w), dtype=np.int32)
        for r in range(gs):
            for c in range(gs):
                idx = r * gs + c
                cy = r * ts + ts / 2.0
                cx = c * ts + ts / 2.0
                dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

                beyond = np.maximum(0.0, dist - self.hp.fovea_radius)
                level = np.floor(beyond / max(ring_step, 1e-3)).astype(np.int32)
                level = np.clip(level, 0, num_levels - 1)
                level[dist < self.hp.fovea_radius] = 0
                out[idx] = level
        return out

    def apply(self, obs: np.ndarray, tile_idx: int) -> np.ndarray:
        """Apply the foveation transform for a given tile. Preserves shape/dtype."""
        ring_mask = self._ring_indices[tile_idx]
        in_dtype = obs.dtype
        if in_dtype == np.uint8:
            work = obs.astype(np.float32) / 255.0
        else:
            work = obs.astype(np.float32, copy=True)

        out = work.copy()
        for level in range(1, self.num_blur_levels):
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


if _HAS_GYM:
    _Base = gym.ObservationWrapper
else:
    _Base = object  # type: ignore


class FoveatedObservationWrapper(_Base):  # type: ignore[misc]
    """Gymnasium-flavor foveation wrapper. Used by the Mac-side smoke tests.

    Δ-IRIS training uses ``exp7.environments.crafter_wrapper.FoveatedCrafterEnv``
    (legacy gym 0.21 API) instead of this gymnasium-flavor wrapper.
    """

    def __init__(self, env, hp: Optional[FoveaHP] = None):
        if not _HAS_GYM:
            raise RuntimeError(
                "gymnasium is required for FoveatedObservationWrapper. "
                "Install gymnasium, or use exp7.sensory.foveated_wrapper._FoveationCore "
                "directly for non-gym integrations (e.g. the Δ-IRIS launcher)."
            )
        super().__init__(env)
        self._core = _FoveationCore(hp or FoveaHP())
        self._active_gaze_idx = self._core.center_tile
        self._identity = False

    # Kept for import-compat with exp-3 downstream code. Prefer reading
    # values off the wrapped FoveaHP.
    @property
    def NATIVE_SIZE(self) -> int:  # noqa: N802
        return self._core.hp.native_size

    @property
    def GRID_SIZE(self) -> int:  # noqa: N802
        return self._core.hp.grid_size

    @property
    def NUM_TILES(self) -> int:  # noqa: N802
        return self._core.num_tiles

    @property
    def hp(self) -> FoveaHP:
        return self._core.hp

    def set_gaze(self, tile_idx: int) -> None:
        if tile_idx == -1:
            self._identity = True
            return
        self._identity = False
        if tile_idx < 0 or tile_idx >= self._core.num_tiles:
            raise ValueError(f"tile_idx {tile_idx} out of range [0, {self._core.num_tiles - 1}]")
        self._active_gaze_idx = int(tile_idx)

    def get_gaze(self) -> int:
        return -1 if self._identity else self._active_gaze_idx

    def observation(self, obs: np.ndarray) -> np.ndarray:
        if self._identity:
            return obs
        return self._core.apply(obs, self._active_gaze_idx)


def make_foveated_wrapper(env: gym.Env, cfg: Optional[dict] = None) -> FoveatedObservationWrapper:
    if cfg is None:
        hp = FoveaHP()
    else:
        hp = FoveaHP(
            fovea_radius=float(cfg.get("fovea_radius", FoveaHP.fovea_radius)),
            base_blur=float(cfg.get("base_blur", FoveaHP.base_blur)),
            peripheral_blur=float(cfg.get("peripheral_blur", FoveaHP.peripheral_blur)),
            blur_falloff=float(cfg.get("blur_falloff", FoveaHP.blur_falloff)),
            num_blur_levels=int(cfg.get("num_blur_levels", FoveaHP.num_blur_levels)),
            native_size=int(cfg.get("native_size", FoveaHP.native_size)),
            grid_size=int(cfg.get("grid_size", FoveaHP.grid_size)),
        )
    return FoveatedObservationWrapper(env, hp=hp)
