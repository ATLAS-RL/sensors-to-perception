"""
Learned-attention observation wrapper for exp-4 (emergent foveation).

The agent emits a continuous 81-d softmax mask over a 9x9 tile grid covering
the 63x63 Craftax observation. Each tile's effective blur is modulated:

    sigma(tile) = sigma_max * (1 - mask[tile])

High mask weight -> sharp tile; low mask weight -> maximally blurred tile.
With a uniform mask (1/81), all tiles are nearly fully blurred (one tile's
weight can't "save" the rest). With a one-hot mask, exactly one tile is
sharp and the rest are maximally blurred.

Two execution paths share the same precomputed 5-level Gaussian pyramid:

1. `LearnedAttentionWrapper.set_mask(...)` / `.observation(...)` — numpy path,
   used by the environment-side ObservationWrapper for policy rollouts.
2. `apply_mask_torch(obs_batch, mask_batch)` — fully-differentiable PyTorch
   path, used inside the training loop so that the TD gradient flows through
   the blur back into the mask head. No REINFORCE needed.

Tile indexing convention:
    tile_idx = row * grid_size + col, row, col in [0, grid_size - 1]
    Tile 40 = geometric center (row=4, col=4) for grid_size=9.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

# Grid geometry is fixed by the 63x63 Craftax observation.
NATIVE_SIZE = 63
TILE_SIZE = 7
GRID_SIZE = 9
NUM_TILES = GRID_SIZE * GRID_SIZE  # 81


@dataclass
class AttentionHP:
    """Hyperparameters for the learned-attention blur pyramid."""

    sigma_max: float = 4.0  # peripheral (max) blur sigma, at mask=0
    pyramid_levels: int = 5  # 0 = identity ... levels-1 = sigma_max


def make_blur_pyramid_np(
    obs: np.ndarray,
    sigma_max: float,
    pyramid_levels: int,
) -> np.ndarray:
    """Stack of `pyramid_levels` increasingly blurred versions of `obs`.

    Level 0 is identity; level L-1 uses sigma_max. cv2.GaussianBlur with
    sigma=0 at level 0 skips; higher levels use linear sigma ramp.
    """
    assert pyramid_levels >= 2
    sigmas = np.linspace(0.0, sigma_max, pyramid_levels, dtype=np.float32)
    work = obs.astype(np.float32, copy=False)
    pyramid = np.empty((pyramid_levels,) + work.shape, dtype=np.float32)
    pyramid[0] = work
    for i, s in enumerate(sigmas[1:], start=1):
        pyramid[i] = cv2.GaussianBlur(work, (0, 0), sigmaX=float(s), sigmaY=float(s))
    return pyramid


def _tile_of_each_pixel() -> np.ndarray:
    """(H, W) int array: pixel (y, x) -> tile index in [0, 80]."""
    h = w = NATIVE_SIZE
    out = np.zeros((h, w), dtype=np.int64)
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            y0, y1 = r * TILE_SIZE, (r + 1) * TILE_SIZE
            x0, x1 = c * TILE_SIZE, (c + 1) * TILE_SIZE
            out[y0:y1, x0:x1] = r * GRID_SIZE + c
    return out


_TILE_MAP = _tile_of_each_pixel()  # shared, (63, 63) int64


def _mask_to_level(mask: np.ndarray, pyramid_levels: int) -> np.ndarray:
    """Map a (NUM_TILES,) softmax mask to a per-tile continuous blur level.

    Interpretation: sigma(tile) = sigma_max * (1 - mask[tile]), where mask is
    the raw softmax value in [0, 1]. Level is in [0, pyramid_levels - 1].
    A uniform softmax (~1/81 per tile) yields near-max blur at every tile —
    the "sanity floor" baseline. A one-hot mask at tile k yields level 0
    (identity) at tile k and level L-1 everywhere else.
    """
    scaled = np.clip(mask, 0.0, 1.0)
    level = (1.0 - scaled) * (pyramid_levels - 1)
    return level.astype(np.float32)


class LearnedAttentionWrapper(gym.ObservationWrapper):
    """Gym ObservationWrapper applying per-tile modulated Gaussian blur.

    The agent sets a continuous 81-d softmax mask via `set_mask(mask)`. The
    next `observation(...)` call returns a per-tile blended image where each
    tile is an interpolation between adjacent levels of a precomputed
    Gaussian pyramid.

    Special mask values:
        - `None`          : identity passthrough (pixel baseline).
        - uniform (1/81)  : all tiles near-max blur (sanity floor).
        - one-hot         : exactly one sharp tile; equivalent to exp-3
                            fixed-gaze foveation at that tile.
    """

    def __init__(
        self,
        env: gym.Env,
        hp: Optional[AttentionHP] = None,
    ):
        super().__init__(env)
        self.hp = hp or AttentionHP()
        self._mask: Optional[np.ndarray] = None  # None = identity
        self._identity = True

    # -- Public API -------------------------------------------------------

    def set_mask(self, mask: Optional[np.ndarray]) -> None:
        """Select the attention mask for the next observation.

        Args:
            mask: length-81 float array, softmax-normalized (weights sum to 1).
                  Pass `None` for identity passthrough (baseline).
        """
        if mask is None:
            self._identity = True
            self._mask = None
            return
        mask = np.asarray(mask, dtype=np.float32).reshape(-1)
        if mask.shape[0] != NUM_TILES:
            raise ValueError(f"mask must be length {NUM_TILES}, got {mask.shape[0]}")
        self._identity = False
        self._mask = mask

    def get_mask(self) -> Optional[np.ndarray]:
        return None if self._identity else self._mask.copy()

    def observation(self, obs: np.ndarray) -> np.ndarray:
        """Return RAW observation.

        exp-4's architecture applies the blur inside the agent (both in
        `select_action` and `_update_network`) via `apply_mask_torch` so the
        training-time blur is differentiable. The wrapper therefore acts as a
        mask-state holder only — observation() is a passthrough. The blur is
        applied once, on the PyTorch side.
        """
        return obs

    def blur_np(self, obs: np.ndarray) -> np.ndarray:
        """Utility: apply the current mask's blur to a numpy obs (for analysis/viz)."""
        if self._identity or self._mask is None:
            return obs
        in_dtype = obs.dtype
        work = (
            obs.astype(np.float32) / 255.0
            if in_dtype == np.uint8
            else obs.astype(np.float32, copy=True)
        )
        pyr = make_blur_pyramid_np(work, self.hp.sigma_max, self.hp.pyramid_levels)
        tile_level = _mask_to_level(self._mask, self.hp.pyramid_levels)
        pixel_level = tile_level[_TILE_MAP]
        lo = np.floor(pixel_level).astype(np.int64)
        hi = np.minimum(lo + 1, self.hp.pyramid_levels - 1)
        frac = (pixel_level - lo.astype(np.float32))[..., None]
        y_idx, x_idx = np.meshgrid(np.arange(NATIVE_SIZE), np.arange(NATIVE_SIZE), indexing="ij")
        out = pyr[lo, y_idx, x_idx] * (1.0 - frac) + pyr[hi, y_idx, x_idx] * frac
        return (
            np.clip(out * 255.0, 0, 255).astype(np.uint8)
            if in_dtype == np.uint8
            else out.astype(in_dtype)
        )


# -- Differentiable (PyTorch) path --------------------------------------


def _gaussian_kernel_1d(sigma: float, radius: int) -> torch.Tensor:
    """1-D Gaussian kernel of length 2*radius+1, normalized to sum=1."""
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k = torch.exp(-(x**2) / (2.0 * max(sigma, 1e-6) ** 2))
    return k / k.sum()


class _TorchBlurPyramid:
    """Cached precomputed 1-D Gaussian kernels per level for torch blur.

    Applies each blur level as a separable 1-D convolution along the H and W
    axes. Level 0 is identity; level L-1 uses sigma_max. All tensors live on
    the target device and dtype.
    """

    def __init__(
        self,
        sigma_max: float,
        pyramid_levels: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ):
        self.sigma_max = float(sigma_max)
        self.pyramid_levels = int(pyramid_levels)
        self.device = device
        self.dtype = dtype

        sigmas = np.linspace(0.0, self.sigma_max, self.pyramid_levels, dtype=np.float32)
        self._kernels_h = []  # list of (1,1,1,k) per level
        self._kernels_v = []  # list of (1,1,k,1) per level
        for s in sigmas:
            if s <= 0.0:
                self._kernels_h.append(None)
                self._kernels_v.append(None)
                continue
            radius = max(1, int(np.ceil(3.0 * s)))
            k = _gaussian_kernel_1d(float(s), radius).to(device=device, dtype=dtype)
            self._kernels_h.append(k.view(1, 1, 1, -1))
            self._kernels_v.append(k.view(1, 1, -1, 1))

    def blur(self, obs: torch.Tensor, level: int) -> torch.Tensor:
        """Apply blur at a given pyramid level to (B, C, H, W) obs."""
        kh = self._kernels_h[level]
        kv = self._kernels_v[level]
        if kh is None:
            return obs
        B, C, H, W = obs.shape
        # Separable conv: group per channel so the same 1-D kernel is applied.
        kh_rep = kh.expand(C, 1, 1, -1)
        kv_rep = kv.expand(C, 1, -1, 1)
        pad_h = (kh.shape[-1] - 1) // 2
        pad_v = (kv.shape[-2] - 1) // 2
        x = F.pad(obs, (pad_h, pad_h, 0, 0), mode="replicate")
        x = F.conv2d(x, kh_rep, groups=C)
        x = F.pad(x, (0, 0, pad_v, pad_v), mode="replicate")
        x = F.conv2d(x, kv_rep, groups=C)
        return x

    def stacked(self, obs: torch.Tensor) -> torch.Tensor:
        """Return (L, B, C, H, W) pyramid stack."""
        levels = []
        for L in range(self.pyramid_levels):
            levels.append(self.blur(obs, L))
        return torch.stack(levels, dim=0)


# Cache one pyramid per (device, dtype, sigma_max, pyramid_levels). Craftax
# obs is 63x63 so kernels are tiny; this is negligible memory.
_PYR_CACHE: dict = {}


def _get_pyramid(
    sigma_max: float,
    pyramid_levels: int,
    device: torch.device,
    dtype: torch.dtype,
) -> _TorchBlurPyramid:
    key = (float(sigma_max), int(pyramid_levels), device, dtype)
    pyr = _PYR_CACHE.get(key)
    if pyr is None:
        pyr = _TorchBlurPyramid(sigma_max, pyramid_levels, device, dtype)
        _PYR_CACHE[key] = pyr
    return pyr


def _tile_map_torch(device: torch.device) -> torch.Tensor:
    key = ("tile_map", device)
    t = _PYR_CACHE.get(key)
    if t is None:
        t = torch.from_numpy(_TILE_MAP).to(device=device)
        _PYR_CACHE[key] = t
    return t


def apply_mask_torch(
    obs: torch.Tensor,
    mask: torch.Tensor,
    sigma_max: float = 4.0,
    pyramid_levels: int = 5,
) -> torch.Tensor:
    """Differentiably apply per-tile modulated blur.

    Args:
        obs:  (B, C, H, W) float tensor, H=W=63 expected. Gradient passes through.
        mask: (B, NUM_TILES) float tensor, typically softmax-normalized. The
              mask gradient flows back via the level-interpolation weights.
        sigma_max, pyramid_levels: pyramid config. Must match wrapper's.

    Returns:
        blurred obs: (B, C, H, W). Differentiable in both obs and mask.
    """
    if obs.dim() != 4 or mask.dim() != 2:
        raise ValueError(f"obs must be (B,C,H,W), mask (B,81); got {obs.shape} / {mask.shape}")
    B, C, H, W = obs.shape
    if H != NATIVE_SIZE or W != NATIVE_SIZE:
        raise ValueError(f"obs must be {NATIVE_SIZE}x{NATIVE_SIZE}, got {H}x{W}")
    if mask.shape[1] != NUM_TILES:
        raise ValueError(f"mask length must be {NUM_TILES}, got {mask.shape[1]}")

    device = obs.device
    dtype = obs.dtype
    pyr = _get_pyramid(sigma_max, pyramid_levels, device, dtype)

    # (L, B, C, H, W)
    stack = pyr.stacked(obs)

    # Per-tile continuous level: sigma(tile) = sigma_max * (1 - mask[tile])
    #   level(tile) = (1 - mask[tile]) * (L-1), clipped to [0, L-1].
    scaled = torch.clamp(mask, 0.0, 1.0)  # (B, 81)
    level = (1.0 - scaled) * (pyramid_levels - 1)  # (B, 81)

    # Per-pixel level via tile map.
    tile_map = _tile_map_torch(device)  # (H, W) int64
    pixel_level = level[:, tile_map]  # (B, H, W)

    lo = torch.floor(pixel_level).to(torch.long)
    hi = torch.clamp(lo + 1, max=pyramid_levels - 1)
    frac = (pixel_level - lo.to(dtype)).unsqueeze(1)  # (B, 1, H, W)

    # Gather pyramid values at (lo, hi). stack is (L, B, C, H, W).
    # We want per-pixel selection of level lo / hi.
    # Reshape lo/hi to index the L axis; use advanced indexing.
    # stack[lo, b, :, y, x] for each (b, y, x). We need (B, C, H, W).
    # Easiest: gather per channel.
    # stack_bchw_l = stack.permute(1, 2, 3, 4, 0) -> (B, C, H, W, L)
    stack_bchw_l = stack.permute(1, 2, 3, 4, 0)
    # Gather along the last dim with lo and hi.
    lo_exp = lo.unsqueeze(1).expand(B, C, H, W).unsqueeze(-1)  # (B, C, H, W, 1)
    hi_exp = hi.unsqueeze(1).expand(B, C, H, W).unsqueeze(-1)
    lo_vals = torch.gather(stack_bchw_l, dim=-1, index=lo_exp).squeeze(-1)
    hi_vals = torch.gather(stack_bchw_l, dim=-1, index=hi_exp).squeeze(-1)

    out = lo_vals * (1.0 - frac) + hi_vals * frac
    return out


# -- Baseline mask helpers ---------------------------------------------


def uniform_mask(device: Optional[torch.device] = None) -> np.ndarray | torch.Tensor:
    """Return the uniform 1/81 mask."""
    v = np.full(NUM_TILES, 1.0 / NUM_TILES, dtype=np.float32)
    if device is not None:
        return torch.from_numpy(v).to(device=device)
    return v


def onehot_mask(tile_idx: int, device: Optional[torch.device] = None):
    """Return a one-hot mask at the given tile (fixed-gaze baseline)."""
    v = np.zeros(NUM_TILES, dtype=np.float32)
    v[int(tile_idx)] = 1.0
    if device is not None:
        return torch.from_numpy(v).to(device=device)
    return v


def make_wrapper(env: gym.Env, cfg: Optional[dict] = None) -> LearnedAttentionWrapper:
    """Factory: build a LearnedAttentionWrapper from a Hydra-like dict."""
    if cfg is None:
        hp = AttentionHP()
    else:
        hp = AttentionHP(
            sigma_max=float(cfg.get("sigma_max", 4.0)),
            pyramid_levels=int(cfg.get("pyramid_levels", 5)),
        )
    return LearnedAttentionWrapper(env, hp=hp)
