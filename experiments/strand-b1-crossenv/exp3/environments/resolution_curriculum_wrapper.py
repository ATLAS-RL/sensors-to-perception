"""
Resolution-curriculum Craftax wrapper.

Downsamples the native 63x63 pixel observation to a step-dependent
`current_px x current_px` grid (INTER_AREA), then upsamples back to 63x63
(INTER_NEAREST) so the CNN input shape is constant throughout training.

Schedule: linear interpolation from `start_px` at step 0 to `end_px` at
`horizon_steps`, clipped to `end_px` beyond. The trainer pushes the
current global_step in via `set_step(step)`; reset() and step() read it
when rendering the returned observation.

This is the Plan 1 lesson follow-up: schedule is in ABSOLUTE training
steps, not a fraction of total_timesteps. A 10k-step curriculum means
the same thing whether the total horizon is 25k or 100k.
"""

from typing import Any, Dict, Optional, Tuple

import cv2
import gymnasium as gym
import numpy as np

from exp3.environments.craftax_wrapper import (
    CRAFTAX_AVAILABLE,
    CraftaxWrapper,
)


class ResolutionCurriculumWrapper(CraftaxWrapper):
    """Pixel Craftax wrapper with step-scheduled effective resolution."""

    def __init__(
        self,
        start_px: int = 16,
        end_px: int = 63,
        horizon_steps: int = 10_000,
        schedule: str = "linear",
        **kwargs,
    ):
        super().__init__(**kwargs)

        if schedule != "linear":
            raise NotImplementedError(f"Only 'linear' schedule is implemented; got {schedule!r}.")
        if start_px < 1 or end_px < 1:
            raise ValueError("start_px and end_px must be >= 1")
        if horizon_steps <= 0:
            raise ValueError("horizon_steps must be > 0")

        self.start_px = int(start_px)
        self.end_px = int(end_px)
        self.horizon_steps = int(horizon_steps)
        self.schedule = schedule

        # Training step, set externally by the trainer. 0 is the default so
        # reset() before any set_step() call renders at start_px.
        self._current_step = 0

        # Final CNN input shape — the observation_space from CraftaxWrapper
        # already has shape (H, W, 3) at the native or resized size; we keep it.

    # ------------------------------------------------------------------
    # Schedule

    def get_current_px(self, step: Optional[int] = None) -> int:
        """Resolution at the given step (defaults to the tracked step)."""
        s = self._current_step if step is None else int(step)
        if s <= 0:
            return self.start_px
        if s >= self.horizon_steps:
            return self.end_px
        frac = s / self.horizon_steps
        px = self.start_px + frac * (self.end_px - self.start_px)
        return int(round(px))

    def set_step(self, step: int) -> None:
        """Update the tracked training step."""
        self._current_step = int(step)

    # ------------------------------------------------------------------
    # Observation pipeline

    def _apply_curriculum(self, obs: np.ndarray) -> np.ndarray:
        """Downsample → upsample obs to the current curriculum resolution.

        Output shape always matches the input shape (the CNN's fixed size).
        """
        px = self.get_current_px()
        out_h, out_w = obs.shape[:2]
        if px >= min(out_h, out_w):
            return obs

        # Preserve dtype / range. CraftaxWrapper normalises to float32 in
        # [0, 1] by default; cv2 is happy with float32.
        small = cv2.resize(obs, (px, px), interpolation=cv2.INTER_AREA)
        back = cv2.resize(small, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
        return back.astype(obs.dtype, copy=False)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs, info = super().reset(seed=seed, options=options)
        info = dict(info)
        info["curriculum_px"] = self.get_current_px()
        return self._apply_curriculum(obs), info

    def step(self, action: int):
        obs, reward, terminated, truncated, info = super().step(action)
        info = dict(info)
        info["curriculum_px"] = self.get_current_px()
        return self._apply_curriculum(obs), reward, terminated, truncated, info


def make_resolution_curriculum_env(
    variant: str = "classic",
    start_px: int = 16,
    end_px: int = 63,
    horizon_steps: int = 10_000,
    schedule: str = "linear",
    max_episode_steps: int = 500,
    seed: Optional[int] = None,
    image_size: Optional[Tuple[int, int]] = None,
    normalize_obs: bool = True,
    **kwargs,
) -> gym.Env:
    """Factory for ResolutionCurriculumWrapper."""
    if not CRAFTAX_AVAILABLE:
        raise ImportError("Craftax is not installed.")
    return ResolutionCurriculumWrapper(
        start_px=start_px,
        end_px=end_px,
        horizon_steps=horizon_steps,
        schedule=schedule,
        variant=variant,
        image_size=image_size,
        normalize_obs=normalize_obs,
        max_episode_steps=max_episode_steps,
        seed=seed,
    )
