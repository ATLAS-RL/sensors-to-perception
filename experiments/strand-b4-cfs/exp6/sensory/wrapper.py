"""
DevelopmentalObservationWrapper — dispatches input-side curricula per
the schedule's `input_mode` flag. Supports:

- identity: pass observation through unchanged.
- blur: exp-2 Mild pipeline (colour → FOV → Gaussian blur → resolution).
- dct_bandpass: radial DCT band-pass (CFS input-side mechanism).

Keeps observation shape/dtype stable for downstream CNN.
"""

from __future__ import annotations

import cv2
import gymnasium as gym
import numpy as np

from .frequency import dct_bandpass
from .schedule import CFSSchedule


class DevelopmentalObservationWrapper(gym.ObservationWrapper):
    """gym wrapper that applies the input-side CFS transform at each step."""

    NATIVE_SIZE = 63

    def __init__(self, env: gym.Env, schedule: CFSSchedule):
        super().__init__(env)
        self.schedule = schedule
        self._progress: float = 0.0

        # FOV geometry (only used for blur_baseline)
        h, w = self.NATIVE_SIZE, self.NATIVE_SIZE
        cy, cx = h / 2.0, w / 2.0
        yy, xx = np.meshgrid(
            np.arange(h, dtype=np.float32),
            np.arange(w, dtype=np.float32),
            indexing="ij",
        )
        self._dist_from_center = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        self._max_radius = float(np.sqrt(cy**2 + cx**2))

    def set_progress(self, p: float) -> None:
        self._progress = float(np.clip(p, 0.0, 1.0))

    def observation(self, obs: np.ndarray) -> np.ndarray:
        mode = self.schedule.input_mode
        if mode == "identity":
            return obs.astype(np.float32, copy=False)
        if mode == "blur":
            return self._apply_blur_pipeline(obs, self._progress)
        if mode == "dct_bandpass":
            f_hi = self.schedule.get_freq_cutoff(self._progress)
            return dct_bandpass(obs.astype(np.float32, copy=False), 0.0, f_hi)
        raise ValueError(f"Unknown input_mode: {mode}")

    # ------------------------------------------------------------------
    # Legacy exp-2 Mild pipeline (colour → FOV → blur → resolution)
    # ------------------------------------------------------------------
    def _apply_blur_pipeline(self, obs: np.ndarray, p: float) -> np.ndarray:
        fidelity = self.schedule.get_blur_fidelity(p)
        result = obs.astype(np.float32, copy=True)

        # 1. Colour: grayscale ↔ full colour
        color_alpha = fidelity["color_alpha"]
        if color_alpha < 0.999:
            gray = np.mean(result, axis=2, keepdims=True)
            gray = np.broadcast_to(gray, result.shape).copy()
            result = color_alpha * result + (1.0 - color_alpha) * gray

        # 2. FOV: circular mask with 3-px feathering
        fov_pct = fidelity["fov_pct"]
        if fov_pct < 0.999:
            radius = fov_pct * self._max_radius
            feather = 3.0
            mask = np.clip(1.0 - (self._dist_from_center - radius) / feather, 0.0, 1.0)
            result = result * mask[:, :, np.newaxis]

        # 3. Gaussian blur
        blur_sigma = fidelity["blur_sigma"]
        if blur_sigma > 0.5:
            ksize = int(np.ceil(blur_sigma * 3)) * 2 + 1
            ksize = max(3, ksize)
            result = cv2.GaussianBlur(result, (ksize, ksize), sigmaX=blur_sigma, sigmaY=blur_sigma)

        # 4. Resolution: down- then up-sample
        resolution = fidelity["resolution"]
        res = int(np.clip(round(resolution), 8, self.NATIVE_SIZE))
        if res < self.NATIVE_SIZE:
            small = cv2.resize(result, (res, res), interpolation=cv2.INTER_AREA)
            result = cv2.resize(
                small,
                (self.NATIVE_SIZE, self.NATIVE_SIZE),
                interpolation=cv2.INTER_LINEAR,
            )

        return result.astype(np.float32)
