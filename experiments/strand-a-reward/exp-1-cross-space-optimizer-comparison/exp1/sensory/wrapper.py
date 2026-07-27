"""Developmental observation wrapper.

Vendored from exp-2-progressive-sensory-development/src/sensory/wrapper.py
at commit 68c8edc09543f01c3c939d83845fea06887fa286 ("integrate ray"). Keep
byte-compatible with the source; re-vendor rather than diverge so Phase 2
results remain comparable to exp-2's curriculum runs.

Also exposes `StepCountingDevelopmentalWrapper` — an exp-1 addition that
drives `set_progress` internally from the wrapper's own observation count,
so the Phase 1 trainer (which has no progress hook) can apply a schedule
without further modification.
"""

import cv2
import gymnasium as gym
import numpy as np

from .schedule import SensorySchedule


class DevelopmentalObservationWrapper(gym.ObservationWrapper):
    """
    Gymnasium ObservationWrapper that applies progressive sensory degradation.

    Wraps any env with 63x63 RGB float32 observations (like CraftaxWrapper).
    The wrapper's set_progress(p) method controls how degraded the observations
    are: p=0 applies full degradation, p=1 passes observations through unchanged.

    The observation_space remains unchanged (63x63x3 float32).
    """

    # Native Craftax observation size
    NATIVE_SIZE = 63

    def __init__(self, env: gym.Env, schedule: SensorySchedule):
        """
        Initialize the developmental observation wrapper.

        Args:
            env: Base environment (must produce 63x63 RGB float32 observations).
            schedule: SensorySchedule defining how fidelity evolves with progress.
        """
        super().__init__(env)
        self.schedule = schedule
        self._progress = 0.0

        # Pre-compute distance-from-center matrix for FOV masking
        h, w = self.NATIVE_SIZE, self.NATIVE_SIZE
        cy, cx = h / 2.0, w / 2.0
        y_coords = np.arange(h, dtype=np.float32)
        x_coords = np.arange(w, dtype=np.float32)
        yy, xx = np.meshgrid(y_coords, x_coords, indexing="ij")
        self._dist_from_center = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        self._max_radius = np.sqrt(cy**2 + cx**2)

    def set_progress(self, p: float) -> None:
        """
        Set the current training progress.

        Args:
            p: Progress in [0, 1]. 0 = beginning (most degraded),
               1 = end (full fidelity).
        """
        self._progress = float(np.clip(p, 0.0, 1.0))

    def observation(self, obs: np.ndarray) -> np.ndarray:
        """
        Apply sensory degradation to an observation.

        Args:
            obs: Raw observation from the base environment (63x63x3 float32).

        Returns:
            Degraded observation (same shape and dtype).
        """
        fidelity = self.schedule.get_fidelity(self._progress)
        result = obs.copy()

        # 1. Color: blend between grayscale and full color
        color_alpha = fidelity["color_alpha"]
        if color_alpha < 0.999:
            gray = np.mean(result, axis=2, keepdims=True)
            gray = np.broadcast_to(gray, result.shape).copy()
            result = color_alpha * result + (1.0 - color_alpha) * gray

        # 2. FOV: circular mask with soft edges (3px feathering)
        fov_pct = fidelity["fov_pct"]
        if fov_pct < 0.999:
            radius = fov_pct * self._max_radius
            feather = 3.0
            # Smooth falloff: 1 inside, 0 outside, smooth transition in feather zone
            mask = np.clip(1.0 - (self._dist_from_center - radius) / feather, 0.0, 1.0)
            result = result * mask[:, :, np.newaxis]

        # 3. Blur: Gaussian blur when sigma > 0.5
        blur_sigma = fidelity["blur_sigma"]
        if blur_sigma > 0.5:
            # Kernel size must be odd and large enough for the sigma
            ksize = int(np.ceil(blur_sigma * 3)) * 2 + 1
            ksize = max(3, ksize)
            result = cv2.GaussianBlur(result, (ksize, ksize), sigmaX=blur_sigma, sigmaY=blur_sigma)

        # 4. Resolution: downsample then upsample back to native size
        resolution = fidelity["resolution"]
        res = int(np.clip(round(resolution), 8, self.NATIVE_SIZE))
        if res < self.NATIVE_SIZE:
            # Downsample
            small = cv2.resize(result, (res, res), interpolation=cv2.INTER_AREA)
            # Upsample back to native
            result = cv2.resize(
                small, (self.NATIVE_SIZE, self.NATIVE_SIZE), interpolation=cv2.INTER_LINEAR
            )

        return result.astype(np.float32)


class StepCountingDevelopmentalWrapper(DevelopmentalObservationWrapper):
    """Drives schedule progress from the wrapper's own observation count.

    Phase 1's trainer (vendored from exp-0) does not expose a per-step progress
    hook. This subclass advances `set_progress(step / max(1, total_steps - 1))`
    on every `observation()` call so any env running inside the standard
    `Trainer.train()` loop picks up curriculum changes without trainer edits.

    Matches exp-2's `progress_mode="linear"` semantics (see
    exp-2/src/training/trainer.py:175-182 at commit 68c8edc0).
    """

    def __init__(
        self,
        env: gym.Env,
        schedule: SensorySchedule,
        total_steps: int,
    ):
        super().__init__(env, schedule)
        self._total_steps = max(1, int(total_steps))
        self._step_count = 0

    def reset_progress(self) -> None:
        self._step_count = 0
        self.set_progress(0.0)

    def observation(self, obs: np.ndarray) -> np.ndarray:
        denom = max(1, self._total_steps - 1)
        self.set_progress(self._step_count / denom)
        self._step_count += 1
        return super().observation(obs)
