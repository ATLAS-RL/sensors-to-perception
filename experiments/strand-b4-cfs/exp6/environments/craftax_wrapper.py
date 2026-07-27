"""Gymnasium-style wrapper around Craftax-Classic.

Exposes: observation_space = Box(0, 1, (63, 63, 3), float32), action_space = Discrete(17).

Success proxy: episode's achievement-count delta > 0 at terminal (defined in Craftax).
We record a crude 'success' flag = True if episode return > 0, plus the raw return.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np


@dataclass
class EpisodeStats:
    reward: float
    length: int
    success: bool


class CraftaxWrapper(gym.Env):
    """Thin adapter from jax-native Craftax to Gymnasium API with RGB output."""

    metadata = {"render_modes": []}

    def __init__(self, seed: int = 0, max_episode_steps: int = 500):
        import jax
        import jax.numpy as jnp
        from craftax.craftax_classic.envs.craftax_pixels_env import (
            CraftaxClassicPixelsEnv,
        )
        from craftax.craftax_classic.envs.craftax_pixels_env import EnvParams as ClassicEnvParams

        self._jax = jax
        self._jnp = jnp
        self._env = CraftaxClassicPixelsEnv()
        self._params = ClassicEnvParams()
        self._key = jax.random.PRNGKey(int(seed))
        self.max_episode_steps = max_episode_steps
        self._state = None
        self._steps = 0

        self.observation_space = gym.spaces.Box(0.0, 1.0, (63, 63, 3), np.float32)
        self.action_space = gym.spaces.Discrete(17)
        self._last_stats: Optional[EpisodeStats] = None

    def _to_numpy(self, obs) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32)
        if arr.max() > 1.5:  # some versions return 0..255
            arr = arr / 255.0
        # Craftax returns (H, W, C) already.
        return np.clip(arr, 0.0, 1.0).astype(np.float32)

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._key = self._jax.random.PRNGKey(int(seed))
        self._key, sub = self._jax.random.split(self._key)
        obs, self._state = self._env.reset(sub, self._params)
        self._steps = 0
        self._return = 0.0
        return self._to_numpy(obs), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self._key, sub = self._jax.random.split(self._key)
        obs, self._state, reward, done, info = self._env.step(
            sub, self._state, int(action), self._params
        )
        self._steps += 1
        reward = float(np.asarray(reward))
        done_flag = bool(np.asarray(done))
        truncated = self._steps >= self.max_episode_steps and not done_flag
        self._return += reward

        if done_flag or truncated:
            self._last_stats = EpisodeStats(
                reward=float(self._return),
                length=int(self._steps),
                success=bool(self._return > 0.0),
            )

        return self._to_numpy(obs), reward, done_flag, truncated, dict(info) if info else {}

    @property
    def last_stats(self) -> Optional[EpisodeStats]:
        return self._last_stats
