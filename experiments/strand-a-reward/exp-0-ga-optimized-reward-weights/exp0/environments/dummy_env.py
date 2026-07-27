"""Lightweight Gymnasium environment for unit tests (no JAX/Craftax dependency)."""

import gymnasium
import numpy as np
from gymnasium import spaces


class DummyEnv(gymnasium.Env):
    """Fake Craftax-like environment that returns random observations and rewards.

    Observation space matches Craftax-Classic (63x63 RGB). Action space has 17 discrete
    actions. Episodes last a random 50-200 steps, with a 5% chance of success on termination.
    """

    metadata = {"render_modes": []}

    def __init__(self, max_episode_steps: int = 500, seed: int | None = None):
        super().__init__()
        self.observation_space = spaces.Box(0, 255, shape=(63, 63, 3), dtype=np.uint8)
        self.action_space = spaces.Discrete(17)
        self.max_episode_steps = max_episode_steps
        self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._episode_length = 0

    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._episode_length = int(self._rng.integers(50, 201))
        obs = self._random_obs()
        info = {"success": False}
        return obs, info

    def step(self, action: int):
        assert self.action_space.contains(action), f"Invalid action: {action}"
        self._step_count += 1

        obs = self._random_obs()
        reward = float(self._rng.uniform(-1.0, 1.0))

        terminated = self._step_count >= self._episode_length
        truncated = self._step_count >= self.max_episode_steps

        success = False
        if terminated or truncated:
            success = bool(self._rng.random() < 0.05)

        info = {"success": success}
        return obs, reward, terminated, truncated, info

    def close(self):
        pass

    def _random_obs(self) -> np.ndarray:
        return self._rng.integers(0, 256, size=(63, 63, 3), dtype=np.uint8)


def make_dummy_env(max_episode_steps: int = 500, seed: int | None = None) -> DummyEnv:
    """Factory function to create a DummyEnv instance."""
    return DummyEnv(max_episode_steps=max_episode_steps, seed=seed)
