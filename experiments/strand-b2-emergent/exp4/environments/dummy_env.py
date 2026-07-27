"""
Lightweight dummy environment for testing without JAX/Craftax dependency.

Provides the same interface as CraftaxWrapper (63x63 RGB, 17 discrete actions)
with deterministic behavior for unit tests and smoke tests.
"""

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class DummyEnv(gym.Env):
    """
    Minimal environment matching Craftax observation/action spaces.

    Observations: 63x63x3 float32 RGB images (random patterns).
    Actions: 17 discrete actions.
    Episodes: Fixed length (max_steps), with random success.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        max_steps: int = 500,
        success_probability: float = 0.1,
        seed: Optional[int] = None,
    ):
        super().__init__()

        self.max_steps = max_steps
        self.success_probability = success_probability

        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(63, 63, 3), dtype=np.float32)
        self.action_space = spaces.Discrete(17)

        self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._achievements = {}

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._step_count = 0
        self._achievements = {}

        obs = self._generate_obs()
        info = self._build_info(terminated=False)
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self._step_count += 1

        # Small chance of gaining an achievement
        if self._rng.random() < 0.02:
            items = ["collect_wood", "collect_stone", "collect_iron"]
            item = items[self._rng.integers(0, len(items))]
            self._achievements[item] = self._achievements.get(item, 0) + 1

        # Random reward
        reward = float(self._rng.normal(0.0, 0.1))

        # Terminate with small probability or at max steps
        terminated = self._rng.random() < 0.005
        truncated = self._step_count >= self.max_steps and not terminated

        obs = self._generate_obs()
        info = self._build_info(terminated=terminated)

        return obs, reward, terminated, truncated, info

    def _generate_obs(self) -> np.ndarray:
        """Generate a deterministic-ish observation based on step count."""
        obs = self._rng.random((63, 63, 3), dtype=np.float32)
        return obs

    def _build_info(self, terminated: bool) -> Dict[str, Any]:
        success = len(self._achievements) > 0
        return {
            "step": self._step_count,
            "inventory": dict(self._achievements),
            "is_dead": terminated,
            "success": success,
            "new_achievement_this_step": False,
            "episode_achievements": len(self._achievements),
            "achievements": dict(self._achievements),
            "health": 9,
        }

    def render(self):
        return None

    def close(self):
        pass


def make_dummy_env(
    max_steps: int = 500,
    success_probability: float = 0.1,
    seed: Optional[int] = None,
    **kwargs,
) -> gym.Env:
    """Factory function to create dummy environment."""
    return DummyEnv(
        max_steps=max_steps,
        success_probability=success_probability,
        seed=seed,
    )


SYMBOLIC_OBS_DIM = 1345


class DualObsDummyEnv(DummyEnv):
    """DummyEnv extended with symbolic observation support for testing."""

    def __init__(self, mode: str = "pixel", **kwargs):
        super().__init__(**kwargs)

        if mode not in ("pixel", "symbolic", "dual"):
            raise ValueError(f"Unknown mode: {mode}")

        self.mode = mode

        if mode == "symbolic":
            self.observation_space = spaces.Box(
                low=0.0, high=np.inf, shape=(SYMBOLIC_OBS_DIM,), dtype=np.float32
            )

    def _get_symbolic_obs(self) -> np.ndarray:
        return self._rng.random(SYMBOLIC_OBS_DIM).astype(np.float32)

    def reset(self, seed=None, options=None):
        pixel_obs, info = super().reset(seed=seed, options=options)
        if self.mode == "symbolic":
            return self._get_symbolic_obs(), info
        elif self.mode == "dual":
            info["symbolic_obs"] = self._get_symbolic_obs()
            return pixel_obs, info
        return pixel_obs, info

    def step(self, action):
        pixel_obs, reward, terminated, truncated, info = super().step(action)
        if self.mode == "symbolic":
            return self._get_symbolic_obs(), reward, terminated, truncated, info
        elif self.mode == "dual":
            info["symbolic_obs"] = self._get_symbolic_obs()
            return pixel_obs, reward, terminated, truncated, info
        return pixel_obs, reward, terminated, truncated, info


def make_dual_dummy_env(mode: str = "pixel", **kwargs) -> gym.Env:
    """Factory function to create dual-observation dummy environment."""
    return DualObsDummyEnv(mode=mode, **kwargs)
