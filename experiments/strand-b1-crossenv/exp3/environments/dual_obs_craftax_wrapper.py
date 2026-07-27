"""
Dual-observation Craftax wrapper.

Returns both pixel and symbolic observations for privileged perception experiments.
"""

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from gymnasium import spaces

from exp3.environments.craftax_wrapper import CRAFTAX_AVAILABLE, CraftaxWrapper

try:
    from craftax.craftax_classic.renderer import render_craftax_symbolic

    SYMBOLIC_AVAILABLE = True
except ImportError:
    SYMBOLIC_AVAILABLE = False

SYMBOLIC_OBS_DIM = 1345


class DualObsCraftaxWrapper(CraftaxWrapper):
    """CraftaxWrapper extended with symbolic observation support."""

    def __init__(self, mode: str = "pixel", **kwargs):
        super().__init__(**kwargs)

        if mode not in ("pixel", "symbolic", "dual"):
            raise ValueError(f"Unknown mode: {mode}. Must be 'pixel', 'symbolic', or 'dual'.")

        self.mode = mode

        if mode == "symbolic":
            self.observation_space = spaces.Box(
                low=0.0, high=np.inf, shape=(SYMBOLIC_OBS_DIM,), dtype=np.float32
            )

    def _get_symbolic_obs(self) -> np.ndarray:
        """Extract symbolic observation from current state."""
        if not SYMBOLIC_AVAILABLE:
            raise ImportError("Craftax symbolic renderer not available")
        symbolic = np.asarray(render_craftax_symbolic(self._state), dtype=np.float32)
        if symbolic.ndim > 1:
            symbolic = symbolic.squeeze(0)
        return symbolic

    def reset(self, seed=None, options=None):
        if self.mode == "symbolic":
            # Skip pixel rendering entirely — only get symbolic obs
            if seed is not None:
                self._rng_key = jax.random.PRNGKey(seed)
            self._rng_key, reset_key = jax.random.split(self._rng_key)
            _obs, self._state = self._env.reset(reset_key)
            self._step_count = 0
            self._prev_achievements = {}
            self._achievements = {}
            self._episode_achievements_gained = 0
            info = self._build_info(self._state, terminated=False)
            return self._get_symbolic_obs(), info
        elif self.mode == "dual":
            pixel_obs, info = super().reset(seed=seed, options=options)
            info["symbolic_obs"] = self._get_symbolic_obs()
            return pixel_obs, info
        else:
            return super().reset(seed=seed, options=options)

    def step(self, action):
        if self.mode == "symbolic":
            # Skip pixel rendering entirely — only compute symbolic obs
            self._rng_key, step_key = jax.random.split(self._rng_key)
            self._prev_achievements = dict(self._achievements)
            _obs, self._state, reward, terminated, _info_raw = self._env.step(
                step_key, self._state, jnp.array(action)
            )
            self._step_count += 1
            reward = float(np.asarray(reward))
            terminated = bool(np.asarray(terminated))
            info = self._build_info(self._state, terminated)
            truncated = self._step_count >= self.max_episode_steps and not terminated
            return self._get_symbolic_obs(), reward, terminated, truncated, info
        elif self.mode == "dual":
            pixel_obs, reward, terminated, truncated, info = super().step(action)
            info["symbolic_obs"] = self._get_symbolic_obs()
            return pixel_obs, reward, terminated, truncated, info
        else:
            return super().step(action)


def make_dual_craftax_env(mode: str = "pixel", **kwargs) -> gym.Env:
    """Factory function to create dual-observation Craftax environment."""
    if not CRAFTAX_AVAILABLE:
        raise ImportError("Craftax is not installed.")
    return DualObsCraftaxWrapper(mode=mode, **kwargs)
