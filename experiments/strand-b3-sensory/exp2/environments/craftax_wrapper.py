"""
Craftax Environment Wrapper.

Wraps Craftax-Classic (or full) environments for Gymnasium compatibility with:
- Observation preprocessing (optional resize, normalize RGB)
- Discrete action space (17 actions)
- Achievement-based inventory tracking
- Episode termination on death
"""

from typing import Any, Dict, List, Optional, Tuple

import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces

try:
    import jax
    import jax.numpy as jnp
    from craftax.craftax_classic.envs.craftax_pixels_env import CraftaxClassicPixelsEnv
    from craftax.craftax_classic.envs.craftax_symbolic_env import (  # noqa: F401 (probe)
        CraftaxClassicSymbolicEnv,
    )

    CRAFTAX_AVAILABLE = True
except ImportError:
    CRAFTAX_AVAILABLE = False


# Craftax-Classic has 17 discrete actions
NUM_CRAFTAX_ACTIONS = 17

# Default tracked achievements
DEFAULT_TRACKED_ACHIEVEMENTS = [
    "collect_wood",
    "collect_stone",
    "collect_iron",
    "collect_diamond",
    "collect_sapling",
]


class CraftaxWrapper(gym.Env):
    """
    Gymnasium wrapper for Craftax-Classic pixel environments.

    Provides:
    - RGB observation preprocessing (resize + normalize)
    - Discrete action space (17 actions)
    - Achievement tracking as inventory
    - Episode termination on death
    """

    metadata = {"render_modes": ["rgb_array"]}

    # Native Craftax-Classic observation size
    NATIVE_OBS_SIZE = (63, 63)

    def __init__(
        self,
        variant: str = "classic",
        image_size: Optional[Tuple[int, int]] = None,
        normalize_obs: bool = True,
        max_episode_steps: int = 500,
        seed: Optional[int] = None,
        tracked_achievements: Optional[List[str]] = None,
    ):
        """
        Initialize the Craftax wrapper.

        Args:
            variant: Craftax variant ("classic" or "full")
            image_size: Target (height, width) for observation, or None for native resolution
            normalize_obs: Whether to normalize RGB to [0, 1]
            max_episode_steps: Maximum steps before truncation
            seed: Random seed
            tracked_achievements: Achievement names to track as inventory
        """
        super().__init__()

        if not CRAFTAX_AVAILABLE:
            raise ImportError(
                "Craftax is not installed. Install it with: pip install craftax jax jaxlib"
            )

        self.variant = variant
        self.image_size = image_size
        self.normalize_obs = normalize_obs
        self.max_episode_steps = max_episode_steps
        self.tracked_achievements = tracked_achievements or DEFAULT_TRACKED_ACHIEVEMENTS

        # Create Craftax environment
        self._env = CraftaxClassicPixelsEnv()

        # Define action space (17 discrete actions)
        self.num_actions = NUM_CRAFTAX_ACTIONS
        self.action_space = spaces.Discrete(self.num_actions)

        # Determine observation shape
        obs_hw = image_size if image_size is not None else self.NATIVE_OBS_SIZE

        # Define observation space (RGB image)
        if normalize_obs:
            self.observation_space = spaces.Box(
                low=0.0,
                high=1.0,
                shape=(obs_hw[0], obs_hw[1], 3),
                dtype=np.float32,
            )
        else:
            self.observation_space = spaces.Box(
                low=0,
                high=255,
                shape=(obs_hw[0], obs_hw[1], 3),
                dtype=np.uint8,
            )

        # JAX state management
        self._state = None
        self._rng_key = jax.random.PRNGKey(seed if seed is not None else 0)

        # Episode tracking
        self._step_count = 0
        self._prev_achievements = {}
        self._achievements = {}
        self._episode_achievements_gained = 0  # cumulative new achievements this episode

    def _process_observation(self, obs) -> np.ndarray:
        """Process Craftax observation to RGB array."""
        # Convert JAX array to numpy float32
        rgb = np.asarray(obs, dtype=np.float32)

        # Ensure HWC format
        if rgb.ndim == 4:
            rgb = rgb[0]
        if rgb.ndim == 3 and rgb.shape[0] == 3:
            rgb = np.transpose(rgb, (1, 2, 0))

        # Only resize if a target size is specified and differs from current
        if self.image_size is not None and rgb.shape[:2] != self.image_size:
            rgb_uint8 = (rgb * 255).astype(np.uint8) if rgb.max() <= 1.0 else rgb.astype(np.uint8)
            rgb = (
                cv2.resize(
                    rgb_uint8,
                    (self.image_size[1], self.image_size[0]),
                    interpolation=cv2.INTER_AREA,
                ).astype(np.float32)
                / 255.0
            )
        elif not self.normalize_obs:
            if rgb.max() <= 1.0:
                rgb = (rgb * 255).astype(np.uint8)
            else:
                rgb = rgb.astype(np.uint8)

        return rgb

    def _extract_achievements(self, state) -> Dict[str, int]:
        """Extract achievement information from Craftax state."""
        achievements = {}
        if hasattr(state, "achievements"):
            ach_array = np.asarray(state.achievements)
            # Map achievement indices to names based on tracked list
            for i, name in enumerate(self.tracked_achievements):
                if i < len(ach_array):
                    achievements[name] = int(ach_array[i])
                else:
                    achievements[name] = 0
        return achievements

    def _build_info(self, state, terminated: bool) -> Dict[str, Any]:
        """Build info dictionary from state."""
        self._achievements = self._extract_achievements(state)

        # Detect new achievements this step
        new_achievements_this_step = 0
        for name, count in self._achievements.items():
            if count > self._prev_achievements.get(name, 0):
                new_achievements_this_step += count - self._prev_achievements.get(name, 0)

        self._episode_achievements_gained += new_achievements_this_step

        # Build inventory dict (achievements as binary inventory)
        inventory = {name: count for name, count in self._achievements.items()}

        # Extract health if available
        health = 9  # Default max health
        if hasattr(state, "player_health"):
            health = int(np.asarray(state.player_health))

        info = {
            "step": self._step_count,
            "inventory": inventory,
            "is_dead": terminated,
            "success": self._episode_achievements_gained
            > 0,  # True if any achievement this episode
            "new_achievement_this_step": new_achievements_this_step > 0,
            "episode_achievements": self._episode_achievements_gained,
            "achievements": dict(self._achievements),
            "health": health,
        }

        return info

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment."""
        if seed is not None:
            self._rng_key = jax.random.PRNGKey(seed)

        # Split key for reset
        self._rng_key, reset_key = jax.random.split(self._rng_key)

        # Reset Craftax env
        obs, self._state = self._env.reset(reset_key)

        # Reset tracking
        self._step_count = 0
        self._prev_achievements = {}
        self._achievements = {}
        self._episode_achievements_gained = 0

        processed_obs = self._process_observation(obs)
        info = self._build_info(self._state, terminated=False)

        return processed_obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute action and return (obs, reward, terminated, truncated, info)."""
        # Split key for step
        self._rng_key, step_key = jax.random.split(self._rng_key)

        # Store previous achievements
        self._prev_achievements = dict(self._achievements)

        # Execute action
        obs, self._state, reward, terminated, info_raw = self._env.step(
            step_key, self._state, jnp.array(action)
        )

        # Update tracking
        self._step_count += 1

        # Process observation
        processed_obs = self._process_observation(obs)

        # Convert JAX types to Python types
        reward = float(np.asarray(reward))
        terminated = bool(np.asarray(terminated))

        # Build info
        info = self._build_info(self._state, terminated)

        # Determine truncation
        truncated = self._step_count >= self.max_episode_steps and not terminated

        return processed_obs, reward, terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        """Render the environment."""
        return None

    def close(self) -> None:
        """Close the environment."""
        pass

    def get_action_meanings(self) -> List[str]:
        """Return human-readable action names."""
        return [f"action_{i}" for i in range(self.num_actions)]


def make_craftax_env(
    variant: str = "classic",
    image_size: Optional[Tuple[int, int]] = None,
    normalize_obs: bool = True,
    max_episode_steps: int = 500,
    seed: Optional[int] = None,
    tracked_achievements: Optional[List[str]] = None,
    **kwargs,
) -> gym.Env:
    """
    Factory function to create Craftax environment.

    Args:
        variant: Craftax variant ("classic" or "full")
        image_size: Target observation size, or None for native resolution
        normalize_obs: Whether to normalize observations
        max_episode_steps: Maximum episode length
        seed: Random seed
        tracked_achievements: Achievement names to track
        **kwargs: Additional arguments

    Returns:
        Gymnasium-compatible environment
    """
    if not CRAFTAX_AVAILABLE:
        raise ImportError(
            "Craftax is not installed. Install it with: pip install craftax jax jaxlib"
        )

    return CraftaxWrapper(
        variant=variant,
        image_size=image_size,
        normalize_obs=normalize_obs,
        max_episode_steps=max_episode_steps,
        seed=seed,
        tracked_achievements=tracked_achievements,
    )
