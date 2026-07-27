"""Crafter (pixel) → Gymnasium wrapper, matching the CraftaxWrapper interface.

Used by Stage 2's cross-env smoke to verify that Phase 2's winner's-curse
ranking generalizes off Craftax-Classic. Crafter and Craftax share the same
17-action MDP and the same achievement set by design (Craftax is a JAX
reimplementation of Crafter); the pixel rendering is visually distinct
(64x64 sprite-based vs. Craftax's 63x63 tile-based) so this is a legitimate
cross-environment generalization check, not a re-run.

Native Crafter obs is 64x64x3 uint8; this wrapper resizes to 63x63 float32
in [0, 1] so `DevelopmentalObservationWrapper.NATIVE_SIZE = 63` applies.
Crafter's step signature (obs, reward, done, info) is promoted to
gymnasium 5-tuple (obs, reward, terminated, truncated, info).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces

try:
    import crafter

    CRAFTER_AVAILABLE = True
except ImportError:
    CRAFTER_AVAILABLE = False


NUM_ACTIONS = 17

# Matches exp-0 CraftaxWrapper DEFAULT_TRACKED_ACHIEVEMENTS for cross-env parity.
DEFAULT_TRACKED_ACHIEVEMENTS = [
    "collect_wood",
    "collect_stone",
    "collect_iron",
    "collect_diamond",
    "collect_sapling",
]


class CrafterWrapper(gym.Env):
    """Pixel Crafter env reshaped to the Craftax 63x63 float32 interface."""

    metadata = {"render_modes": ["rgb_array"]}
    NATIVE_OBS_SIZE = (63, 63)

    def __init__(
        self,
        image_size: Optional[Tuple[int, int]] = None,
        normalize_obs: bool = True,
        max_episode_steps: int = 500,
        seed: Optional[int] = None,
        tracked_achievements: Optional[List[str]] = None,
    ):
        super().__init__()

        if not CRAFTER_AVAILABLE:
            raise ImportError("Crafter is not installed. Install it with: pip install crafter")

        self.image_size = image_size
        self.normalize_obs = normalize_obs
        self.max_episode_steps = max_episode_steps
        self.tracked_achievements = tracked_achievements or DEFAULT_TRACKED_ACHIEVEMENTS
        self._seed = seed

        self._env = crafter.Env()

        self.num_actions = NUM_ACTIONS
        self.action_space = spaces.Discrete(NUM_ACTIONS)

        obs_hw = image_size if image_size is not None else self.NATIVE_OBS_SIZE
        dtype = np.float32 if normalize_obs else np.uint8
        low = 0.0 if normalize_obs else 0
        high = 1.0 if normalize_obs else 255
        self.observation_space = spaces.Box(
            low=low, high=high, shape=(obs_hw[0], obs_hw[1], 3), dtype=dtype
        )

        self._step_count = 0
        self._prev_achievements: Dict[str, int] = {}
        self._achievements: Dict[str, int] = {}
        self._episode_achievements_gained = 0

    def _process_observation(self, obs: np.ndarray) -> np.ndarray:
        # Crafter returns 64x64x3 uint8. Resize to 63x63, normalize to [0, 1].
        target = self.image_size if self.image_size is not None else self.NATIVE_OBS_SIZE
        rgb_u8 = np.asarray(obs, dtype=np.uint8)
        if rgb_u8.shape[:2] != target:
            rgb_u8 = cv2.resize(rgb_u8, (target[1], target[0]), interpolation=cv2.INTER_AREA)
        if self.normalize_obs:
            return rgb_u8.astype(np.float32) / 255.0
        return rgb_u8

    def _extract_tracked(self, crafter_ach: Dict[str, int]) -> Dict[str, int]:
        return {name: int(crafter_ach.get(name, 0)) for name in self.tracked_achievements}

    def _build_info(self, crafter_info: Dict[str, Any], terminated: bool) -> Dict[str, Any]:
        full_ach = crafter_info.get("achievements", {}) or {}
        self._achievements = self._extract_tracked(full_ach)

        new_this_step = 0
        for name, count in self._achievements.items():
            prev = self._prev_achievements.get(name, 0)
            if count > prev:
                new_this_step += count - prev
        self._episode_achievements_gained += new_this_step

        inventory = dict(crafter_info.get("inventory", {}) or {})
        health = int(inventory.get("health", 9))

        return {
            "step": self._step_count,
            "inventory": inventory,
            "is_dead": terminated,
            "success": self._episode_achievements_gained > 0,
            "new_achievement_this_step": new_this_step > 0,
            "episode_achievements": self._episode_achievements_gained,
            "achievements": dict(self._achievements),
            "health": health,
        }

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._seed = seed
            # crafter.Env doesn't expose a public seed API; recreate to reseed.
            self._env = crafter.Env(seed=seed)
        obs = self._env.reset()
        raw = obs[0] if isinstance(obs, tuple) else obs
        self._step_count = 0
        self._prev_achievements = {}
        self._achievements = {}
        self._episode_achievements_gained = 0
        processed = self._process_observation(raw)
        # Crafter's reset doesn't yield info; emit a zero-filled one.
        info = self._build_info({"achievements": {}, "inventory": {}}, terminated=False)
        return processed, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self._prev_achievements = dict(self._achievements)
        raw_obs, reward, done, crafter_info = self._env.step(int(action))
        self._step_count += 1
        processed = self._process_observation(raw_obs)
        terminated = bool(done)
        truncated = self._step_count >= self.max_episode_steps and not terminated
        info = self._build_info(crafter_info, terminated)
        return processed, float(reward), terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        return None

    def close(self) -> None:
        pass

    def get_action_meanings(self) -> List[str]:
        return [f"action_{i}" for i in range(self.num_actions)]


def make_crafter_env(
    image_size: Optional[Tuple[int, int]] = None,
    normalize_obs: bool = True,
    max_episode_steps: int = 500,
    seed: Optional[int] = None,
    tracked_achievements: Optional[List[str]] = None,
    **kwargs,
) -> gym.Env:
    return CrafterWrapper(
        image_size=image_size,
        normalize_obs=normalize_obs,
        max_episode_steps=max_episode_steps,
        seed=seed,
        tracked_achievements=tracked_achievements,
    )
