"""MinAtar (binary planes) -> Gymnasium wrapper, mirroring CraftaxWrapper.

Phase 3 cross-substrate retrain target. Reward-weight (Phase 1) chromosomes
retrain on MinAtar/Breakout to test whether the corrected ranking holds on a
substrate with a fundamentally different observation modality (10x10xN binary
planes vs Craftax-family 63x63x3 RGB sprites). Sensory-schedule (Phase 2)
chromosomes are NOT applicable here -- there is no natural-image fidelity
content to degrade -- so this wrapper is reward-weight-only.

Native MinAtar obs is HxWxC bool; Breakout is 10x10x4. This wrapper converts
to float32 in [0, 1] and exposes the gymnasium 5-tuple step contract plus
the info dict that the exp-1 trainer expects (success, is_dead,
episode_achievements, health, achievements). MinAtar's native step API is
(reward, terminated); truncation at `max_episode_steps` is enforced here.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

try:
    import minatar

    MINATAR_AVAILABLE = True
except ImportError:
    MINATAR_AVAILABLE = False


SUPPORTED_GAMES = ("breakout", "asterix", "freeway", "seaquest", "space_invaders")
DEFAULT_GAME = "breakout"


class MinAtarWrapper(gym.Env):
    """MinAtar env reshaped to a gymnasium 5-tuple float32 interface."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        game: str = DEFAULT_GAME,
        max_episode_steps: int = 500,
        sticky_action_prob: float = 0.1,
        difficulty_ramping: bool = True,
        seed: Optional[int] = None,
    ):
        super().__init__()

        if not MINATAR_AVAILABLE:
            raise ImportError(
                "MinAtar is not installed. Install it with: " "uv sync --extra minatar"
            )
        if game not in SUPPORTED_GAMES:
            raise ValueError(f"Unsupported MinAtar game {game!r}; choose one of {SUPPORTED_GAMES}")

        self.game = game
        self.max_episode_steps = max_episode_steps
        self._seed = seed

        self._env = minatar.Environment(
            game,
            sticky_action_prob=sticky_action_prob,
            difficulty_ramping=difficulty_ramping,
        )
        if seed is not None:
            self._env.seed(seed)

        h, w, c = self._env.state_shape()
        self.num_actions = int(self._env.num_actions())
        self.action_space = spaces.Discrete(self.num_actions)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(h, w, c), dtype=np.float32)

        self._step_count = 0
        self._episode_reward = 0.0
        self._episode_achievements_gained = 0

    def _process_observation(self, raw: np.ndarray) -> np.ndarray:
        return np.asarray(raw, dtype=np.float32)

    def _build_info(self, reward: float, terminated: bool) -> Dict[str, Any]:
        new_this_step = int(reward > 0)
        self._episode_achievements_gained += new_this_step
        return {
            "step": self._step_count,
            "inventory": {},
            "is_dead": terminated,
            "success": self._episode_achievements_gained > 0,
            "new_achievement_this_step": new_this_step > 0,
            "episode_achievements": self._episode_achievements_gained,
            "achievements": {self.game: self._episode_achievements_gained},
            "health": 0 if terminated else 1,
        }

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._seed = seed
            self._env.seed(seed)
        self._env.reset()
        self._step_count = 0
        self._episode_reward = 0.0
        self._episode_achievements_gained = 0
        obs = self._process_observation(self._env.state())
        info = self._build_info(reward=0.0, terminated=False)
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        reward, terminated = self._env.act(int(action))
        self._step_count += 1
        self._episode_reward += float(reward)
        obs = self._process_observation(self._env.state())
        truncated = self._step_count >= self.max_episode_steps and not terminated
        info = self._build_info(reward=float(reward), terminated=bool(terminated))
        return obs, float(reward), bool(terminated), truncated, info

    def render(self) -> Optional[np.ndarray]:
        return None

    def close(self) -> None:
        try:
            self._env.close_display()
        except Exception:
            pass

    def get_action_meanings(self) -> List[str]:
        return [f"action_{i}" for i in range(self.num_actions)]


def make_minatar_env(
    game: str = DEFAULT_GAME,
    max_episode_steps: int = 500,
    sticky_action_prob: float = 0.1,
    difficulty_ramping: bool = True,
    seed: Optional[int] = None,
    **kwargs,
) -> gym.Env:
    return MinAtarWrapper(
        game=game,
        max_episode_steps=max_episode_steps,
        sticky_action_prob=sticky_action_prob,
        difficulty_ramping=difficulty_ramping,
        seed=seed,
    )
