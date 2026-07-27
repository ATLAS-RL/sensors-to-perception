"""Procgen (procedural-generation pixel) -> Gymnasium wrapper.

Phase 3 cross-substrate retrain target. Sensory-schedule (Phase 2) chromosomes
retrain on Procgen-Coinrun to test whether the corrected ranking holds under
per-episode procedural generation -- a substrate axis that Crafter, MinAtar,
and ALE-Atari cannot exercise.

Native procgen-gym obs is 64x64x3 uint8; this wrapper resizes to 63x63
float32 in [0, 1] so `DevelopmentalObservationWrapper.NATIVE_SIZE = 63`
applies and the existing CNN encoder kernel/stride config is unchanged.
The procgen-gym wheel ships Linux-only (worker-1 has it; the Mac dispatcher
does not). Importing this module without procgen-gym installed succeeds;
the import error surfaces at `make_procgen_coinrun_env()` time.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces

try:
    import procgen_gym  # noqa: F401  -- registers env ids with gymnasium

    PROCGEN_AVAILABLE = True
except ImportError:
    PROCGEN_AVAILABLE = False


SUPPORTED_GAMES = (
    "coinrun",
    "bigfish",
    "bossfight",
    "caveflyer",
    "chaser",
    "climber",
    "dodgeball",
    "fruitbot",
    "heist",
    "jumper",
    "leaper",
    "maze",
    "miner",
    "ninja",
    "plunder",
    "starpilot",
)
DEFAULT_GAME = "coinrun"
DEFAULT_DISTRIBUTION = "easy"
DEFAULT_NUM_LEVELS = 200


class ProcgenWrapper(gym.Env):
    """Procgen env reshaped to the Craftax 63x63 float32 interface."""

    metadata = {"render_modes": ["rgb_array"]}
    NATIVE_OBS_SIZE = (63, 63)

    def __init__(
        self,
        game: str = DEFAULT_GAME,
        distribution_mode: str = DEFAULT_DISTRIBUTION,
        num_levels: int = DEFAULT_NUM_LEVELS,
        start_level: int = 0,
        max_episode_steps: int = 500,
        seed: Optional[int] = None,
        image_size: Optional[Tuple[int, int]] = None,
    ):
        super().__init__()

        if not PROCGEN_AVAILABLE:
            raise ImportError(
                "procgen-gym is not installed (Linux x86_64 only). "
                "On worker-1: uv sync --extra procgen. "
                "On the Mac dispatcher this wrapper is import-only."
            )
        if game not in SUPPORTED_GAMES:
            raise ValueError(f"Unsupported procgen game {game!r}; choose one of {SUPPORTED_GAMES}")

        self.game = game
        self.distribution_mode = distribution_mode
        self.num_levels = num_levels
        self.start_level = start_level
        self.max_episode_steps = max_episode_steps
        self.image_size = image_size
        self._seed = seed

        env_id = f"procgen_gym/procgen-{game}-v0"
        make_kwargs: Dict[str, Any] = {
            "distribution_mode": distribution_mode,
            "num_levels": num_levels,
            "start_level": start_level,
        }
        if seed is not None:
            make_kwargs["rand_seed"] = seed
        self._env = gym.make(env_id, **make_kwargs)

        self.num_actions = int(self._env.action_space.n)
        self.action_space = spaces.Discrete(self.num_actions)

        obs_hw = image_size if image_size is not None else self.NATIVE_OBS_SIZE
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_hw[0], obs_hw[1], 3), dtype=np.float32
        )

        self._step_count = 0
        self._episode_reward = 0.0
        self._episode_achievements_gained = 0

    def _process_observation(self, obs: np.ndarray) -> np.ndarray:
        target = self.image_size if self.image_size is not None else self.NATIVE_OBS_SIZE
        rgb_u8 = np.asarray(obs, dtype=np.uint8)
        if rgb_u8.shape[:2] != target:
            rgb_u8 = cv2.resize(rgb_u8, (target[1], target[0]), interpolation=cv2.INTER_AREA)
        return rgb_u8.astype(np.float32) / 255.0

    def _build_info(self, reward: float, terminated: bool) -> Dict[str, Any]:
        new_this_step = int(reward > 0)
        self._episode_achievements_gained += new_this_step
        return {
            "step": self._step_count,
            "inventory": {},
            "is_dead": terminated and reward <= 0,
            "success": self._episode_achievements_gained > 0,
            "new_achievement_this_step": new_this_step > 0,
            "episode_achievements": self._episode_achievements_gained,
            "achievements": {self.game: self._episode_achievements_gained},
            "health": 0 if terminated else 1,
        }

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        reset_kwargs: Dict[str, Any] = {}
        if seed is not None:
            reset_kwargs["seed"] = seed
            self._seed = seed
        if options is not None:
            reset_kwargs["options"] = options
        raw_obs, _info = self._env.reset(**reset_kwargs)
        self._step_count = 0
        self._episode_reward = 0.0
        self._episode_achievements_gained = 0
        processed = self._process_observation(raw_obs)
        info = self._build_info(reward=0.0, terminated=False)
        return processed, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        raw_obs, reward, terminated, truncated, _info = self._env.step(int(action))
        self._step_count += 1
        self._episode_reward += float(reward)
        processed = self._process_observation(raw_obs)
        # procgen has no native step-limit; respect upstream truncation but also
        # enforce the campaign-wide max_episode_steps cap.
        if not terminated and self._step_count >= self.max_episode_steps:
            truncated = True
        info = self._build_info(reward=float(reward), terminated=bool(terminated))
        return processed, float(reward), bool(terminated), bool(truncated), info

    def render(self) -> Optional[np.ndarray]:
        return None

    def close(self) -> None:
        try:
            self._env.close()
        except Exception:
            pass

    def get_action_meanings(self) -> List[str]:
        return [f"action_{i}" for i in range(self.num_actions)]


def make_procgen_coinrun_env(
    distribution_mode: str = DEFAULT_DISTRIBUTION,
    num_levels: int = DEFAULT_NUM_LEVELS,
    start_level: int = 0,
    max_episode_steps: int = 500,
    seed: Optional[int] = None,
    image_size: Optional[Tuple[int, int]] = None,
    **kwargs,
) -> gym.Env:
    return ProcgenWrapper(
        game="coinrun",
        distribution_mode=distribution_mode,
        num_levels=num_levels,
        start_level=start_level,
        max_episode_steps=max_episode_steps,
        seed=seed,
        image_size=image_size,
    )


def make_procgen_env(
    game: str = DEFAULT_GAME,
    distribution_mode: str = DEFAULT_DISTRIBUTION,
    num_levels: int = DEFAULT_NUM_LEVELS,
    start_level: int = 0,
    max_episode_steps: int = 500,
    seed: Optional[int] = None,
    image_size: Optional[Tuple[int, int]] = None,
    **kwargs,
) -> gym.Env:
    return ProcgenWrapper(
        game=game,
        distribution_mode=distribution_mode,
        num_levels=num_levels,
        start_level=start_level,
        max_episode_steps=max_episode_steps,
        seed=seed,
        image_size=image_size,
    )
