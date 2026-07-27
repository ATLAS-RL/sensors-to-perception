"""Env-seam adapter: present a foveated Crafter env with exp-3's trainer interface.

The exp-3 trainer (``src/training/trainer.py``) was written against
``CraftaxWrapper`` + ``FoveatedObservationWrapper``: it consumes a gymnasium
2-tuple ``reset() -> (obs, info)`` and 5-tuple
``step() -> (obs, reward, terminated, truncated, info)``, where ``info`` carries
``inventory`` (a ``{achievement: count}`` dict that ``SkillCompletionBonus``
reads), ``success`` (any achievement this episode), ``is_dead``, plus
``episode_achievements`` / ``new_achievement_this_step`` / ``achievements`` /
``step`` / ``health``.

This adapter wraps exp-7's ``FoveatedCrafterEnv`` (legacy-gym 4-tuple, raw
``{name:int}`` cumulative-this-episode achievements) and re-presents it in the
Craftax shape the trainer + reward stack expect. **It owns the foveation** (via
the inner ``FoveatedCrafterEnv``'s ``_FoveationCore``) and exposes
``set_gaze`` / ``get_gaze`` / ``NUM_TILES``, so it is a drop-in duck-typed
stand-in for ``FoveatedObservationWrapper``. The trainer must therefore NOT wrap
it again.

Geometry: Crafter is 64x64x3 with an 8x8 tile grid (64 tiles, centre = tile 32),
17 discrete actions.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from gymnasium import spaces

from exp3.environments.crafter_wrapper import (
    NUM_ACTIONS,
    OBS_C,
    OBS_H,
    OBS_W,
    CrafterEnvConfig,
    FoveatedCrafterEnv,
)
from exp3.sensory.crafter_fovea import FoveaHP

# Crafter's 22 achievement names. Order is not load-bearing (info["inventory"]
# is name-keyed), but kept stable for reproducibility.
CRAFTER_ACHIEVEMENTS = [
    "collect_coal",
    "collect_diamond",
    "collect_drink",
    "collect_iron",
    "collect_sapling",
    "collect_stone",
    "collect_wood",
    "defeat_skeleton",
    "defeat_zombie",
    "eat_cow",
    "eat_plant",
    "make_iron_pickaxe",
    "make_iron_sword",
    "make_stone_pickaxe",
    "make_stone_sword",
    "make_wood_pickaxe",
    "make_wood_sword",
    "place_furnace",
    "place_plant",
    "place_stone",
    "place_table",
    "wake_up",
]

_DEFAULT_HEALTH = 9


class CrafterFoveatedEnv:
    """Craftax-shaped, foveation-owning adapter over ``FoveatedCrafterEnv``.

    Duck-typed stand-in for exp-3's ``FoveatedObservationWrapper``: same
    ``reset`` / ``step`` / ``set_gaze`` / ``get_gaze`` / ``NUM_TILES`` /
    ``observation_space`` / ``action_space`` surface, so the trainer drives it
    without a second wrapping layer.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        gaze_policy: str = "learned",
        fovea_hp: Optional[FoveaHP] = None,
        length: int = 1_000_000,
        max_episode_steps: int = 500,
        seed: Optional[int] = None,
        force_dummy: bool = False,
    ):
        # The trainer's own ``max_steps_per_episode`` loop is the binding cap, so
        # we set the inner Crafter ``length`` large and let the trainer truncate.
        # ``max_episode_steps`` is retained for introspection / parity only.
        self.max_episode_steps = int(max_episode_steps)
        env_cfg = CrafterEnvConfig(size=OBS_W, seed=seed, length=int(length), reward=True)
        self._env = FoveatedCrafterEnv(
            env_cfg=env_cfg,
            gaze_policy=gaze_policy,
            fovea_hp=fovea_hp,
            force_dummy=force_dummy,
        )

        # Observation contract matches exp-3's Craftax wrapper: float32 RGB in
        # [0, 1]. Crafter emits uint8 [0, 255]; foveation runs on the uint8
        # frame inside FoveatedCrafterEnv (dtype-preserving), and we normalize at
        # this adapter's output boundary. This keeps the vendored DQN encoder's
        # input distribution identical to exp-3 (its CNN only auto-divides when
        # the input is uint8; the agent casts to float before the encoder sees
        # it, so we must hand it pre-normalized [0, 1] values here).
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(OBS_H, OBS_W, OBS_C), dtype=np.float32
        )
        self.action_space = spaces.Discrete(NUM_ACTIONS)

        # Episode achievement tracking (delta logic mirrors craftax_wrapper).
        self._step_count = 0
        self._prev_achievements: Dict[str, int] = {}
        self._achievements: Dict[str, int] = {}
        self._episode_achievements_gained = 0

    # -- Gaze passthrough ----------------------------------------------------

    @property
    def NUM_TILES(self) -> int:  # noqa: N802 — matches FoveatedObservationWrapper API
        return int(self._env._core.num_tiles)

    def set_gaze(self, tile_idx: int) -> None:
        """Delegate to the inner env. ``tile_idx == -1`` disables blur."""
        self._env.set_gaze(tile_idx)

    def get_gaze(self) -> int:
        return self._env.get_gaze()

    # -- gymnasium-style API consumed by the exp-3 trainer -------------------

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset and return ``(obs, info)`` (gymnasium 2-tuple).

        The inner ``FoveatedCrafterEnv.reset()`` returns obs only; we build an
        initial all-zero-achievement info.
        """
        obs = self._env.reset()
        self._step_count = 0
        self._prev_achievements = {}
        self._achievements = {}
        self._episode_achievements_gained = 0
        info = self._build_info(info4={}, is_dead=False)
        return self._normalize_obs(obs), info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Step and translate the inner legacy 4-tuple to a gymnasium 5-tuple."""
        self._prev_achievements = dict(self._achievements)
        obs, reward, done, info4 = self._env.step(action)

        self._step_count += 1
        is_dead = bool(done)
        # The trainer's max_steps loop owns truncation, so a Crafter ``done``
        # always means death here.
        terminated = is_dead
        truncated = False

        info = self._build_info(info4=info4 or {}, is_dead=is_dead)
        return self._normalize_obs(obs), float(reward), terminated, truncated, info

    # -- internals -----------------------------------------------------------

    @staticmethod
    def _normalize_obs(obs: np.ndarray) -> np.ndarray:
        """Cast the foveated frame to float32 [0, 1] (exp-3 obs contract)."""
        arr = np.asarray(obs)
        if arr.dtype == np.uint8:
            return arr.astype(np.float32) / 255.0
        arr = arr.astype(np.float32)
        # Already-float frames from a dummy env may be in [0, 1] or [0, 255].
        if arr.size and arr.max() > 1.0:
            arr = arr / 255.0
        return arr

    def _extract_achievements(self, info4: Dict[str, Any]) -> Dict[str, int]:
        """Pull Crafter's cumulative-this-episode ``{name:int}`` achievement dict."""
        raw = info4.get("achievements", {})
        if not isinstance(raw, dict):
            return {}
        return {name: int(raw.get(name, 0)) for name in CRAFTER_ACHIEVEMENTS}

    def _build_info(self, info4: Dict[str, Any], is_dead: bool) -> Dict[str, Any]:
        """Build the Craftax-shaped info dict the trainer + reward stack read."""
        self._achievements = self._extract_achievements(info4)

        new_this_step = 0
        for name, count in self._achievements.items():
            prev = self._prev_achievements.get(name, 0)
            if count > prev:
                new_this_step += count - prev
        self._episode_achievements_gained += new_this_step

        health = _DEFAULT_HEALTH
        if "health" in info4:
            try:
                health = int(info4["health"])
            except (TypeError, ValueError):
                health = _DEFAULT_HEALTH

        return {
            "step": self._step_count,
            # SkillCompletionBonus reads info["inventory"] as a {name:count} dict.
            "inventory": dict(self._achievements),
            "is_dead": is_dead,
            "success": self._episode_achievements_gained > 0,
            "new_achievement_this_step": new_this_step > 0,
            "episode_achievements": self._episode_achievements_gained,
            "achievements": dict(self._achievements),
            "health": health,
        }

    def render(self) -> None:
        return None

    def close(self) -> None:
        self._env.close()


def make_crafter_foveated_env(
    gaze_policy: str = "learned",
    fovea_hp: Optional[FoveaHP] = None,
    length: int = 1_000_000,
    max_episode_steps: int = 500,
    seed: Optional[int] = None,
    force_dummy: bool = False,
) -> CrafterFoveatedEnv:
    """Factory for the Crafter foveation adapter (mirrors ``make_craftax_env``)."""
    return CrafterFoveatedEnv(
        gaze_policy=gaze_policy,
        fovea_hp=fovea_hp,
        length=length,
        max_episode_steps=max_episode_steps,
        seed=seed,
        force_dummy=force_dummy,
    )
