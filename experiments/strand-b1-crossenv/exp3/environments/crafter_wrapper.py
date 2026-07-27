"""Foveated Crafter env wrapper.

Δ-IRIS (``vmicheli/delta-iris``) uses the legacy ``gym`` API (0.21.x) and
consumes a 4-tuple ``(obs, reward, done, info)`` from ``env.step()``. We provide
a thin wrapper around ``crafter.Env`` that:

1. Resizes / passes through the 64x64x3 uint8 RGB observation that Crafter
   already emits.
2. Applies the exp-7 foveation via ``_FoveationCore`` (pure numpy+cv2, no
   torch/jax dependency).
3. Supports three gaze policies:

   - ``identity``      — no blur; used by the ``baseline`` condition.
   - ``fixed_center``  — blur active, gaze fixed to the center tile; used by
     ``prescribed_fovea``.
   - ``learned``       — blur active, gaze provided per-step by a setter
     (``set_gaze(tile)``) that the Δ-IRIS actor-critic drives via
     ``exp7.agents.delta_iris.gaze_bridge``.

The wrapper is deliberately agnostic to how a learned gaze is computed — it
exposes ``set_gaze(tile)`` and the gaze-bridge does the rest.

Falls back to ``DummyCrafterEnv`` when ``crafter`` isn't installed (Mac dev
smokes), so the rest of exp-7 remains importable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

try:
    import gym  # legacy gym 0.21 (Δ-IRIS dep) — not gymnasium
except ImportError:  # pragma: no cover
    try:
        import gymnasium as gym  # type: ignore[no-redef]
    except ImportError:
        gym = None  # type: ignore[assignment]

from exp3.sensory.crafter_fovea import FoveaHP, _FoveationCore, crafter_fovea_hp

OBS_H = OBS_W = 64
OBS_C = 3
NUM_ACTIONS = 17  # Crafter discrete action space


@dataclass
class CrafterEnvConfig:
    size: int = 64
    seed: Optional[int] = None
    length: int = 10_000  # max steps per episode; Crafter default
    reward: bool = True  # forwarded to crafter.Env; Δ-IRIS default


class DummyCrafterEnv:
    """Import-stable stand-in for Mac dev smokes (no crafter install needed)."""

    metadata = {"render_modes": []}

    def __init__(self, cfg: Optional[CrafterEnvConfig] = None):
        self.cfg = cfg or CrafterEnvConfig()
        self._rng = np.random.default_rng(0)
        self._step = 0
        if gym is not None:
            self.observation_space = gym.spaces.Box(0, 255, (OBS_H, OBS_W, OBS_C), dtype=np.uint8)
            self.action_space = gym.spaces.Discrete(NUM_ACTIONS)

    def reset(self):
        self._rng = np.random.default_rng(self.cfg.seed or 0)
        self._step = 0
        return self._rng.integers(0, 256, (OBS_H, OBS_W, OBS_C), dtype=np.uint8)

    def step(self, action):
        self._step += 1
        obs = self._rng.integers(0, 256, (OBS_H, OBS_W, OBS_C), dtype=np.uint8)
        reward = float(self._rng.random()) * 0.1
        done = self._step >= self.cfg.length
        info: dict[str, Any] = {"achievements": {}}
        return obs, reward, done, info

    def close(self):  # pragma: no cover
        pass


def _make_base_crafter(cfg: CrafterEnvConfig, force_dummy: bool = False, **passthrough):
    """Instantiate the real Crafter env, or DummyCrafterEnv if unavailable.

    ``crafter.Env(size=(H,W), area=(H,W), view=(V,V), reward=True, length=N,
    seed=...)``. We forward exactly what comes in via ``passthrough`` (Δ-IRIS
    only passes ``reward=True`` from its Hydra config), and fill the rest from
    ``cfg`` defaults.

    ``force_dummy=True`` returns ``DummyCrafterEnv`` even when real crafter is
    importable — used by the Mac smoke + unit tests so they stay deterministic
    and fast regardless of the local environment.

    The patch layer (``exp7.agents.delta_iris.patch``) replaces ``crafter.Env``
    with our foveated factory on the worker; we call ``_orig_Env`` if present
    so this constructor reaches the real Crafter class and not the patched one
    (would recurse otherwise).
    """
    if force_dummy:
        return DummyCrafterEnv(cfg)
    try:
        import crafter  # type: ignore
    except ImportError:
        return DummyCrafterEnv(cfg)
    real = getattr(crafter, "_orig_Env", crafter.Env)
    kwargs = {
        "size": (cfg.size, cfg.size),
        "reward": cfg.reward,
        "length": cfg.length,
    }
    if cfg.seed is not None:
        kwargs["seed"] = cfg.seed
    kwargs.update(passthrough)  # caller overrides win
    return real(**kwargs)


_GYM_BASE = gym.Env if gym is not None else object


class FoveatedCrafterEnv(_GYM_BASE):  # type: ignore[misc, valid-type]
    """Crafter env with an at-sensor foveation stage applied to every observation.

    Subclasses legacy ``gym.Env`` (v0.21) so ``gym.wrappers.TimeLimit`` — which
    Δ-IRIS wraps us in via Hydra — can access the ``spec`` / ``metadata`` /
    ``unwrapped`` attributes it expects. Emits the legacy ``(obs, reward, done,
    info)`` 4-tuple from ``step()`` (Δ-IRIS predates the 5-tuple migration).
    """

    metadata = {"render_modes": []}
    spec = None
    reward_range = (-float("inf"), float("inf"))

    def __init__(
        self,
        env_cfg: Optional[CrafterEnvConfig] = None,
        gaze_policy: str = "identity",
        fovea_hp: Optional[FoveaHP] = None,
        force_dummy: bool = False,
        **crafter_kwargs,
    ):
        if gym is not None:
            super().__init__()
        self.cfg = env_cfg or CrafterEnvConfig()
        self._env = _make_base_crafter(self.cfg, force_dummy=force_dummy, **crafter_kwargs)
        self._core = _FoveationCore(fovea_hp or crafter_fovea_hp())
        self._policy = gaze_policy
        self._active_tile = self._core.center_tile
        if gym is not None:
            self.observation_space = gym.spaces.Box(0, 255, (OBS_H, OBS_W, OBS_C), dtype=np.uint8)
            self.action_space = gym.spaces.Discrete(NUM_ACTIONS)

    # -- Public control ------------------------------------------------------

    def set_gaze(self, tile_idx: int) -> None:
        """Set the active gaze tile. ``tile_idx == -1`` disables blur."""
        if tile_idx == -1:
            self._active_tile = -1
            return
        if tile_idx < 0 or tile_idx >= self._core.num_tiles:
            raise ValueError(f"tile_idx {tile_idx} out of [0, {self._core.num_tiles - 1}]")
        self._active_tile = int(tile_idx)

    def get_gaze(self) -> int:
        return self._active_tile

    # -- gym-style API -------------------------------------------------------

    def reset(self):
        if self._policy == "identity":
            self._active_tile = -1
        elif self._policy == "fixed_center":
            self._active_tile = self._core.center_tile
        # 'learned' — leave whatever the controller set previously
        obs = self._env.reset()
        return self._apply(obs)

    def step(self, action):
        obs, reward, done, info = self._env.step(action)
        return self._apply(obs), reward, done, info

    def close(self):  # pragma: no cover
        # Real ``crafter.Env`` has no ``close()``; DummyCrafterEnv does. Guard so
        # the trainer's end-of-run ``wrapper.close()`` never raises.
        close = getattr(self._env, "close", None)
        if callable(close):
            close()

    # -- internal ------------------------------------------------------------

    def _apply(self, obs: np.ndarray) -> np.ndarray:
        if self._active_tile < 0:
            return obs
        return self._core.apply(obs, self._active_tile)


def make_foveated_crafter(
    gaze_policy: str = "identity",
    fovea_hp: Optional[FoveaHP] = None,
    env_cfg: Optional[CrafterEnvConfig] = None,
    force_dummy: bool = False,
) -> FoveatedCrafterEnv:
    return FoveatedCrafterEnv(
        env_cfg=env_cfg,
        gaze_policy=gaze_policy,
        fovea_hp=fovea_hp,
        force_dummy=force_dummy,
    )
