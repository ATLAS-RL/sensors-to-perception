"""Smoke tests for the Procgen -> Gymnasium wrapper.

The procgen-gym wheel is Linux x86_64 / Windows only, so these tests are
skipped on the Mac dispatcher and run on worker-1.
"""

import numpy as np
import pytest

from exp1.environments.procgen_wrapper import (
    PROCGEN_AVAILABLE,
    SUPPORTED_GAMES,
    make_procgen_coinrun_env,
)

pytestmark = pytest.mark.skipif(
    not PROCGEN_AVAILABLE,
    reason="procgen-gym not installed (Linux only; uv sync --extra procgen)",
)

INFO_CONTRACT_KEYS = {
    "step",
    "inventory",
    "is_dead",
    "success",
    "new_achievement_this_step",
    "episode_achievements",
    "achievements",
    "health",
}


def test_reset_obs_shape_and_dtype():
    env = make_procgen_coinrun_env(seed=42)
    obs, info = env.reset(seed=42)
    assert obs.dtype == np.float32
    assert obs.shape == (63, 63, 3)
    assert obs.min() >= 0.0 and obs.max() <= 1.0
    assert INFO_CONTRACT_KEYS.issubset(info.keys())
    env.close()


def test_step_returns_5_tuple():
    env = make_procgen_coinrun_env(seed=42, max_episode_steps=20)
    env.reset(seed=42)
    for _ in range(5):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert obs.dtype == np.float32 and obs.shape == (63, 63, 3)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool) and isinstance(truncated, bool)
        assert INFO_CONTRACT_KEYS.issubset(info.keys())
        if terminated or truncated:
            env.reset(seed=42)
    env.close()


def test_truncates_at_max_episode_steps():
    env = make_procgen_coinrun_env(seed=42, max_episode_steps=5)
    env.reset(seed=42)
    truncated_seen = False
    for _ in range(20):
        _, _, terminated, truncated, _ = env.step(0)
        truncated_seen = truncated_seen or truncated
        if terminated or truncated:
            break
    env.close()
    assert truncated_seen


def test_action_space_is_15_discrete():
    env = make_procgen_coinrun_env(seed=42)
    assert env.action_space.n == 15
    env.close()


def test_supported_games_constant():
    assert "coinrun" in SUPPORTED_GAMES
    assert len(SUPPORTED_GAMES) == 16
