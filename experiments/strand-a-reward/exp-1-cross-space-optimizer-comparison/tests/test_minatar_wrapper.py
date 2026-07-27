"""Smoke tests for the MinAtar -> Gymnasium wrapper.

Phase 3 cross-substrate retrain target. Tests pin the wrapper's contract with
the exp-1 trainer: 5-tuple step API, float32 obs in [0, 1], info dict has
the keys the trainer reads (`success`, `is_dead`, `episode_achievements`,
`health`, `achievements`), and seeded resets are deterministic.
"""

import numpy as np
import pytest

from exp1.environments.minatar_wrapper import (
    MINATAR_AVAILABLE,
    SUPPORTED_GAMES,
    make_minatar_env,
)

pytestmark = pytest.mark.skipif(
    not MINATAR_AVAILABLE,
    reason="MinAtar not installed (uv sync --extra minatar)",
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
    env = make_minatar_env(seed=42)
    obs, info = env.reset(seed=42)
    assert obs.dtype == np.float32
    assert obs.ndim == 3
    assert obs.shape[0] == 10 and obs.shape[1] == 10
    assert obs.shape[2] >= 1
    assert obs.min() >= 0.0 and obs.max() <= 1.0
    assert INFO_CONTRACT_KEYS.issubset(info.keys())
    env.close()


def test_step_returns_5_tuple():
    env = make_minatar_env(seed=42, max_episode_steps=64)
    env.reset(seed=42)
    for _ in range(20):
        obs, reward, terminated, truncated, info = env.step(0)
        assert obs.dtype == np.float32 and obs.shape == (10, 10, env.observation_space.shape[2])
        assert isinstance(reward, float)
        assert isinstance(terminated, bool) and isinstance(truncated, bool)
        assert INFO_CONTRACT_KEYS.issubset(info.keys())
        if terminated or truncated:
            env.reset(seed=42)
    env.close()


def test_truncates_at_max_episode_steps():
    # max_episode_steps=1 forces truncation on step 1 unless the engine
    # happens to terminate first (rare on a single NOOP from a fresh reset).
    # Try several resets to filter out unlucky natural-termination runs.
    truncated_seen = False
    for trial_seed in range(10):
        env = make_minatar_env(seed=trial_seed, max_episode_steps=1)
        env.reset(seed=trial_seed)
        _, _, terminated, truncated, _ = env.step(0)
        env.close()
        if truncated and not terminated:
            truncated_seen = True
            break
    assert truncated_seen, "wrapper must produce truncated=True at max_episode_steps"


def test_seeded_reset_is_deterministic():
    e1 = make_minatar_env(seed=7)
    e2 = make_minatar_env(seed=7)
    o1, _ = e1.reset(seed=7)
    o2, _ = e2.reset(seed=7)
    assert np.array_equal(o1, o2)
    e1.close()
    e2.close()


def test_action_space_matches_engine():
    env = make_minatar_env(game="breakout")
    assert env.action_space.n == env.num_actions
    assert env.num_actions >= 3
    env.close()


def test_supported_games_constant():
    assert "breakout" in SUPPORTED_GAMES
