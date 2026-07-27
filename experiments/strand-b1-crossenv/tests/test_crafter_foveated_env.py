"""Tests for the env-seam adapter CrafterFoveatedEnv (DummyCrafterEnv fallback)."""

from __future__ import annotations

import numpy as np

from exp3.environments.crafter_foveated_env import (
    CRAFTER_ACHIEVEMENTS,
    CrafterFoveatedEnv,
    make_crafter_foveated_env,
)


def _make():
    # force_dummy keeps the test deterministic + crafter-independent regardless
    # of whether real crafter happens to be installed locally.
    return make_crafter_foveated_env(
        gaze_policy="fixed_center", max_episode_steps=50, seed=0, force_dummy=True
    )


def test_reset_returns_two_tuple():
    env = _make()
    out = env.reset()
    assert isinstance(out, tuple) and len(out) == 2
    obs, info = out
    assert obs.shape == (64, 64, 3)
    assert obs.dtype == np.float32
    assert obs.min() >= 0.0 and obs.max() <= 1.0
    # Initial info: all-zero achievements, no success.
    assert info["episode_achievements"] == 0
    assert info["success"] is False
    assert info["inventory"] == {name: 0 for name in CRAFTER_ACHIEVEMENTS}


def test_step_returns_five_tuple_with_expected_info():
    env = _make()
    env.reset()
    out = env.step(0)
    assert isinstance(out, tuple) and len(out) == 5
    obs, reward, terminated, truncated, info = out
    assert obs.shape == (64, 64, 3)
    assert obs.dtype == np.float32
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert truncated is False  # trainer owns truncation
    for key in (
        "step",
        "inventory",
        "is_dead",
        "success",
        "new_achievement_this_step",
        "episode_achievements",
        "achievements",
        "health",
    ):
        assert key in info, f"missing info key: {key}"
    assert isinstance(info["inventory"], dict)
    assert isinstance(info["achievements"], dict)
    assert isinstance(info["is_dead"], bool)


def test_inventory_is_name_keyed_dict():
    env = _make()
    env.reset()
    _, _, _, _, info = env.step(1)
    # SkillCompletionBonus reads info["inventory"] as a {name:int} dict.
    assert set(info["inventory"].keys()) == set(CRAFTER_ACHIEVEMENTS)
    assert all(isinstance(v, int) for v in info["inventory"].values())


def test_num_tiles_is_64():
    env = _make()
    assert env.NUM_TILES == 64
    assert isinstance(env, CrafterFoveatedEnv)


def test_observation_and_action_space():
    env = _make()
    assert env.observation_space.shape == (64, 64, 3)
    assert env.action_space.n == 17


def test_set_gaze_passthrough_and_bounds():
    env = _make()
    env.set_gaze(0)
    assert env.get_gaze() == 0
    env.set_gaze(63)
    assert env.get_gaze() == 63
    # Identity passthrough.
    env.set_gaze(-1)
    assert env.get_gaze() == -1
    # Out of range raises.
    for bad in (64, 100):
        try:
            env.set_gaze(bad)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"set_gaze({bad}) should have raised ValueError")


def test_episode_achievement_accumulation_monotone():
    env = _make()
    env.reset()
    last = 0
    for _ in range(50):
        _, _, terminated, _, info = env.step(env.action_space.sample())
        assert info["episode_achievements"] >= last
        last = info["episode_achievements"]
        if terminated:
            break
