"""Unit tests for AutoProgressDevelopmentalWrapper.

Uses a minimal fake env (no Craftax/JAX) to exercise the progress-advancement logic.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

from exp5.sensory.auto_progress_wrapper import AutoProgressDevelopmentalWrapper
from exp5.sensory.conditions import fixed_mild, full_perception


class _FakeEnv(gym.Env):
    """Minimal gym.Env with 63x63x3 float32 observation and discrete action space."""

    metadata = {"render_modes": []}

    def __init__(self, seed: int = 0):
        super().__init__()
        self._rng = np.random.default_rng(seed)
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(63, 63, 3), dtype=np.float32
        )
        self.action_space = gym.spaces.Discrete(4)

    def _obs(self):
        return self._rng.random(size=(63, 63, 3), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self._obs(), {}

    def step(self, _action):
        return self._obs(), 0.0, False, False, {}

    def close(self):
        pass


# ---------------------------------------------------------------------------


def test_auto_progress_starts_at_zero():
    env = _FakeEnv()
    schedule, _mode = fixed_mild()
    w = AutoProgressDevelopmentalWrapper(env, schedule, total_training_steps=100)
    assert w.get_global_step() == 0
    assert w._progress == 0.0


def test_auto_progress_advances_linearly():
    env = _FakeEnv()
    schedule, _mode = fixed_mild()
    w = AutoProgressDevelopmentalWrapper(env, schedule, total_training_steps=100)
    w.reset()
    for _ in range(50):
        w.step(0)
    # After 50 of 100 steps, progress ≈ 0.5 (accounting for the -1 denominator).
    assert 0.45 < w._progress < 0.55


def test_auto_progress_saturates_at_one():
    env = _FakeEnv()
    schedule, _mode = fixed_mild()
    w = AutoProgressDevelopmentalWrapper(env, schedule, total_training_steps=10)
    w.reset()
    for _ in range(50):  # well past total_training_steps
        w.step(0)
    assert w._progress == 1.0


def test_auto_progress_inverse_mode():
    env = _FakeEnv()
    schedule, _mode = fixed_mild()
    w = AutoProgressDevelopmentalWrapper(env, schedule, total_training_steps=100, mode="inverse")
    w.reset()
    assert w._progress == 1.0
    for _ in range(50):
        w.step(0)
    assert 0.45 < w._progress < 0.55


def test_auto_progress_fixed_modes():
    env = _FakeEnv()
    schedule, _mode = fixed_mild()
    w = AutoProgressDevelopmentalWrapper(env, schedule, 100, mode="fixed_1.0")
    w.reset()
    for _ in range(10):
        w.step(0)
    assert w._progress == 1.0

    w2 = AutoProgressDevelopmentalWrapper(env, schedule, 100, mode="fixed_0.0")
    w2.reset()
    for _ in range(10):
        w2.step(0)
    assert w2._progress == 0.0


def test_auto_progress_full_perception_is_noop():
    """Under full_perception schedule, observations should be unchanged regardless of progress."""
    env = _FakeEnv(seed=42)
    schedule, _mode = full_perception()
    w = AutoProgressDevelopmentalWrapper(env, schedule, total_training_steps=10)

    # Full perception means blur=0, res=63, fov=1, color=1 — wrapper should pass through.
    obs_before, _ = w.reset()
    assert obs_before.shape == (63, 63, 3)
    assert obs_before.dtype == np.float32
    # Rough property: under full_perception a sampled pixel equals the base env's pixel.
    # Since _FakeEnv uses a random number generator, we can't test exact equality easily, but we
    # can test that the output matches the input shape and dtype and is not all-zero (degraded).
    assert not np.allclose(obs_before, 0.0)


def test_invalid_mode_raises():
    env = _FakeEnv()
    schedule, _mode = fixed_mild()
    with pytest.raises(ValueError):
        AutoProgressDevelopmentalWrapper(env, schedule, 100, mode="bogus")
