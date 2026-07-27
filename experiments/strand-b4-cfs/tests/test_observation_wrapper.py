"""Observation wrapper tests against a minimal mock env (no Craftax / JAX)."""

import gymnasium as gym
import numpy as np

from exp6.sensory.schedule import schedule_for_condition
from exp6.sensory.wrapper import DevelopmentalObservationWrapper


class _MockPixelEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        self.observation_space = gym.spaces.Box(0.0, 1.0, (63, 63, 3), np.float32)
        self.action_space = gym.spaces.Discrete(4)
        self._rng = np.random.default_rng(0)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        return self._rng.random((63, 63, 3), dtype=np.float32), {}

    def step(self, action):
        obs = self._rng.random((63, 63, 3), dtype=np.float32)
        return obs, 0.0, False, False, {}


def _wrap(condition: str) -> DevelopmentalObservationWrapper:
    return DevelopmentalObservationWrapper(_MockPixelEnv(), schedule_for_condition(condition))


def test_identity_passes_through():
    w = _wrap("pixel_baseline")
    obs, _ = w.reset(seed=0)
    assert obs.shape == (63, 63, 3)
    assert obs.dtype == np.float32


def test_cfs_input_returns_same_shape_and_dtype():
    w = _wrap("cfs_input")
    w.set_progress(0.0)
    obs0, _ = w.reset(seed=0)
    w.set_progress(1.0)
    obs1, _ = w.reset(seed=0)
    for o in (obs0, obs1):
        assert o.shape == (63, 63, 3)
        assert o.dtype == np.float32
        assert 0.0 <= o.min() and o.max() <= 1.0


def test_blur_baseline_produces_different_output_early_vs_late():
    w = _wrap("blur_baseline")
    w.set_progress(0.0)
    obs_early, _ = w.reset(seed=0)
    w.set_progress(1.0)
    obs_late, _ = w.reset(seed=0)
    # Both shapes preserved; early should look more degraded (lower std) than late.
    assert obs_early.shape == obs_late.shape
    assert obs_early.std() < obs_late.std()


def test_set_progress_clips_to_unit_interval():
    w = _wrap("cfs_input")
    w.set_progress(-0.5)
    assert w._progress == 0.0
    w.set_progress(1.5)
    assert w._progress == 1.0
