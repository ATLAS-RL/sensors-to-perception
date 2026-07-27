"""Unit tests for FoveatedObservationWrapper.

The most important test here is the race-condition sentinel: different gaze
positions must produce different wrapped observations. If this test passes,
we know set_gaze→observation is wired correctly.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

from exp3.sensory import FoveaHP, FoveatedObservationWrapper


class _StaticEnv(gym.Env):
    """Trivial env that returns a fixed observation regardless of action."""

    def __init__(self, obs: np.ndarray):
        super().__init__()
        self._obs = obs
        self.observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=obs.shape, dtype=obs.dtype)
        self.action_space = gym.spaces.Discrete(4)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self._obs.copy(), {}

    def step(self, action):
        return self._obs.copy(), 0.0, False, False, {}


def _make_textured_obs(seed: int = 0) -> np.ndarray:
    """Random-textured 63x63x3 float32 observation with non-trivial structure."""
    rng = np.random.default_rng(seed)
    return rng.random((63, 63, 3), dtype=np.float32)


def _make_wrapper(hp: FoveaHP = None) -> FoveatedObservationWrapper:
    env = _StaticEnv(_make_textured_obs())
    return FoveatedObservationWrapper(env, hp=hp)


# --- Shape / dtype / identity --------------------------------------------


def test_wrapper_preserves_shape_and_dtype():
    w = _make_wrapper()
    obs, _ = w.reset()
    assert obs.shape == (63, 63, 3)
    assert obs.dtype == np.float32


def test_identity_passthrough():
    w = _make_wrapper()
    w.set_gaze(-1)
    obs, _ = w.reset()
    # Raw observation should come through unchanged.
    assert np.allclose(obs, w.env._obs)


def test_invalid_tile_raises():
    w = _make_wrapper()
    with pytest.raises(ValueError):
        w.set_gaze(81)
    with pytest.raises(ValueError):
        w.set_gaze(-2)


# --- Race-condition sentinel ----------------------------------------------


def test_different_gaze_yields_different_observations():
    """SENTINEL: changing gaze must change the wrapped observation.

    If this test fails, the trainer's set_gaze→env.step ordering is wrong
    and Phase 1+ results are meaningless.
    """
    w = _make_wrapper()

    # Center tile (40) vs corner tile (0): must differ measurably.
    w.set_gaze(40)
    obs_center, _ = w.reset()

    w.set_gaze(0)
    obs_corner, _ = w.reset()

    # At least some pixels must differ, and the difference must be non-trivial.
    diff = np.abs(obs_center.astype(np.float32) - obs_corner.astype(np.float32))
    assert diff.max() > 1e-3, "gaze change had no effect on observation"
    assert (diff > 1e-4).sum() > 100, "gaze change affected too few pixels"


def test_center_gaze_preserves_central_region():
    """Looking at the center should leave the central fovea region sharpest
    (i.e., closer to the raw observation than the corner region)."""
    w = _make_wrapper()
    raw = w.env._obs.astype(np.float32)

    w.set_gaze(40)
    foveated, _ = w.reset()

    center_err = np.mean(np.abs(raw[28:35, 28:35] - foveated[28:35, 28:35]))
    corner_err = np.mean(np.abs(raw[0:7, 0:7] - foveated[0:7, 0:7]))
    assert center_err < corner_err, (
        f"center region should be sharper (center_err={center_err:.4f}, "
        f"corner_err={corner_err:.4f})"
    )


# --- Configurability -----------------------------------------------------


def test_larger_peripheral_blur_increases_distortion():
    """Wrapping with a larger peripheral_blur should produce more distortion
    at the image edge compared to a smaller peripheral_blur."""
    raw = _make_textured_obs(seed=7)

    w_low = FoveatedObservationWrapper(
        _StaticEnv(raw.copy()),
        hp=FoveaHP(peripheral_blur=1.0, base_blur=0.1, fovea_radius=4.0, blur_falloff=0.3),
    )
    w_high = FoveatedObservationWrapper(
        _StaticEnv(raw.copy()),
        hp=FoveaHP(peripheral_blur=6.0, base_blur=0.1, fovea_radius=4.0, blur_falloff=0.3),
    )
    w_low.set_gaze(40)
    w_high.set_gaze(40)

    obs_low, _ = w_low.reset()
    obs_high, _ = w_high.reset()

    # Corner regions (far from center tile 40) should be more blurred with higher periphery.
    corner_err_low = np.mean(np.abs(raw[0:7, 0:7] - obs_low[0:7, 0:7]))
    corner_err_high = np.mean(np.abs(raw[0:7, 0:7] - obs_high[0:7, 0:7]))
    assert corner_err_high > corner_err_low


def test_gaze_setting_is_idempotent():
    """Calling set_gaze twice with the same idx should be a no-op."""
    w = _make_wrapper()
    w.set_gaze(40)
    obs1, _ = w.reset()
    w.set_gaze(40)
    obs2, _ = w.reset()
    assert np.allclose(obs1, obs2)


def test_all_81_tiles_decodable():
    """All 81 tile indices should map to a valid, non-crashing observation."""
    w = _make_wrapper()
    outs = []
    for idx in range(81):
        w.set_gaze(idx)
        obs, _ = w.reset()
        outs.append(obs.copy())
    assert len(outs) == 81
    # At least some of them must differ (sanity)
    assert not np.allclose(outs[0], outs[80])
