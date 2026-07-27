"""Shared test fixtures for exp-3 foveated-vision experiments."""

import numpy as np
import pytest

from exp3.environments.dummy_env import DummyEnv
from exp3.sensory import FoveaHP, FoveatedObservationWrapper


@pytest.fixture
def default_fovea_hp():
    """Default fovea HP, matching configs/default.yaml."""
    return FoveaHP(
        fovea_radius=8.0,
        base_blur=0.5,
        peripheral_blur=4.0,
        blur_falloff=0.3,
        num_blur_levels=5,
    )


@pytest.fixture
def dummy_env():
    """Lightweight dummy env (no JAX required)."""
    env = DummyEnv(max_steps=100, seed=42)
    yield env
    env.close()


@pytest.fixture
def sample_obs():
    """Sample 63x63x3 float32 observation with non-trivial texture."""
    return np.random.default_rng(42).random((63, 63, 3), dtype=np.float32)


@pytest.fixture
def foveated_dummy(dummy_env, default_fovea_hp):
    """Dummy env wrapped with FoveatedObservationWrapper."""
    return FoveatedObservationWrapper(dummy_env, hp=default_fovea_hp)
