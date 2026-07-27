"""Shared test fixtures for progressive sensory development experiments."""

import numpy as np
import pytest

from exp2.environments.dummy_env import DummyEnv
from exp2.sensory.schedule import SensorySchedule


@pytest.fixture
def full_fidelity_schedule():
    """Schedule with no degradation."""
    return SensorySchedule(
        blur_start_sigma=0.0,
        blur_end_sigma=0.0,
        blur_midpoint=0.5,
        resolution_start=63.0,
        resolution_end=63.0,
        resolution_midpoint=0.5,
        fov_start=1.0,
        fov_end=1.0,
        fov_midpoint=0.5,
        color_start_alpha=1.0,
        color_end_alpha=1.0,
        color_midpoint=0.5,
        sigmoid_k=10.0,
    )


@pytest.fixture
def development_schedule():
    """Schedule that develops from degraded to full."""
    return SensorySchedule(
        blur_start_sigma=2.0,
        blur_end_sigma=0.0,
        blur_midpoint=0.15,
        resolution_start=48.0,
        resolution_end=63.0,
        resolution_midpoint=0.15,
        fov_start=0.7,
        fov_end=1.0,
        fov_midpoint=0.10,
        color_start_alpha=0.5,
        color_end_alpha=1.0,
        color_midpoint=0.20,
        sigmoid_k=15.0,
    )


@pytest.fixture
def dummy_env():
    """Create a dummy environment for testing."""
    env = DummyEnv(max_steps=100, seed=42)
    yield env
    env.close()


@pytest.fixture
def sample_obs():
    """Sample 63x63x3 observation."""
    return np.random.default_rng(42).random((63, 63, 3), dtype=np.float32)
