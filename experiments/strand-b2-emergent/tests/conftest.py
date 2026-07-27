"""Shared test fixtures for exp-4 emergent-foveation experiments."""

import numpy as np
import pytest

from exp4.environments.dummy_env import DummyEnv
from exp4.sensory import AttentionHP, LearnedAttentionWrapper


@pytest.fixture
def default_attention_hp():
    """Default attention HP matching configs/agent/dqn.yaml."""
    return AttentionHP(sigma_max=4.0, pyramid_levels=5)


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
def attention_dummy(dummy_env, default_attention_hp):
    """Dummy env wrapped with LearnedAttentionWrapper."""
    return LearnedAttentionWrapper(dummy_env, hp=default_attention_hp)
