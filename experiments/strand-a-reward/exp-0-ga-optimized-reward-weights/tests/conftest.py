"""Shared test fixtures."""

import numpy as np
import pytest

from exp0.environments.dummy_env import make_dummy_env
from exp0.ga.chromosome import (
    ChromosomeFactory,
)
from exp0.ga.evolution import FitnessResult


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def chromosome_factory():
    return ChromosomeFactory(seed=42)


@pytest.fixture
def sample_chromosome(chromosome_factory):
    return chromosome_factory.create_random()


@pytest.fixture
def sample_population(chromosome_factory):
    return chromosome_factory.create_population(10)


@pytest.fixture
def dummy_env():
    env = make_dummy_env(max_episode_steps=100, seed=42)
    yield env
    env.close()


@pytest.fixture
def dummy_fitness_fn():
    rng = np.random.default_rng(42)

    def fn(chromosome):
        return FitnessResult(
            success_rate=rng.random() * 0.5,
            efficiency=rng.random(),
            average_reward=rng.random(),
            episodes_completed=10,
            total_steps=1000,
        )

    return fn
