"""End-to-end smoke tests for all 7 optimizer wrappers.

Each optimizer is exercised on:
  - A 5-D `RewardWeightSpace`  (ensures reward-only legacy still works)
  - An 18-D `JointDesignSpace` (the primary target space)

with a small budget and a `MockEvaluator` — no JAX, no Craftax, no GPU.

Runs in <30 seconds total on CPU.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from exp5.design_spaces.joint import JointDesignSpace
from exp5.design_spaces.reward_weights import RewardWeightSpace
from exp5.evaluation.mock import MockEvaluator

METHODS = [
    "ga",
    "random_search",
    "bayesian_opt",
    "cma_es",
    "extrinsic_only",
    "uniform",
    "hand_tuned",
]


# ---------------------------------------------------------------------------
# Import graph
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", METHODS)
def test_optimizer_module_imports(name: str) -> None:
    mod = importlib.import_module(f"exp5.baselines.{name}")
    assert hasattr(mod, "optimize"), f"exp5.baselines.{name} must expose optimize()"


# ---------------------------------------------------------------------------
# Search optimizers (non-trivial budget)
# ---------------------------------------------------------------------------


SEARCH_METHODS = ["ga", "random_search", "bayesian_opt", "cma_es"]
FIXED_METHODS = ["extrinsic_only", "uniform", "hand_tuned"]


@pytest.mark.parametrize("name", SEARCH_METHODS)
def test_search_optimizer_on_reward_space(name: str) -> None:
    mod = importlib.import_module(f"exp5.baselines.{name}")
    space = RewardWeightSpace()
    mock = MockEvaluator(dimensionality=space.dimensionality, seed=1)
    result = mod.optimize(mock, space, budget=12, seed=42)

    assert result.method == name
    assert result.seed == 42
    assert result.dimensionality == 5
    assert result.best_x.shape == (5,)
    assert np.all(result.best_x >= 0.0 - 1e-9) and np.all(result.best_x <= 1.0 + 1e-9)
    assert 1 <= result.n_evaluations <= 12
    assert len(result.history) == result.n_evaluations


@pytest.mark.parametrize("name", SEARCH_METHODS)
def test_search_optimizer_on_joint_space(name: str) -> None:
    mod = importlib.import_module(f"exp5.baselines.{name}")
    space = JointDesignSpace()
    mock = MockEvaluator(dimensionality=space.dimensionality, seed=2)
    result = mod.optimize(mock, space, budget=20, seed=7)

    assert result.dimensionality == 18
    assert result.best_x.shape == (18,)
    assert np.all(result.best_x >= 0.0 - 1e-9) and np.all(result.best_x <= 1.0 + 1e-9)
    assert 1 <= result.n_evaluations <= 20
    # Every search optimizer should produce a valid best fitness on the unimodal
    # Gaussian-bump mock surface.
    assert result.best_fitness > 0.0


@pytest.mark.parametrize("name", SEARCH_METHODS)
def test_search_optimizer_history_records_x(name: str) -> None:
    mod = importlib.import_module(f"exp5.baselines.{name}")
    space = JointDesignSpace()
    mock = MockEvaluator(dimensionality=space.dimensionality, seed=3)
    result = mod.optimize(mock, space, budget=10, seed=0)

    for rec in result.history:
        assert len(rec.x) == 18
        assert np.isfinite(rec.fitness)
        assert 0.0 <= rec.success_rate <= 1.0


# ---------------------------------------------------------------------------
# Fixed-point baselines
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", FIXED_METHODS)
def test_fixed_baseline_on_joint_space(name: str) -> None:
    mod = importlib.import_module(f"exp5.baselines.{name}")
    space = JointDesignSpace()
    mock = MockEvaluator(dimensionality=space.dimensionality, seed=4)
    result = mod.optimize(mock, space, seed=42)

    assert result.n_evaluations == 1
    assert result.best_x.shape == (18,)
    assert np.all(result.best_x >= 0.0) and np.all(result.best_x <= 1.0)
    assert "fixed_point_label" in result.extra


def test_extrinsic_only_has_zero_reward_genes() -> None:
    mod = importlib.import_module("exp5.baselines.extrinsic_only")
    space = JointDesignSpace()
    mock = MockEvaluator(dimensionality=space.dimensionality, seed=5)
    result = mod.optimize(mock, space, seed=42)
    np.testing.assert_allclose(result.best_x[:5], 0.0, atol=1e-9)


def test_uniform_has_constant_half_vector() -> None:
    mod = importlib.import_module("exp5.baselines.uniform")
    space = JointDesignSpace()
    mock = MockEvaluator(dimensionality=space.dimensionality, seed=6)
    result = mod.optimize(mock, space, seed=42)
    np.testing.assert_allclose(result.best_x, 0.5, atol=1e-9)


# ---------------------------------------------------------------------------
# OptimizerResult serialization
# ---------------------------------------------------------------------------


def test_optimizer_result_serializes() -> None:
    mod = importlib.import_module("exp5.baselines.random_search")
    space = JointDesignSpace()
    mock = MockEvaluator(dimensionality=space.dimensionality, seed=7)
    result = mod.optimize(mock, space, budget=5, seed=42)
    d = result.to_dict()

    assert d["method"] == "random_search"
    assert d["dimensionality"] == 18
    assert len(d["best_x"]) == 18
    assert "best_fitness" in d
    assert "best_fitness_result" in d
    for key in ("success_rate", "efficiency", "average_reward", "episodes_completed"):
        assert key in d["best_fitness_result"]
    assert len(d["history"]) == result.n_evaluations
    for rec in d["history"]:
        assert "i" in rec and "x" in rec and "fitness" in rec
        assert len(rec["x"]) == 18
