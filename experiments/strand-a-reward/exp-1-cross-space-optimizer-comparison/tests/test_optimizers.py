"""Phase 0 exit gate: all 7 implemented optimizers run end-to-end on both design spaces.

PBT is deferred to Tier 2 per PLAN.md §4 and §Tier 1/2/3 cut points.
"""

import importlib

import pytest

from exp1.design_spaces.reward_weights import RewardWeightSpace
from exp1.design_spaces.sensory_schedules import SensoryScheduleSpace
from exp1.evaluation.mock import MockEvaluator

OPTIMIZERS = [
    "ga",
    "random_search",
    "bayesian_opt",
    "cma_es",
    "extrinsic_only",
    "uniform",
    "hand_tuned",
]

SPACES = [
    ("reward_weights", RewardWeightSpace),
    ("sensory_schedules", SensoryScheduleSpace),
]


@pytest.mark.parametrize("name", OPTIMIZERS)
def test_optimizer_module_imports(name):
    mod = importlib.import_module(f"exp1.baselines.{name}")
    assert hasattr(mod, "optimize"), f"exp1.baselines.{name} must expose optimize()"


@pytest.mark.parametrize("space_name,space_cls", SPACES)
@pytest.mark.parametrize("name", OPTIMIZERS)
def test_optimizer_runs_on_space(name, space_name, space_cls):
    """Smoke: each optimizer completes a tiny budget against a MockEvaluator.

    Covers both design spaces so Phase 2's 13-gene sensory space exercises
    the same contracts (gene_configs, sample/decode/encode, fixed_chromosome)
    that Phase 1 validated for the 5-gene reward-weight space.
    """
    space = space_cls()
    assert space.dimensionality > 0

    # Budget sized so CMA-ES's default popsize (4 + floor(3 ln d)) fits in one
    # generation at both d=5 (popsize=8) and d=13 (popsize=11). Smaller budgets
    # cause pycma's tell() to fail with fewer solutions than µ. GA clamps
    # population_size to budget, so a budget of 16 still finishes quickly.
    budget = 16
    eval_fn = MockEvaluator(seed=0, dimensionality=space.dimensionality)

    module = importlib.import_module(f"exp1.baselines.{name}")
    result = module.optimize(eval_fn, space, budget=budget, seed=42)

    assert result.best_chromosome is not None
    assert result.n_evaluations >= 1
    # RewardWeightChromosome is the generic container for both spaces.
    genes = result.best_chromosome.to_array()
    assert len(genes) == space.dimensionality


@pytest.mark.parametrize("space_name,space_cls", SPACES)
@pytest.mark.parametrize("fixed_name", ["extrinsic_only", "uniform", "hand_tuned"])
def test_fixed_baselines_resolve_on_both_spaces(fixed_name, space_name, space_cls):
    """Each space must provide its own fixed-baseline chromosome without crashing.

    This guards against the regression where exp-0's `get_fixed_chromosome`
    raises `ValueError: Unknown gene name` on sensory space (reward-weight
    names don't exist there).
    """
    space = space_cls()
    chromo = space.fixed_chromosome(fixed_name)
    assert chromo is not None
    assert len(chromo.to_array()) == space.dimensionality


def test_cma_es_handles_partial_final_generation():
    """CMA-ES must not crash when the budget tail has fewer solutions than `mu`.

    Regression: at d=13 (sensory) with default popsize=11 and mu=5, budget=92
    leaves a 4-solution remainder that pycma's tell() rejects
    (`passed solutions=4 < mu=5`). All 10 Phase 2 cma_es seeds hit this on
    2026-04-20.
    """
    import importlib

    space = SensoryScheduleSpace()
    eval_fn = MockEvaluator(seed=0, dimensionality=space.dimensionality)
    module = importlib.import_module("exp1.baselines.cma_es")
    # budget=92 reproduces the exact Phase 2 failure mode.
    result = module.optimize(eval_fn, space, budget=92, seed=42)
    assert result.best_chromosome is not None
    assert result.n_evaluations >= 80, "should evaluate most of the budget"


def test_sensory_materialize_produces_valid_schedule():
    """Sensory space must decode a chromosome into a usable `SensorySchedule`."""
    import numpy as np

    space = SensoryScheduleSpace()
    rng = np.random.default_rng(0)
    chromo = space.sample(rng)
    schedule = space.materialize(chromo)
    # 4 fidelity components at any progress, all finite.
    fid = schedule.get_fidelity(0.5)
    for key in ["blur_sigma", "resolution", "fov_pct", "color_alpha"]:
        assert np.isfinite(fid[key]), f"{key} not finite at p=0.5"
