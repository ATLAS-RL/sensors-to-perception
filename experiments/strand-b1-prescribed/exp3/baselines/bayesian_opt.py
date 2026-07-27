"""Bayesian optimization (TPE via Optuna) over a generic DesignSpace.

Operates on the unit-cube [0,1]^D and delegates decode+evaluation to the space
and the user's eval_fn. Matches exp-1's optimize(eval_fn, space, budget, seed)
interface.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import optuna

from ._common import FitnessResult, OptimizerResult, Tracer


def optimize(
    eval_fn: Callable[[np.ndarray], FitnessResult],
    space,
    budget: int = 48,
    seed: int = 0,
    n_startup_trials: int = 8,
    **_,
) -> OptimizerResult:
    """Run Optuna TPE over `space` for `budget` evaluations.

    Args:
        eval_fn: Maps a candidate np.ndarray in [0,1]^D → FitnessResult.
        space:   DesignSpace-like with `.dimensionality` and `.decode(x)`.
        budget:  Number of trials.
        seed:    Study seed.
        n_startup_trials: Random trials before TPE kicks in.
    """
    tracer = Tracer(eval_fn, space)
    dim = int(space.dimensionality)

    sampler = optuna.samplers.TPESampler(
        seed=seed,
        n_startup_trials=n_startup_trials,
        multivariate=True,
    )
    study = optuna.create_study(direction="maximize", sampler=sampler)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        x = np.array(
            [trial.suggest_float(f"x{i}", 0.0, 1.0) for i in range(dim)],
            dtype=np.float64,
        )
        result = tracer(x)
        return result.compute_fitness()

    t0 = time.monotonic()
    study.optimize(objective, n_trials=budget, gc_after_trial=True)
    wall = time.monotonic() - t0

    assert tracer.best_candidate is not None
    return OptimizerResult(
        best_candidate=tracer.best_candidate,
        best_decoded=tracer.best_decoded,
        best_fitness=tracer.best_fitness,
        best_fitness_result=tracer.best_result,
        n_evaluations=len(tracer.history),
        wall_time_s=wall,
        method="bayesian_opt_tpe",
        seed=seed,
        history=tracer.history,
    )
