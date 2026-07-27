"""TPE Bayesian optimization via Optuna, generic over any DesignSpace.

Uses Optuna's default TPESampler with n_startup_trials=10. At budget=150 and
d=18, ~140 trials are TPE-informed.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import optuna

from ._common import EvalFn, OptimizerResult, _Tracer

# Silence Optuna progress logs — we track anytime curves ourselves.
optuna.logging.set_verbosity(optuna.logging.WARNING)


def optimize(
    eval_fn: EvalFn,
    space: Any,
    budget: int = 150,
    seed: int = 42,
    n_startup_trials: int = 10,
    **_: Any,
) -> OptimizerResult:
    d = int(space.dimensionality)
    lo, hi = space.bounds()
    tracer = _Tracer(eval_fn, budget=budget)

    sampler = optuna.samplers.TPESampler(seed=int(seed), n_startup_trials=n_startup_trials)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        x = np.array(
            [trial.suggest_float(f"x{i}", float(lo[i]), float(hi[i])) for i in range(d)],
            dtype=float,
        )
        result = tracer(x)
        return float(result.compute_fitness())

    t0 = time.monotonic()
    study.optimize(objective, n_trials=budget, show_progress_bar=False)
    wall = time.monotonic() - t0

    return OptimizerResult(
        best_x=tracer.best_x if tracer.best_x is not None else np.full(d, 0.5),
        best_fitness=tracer.best_fitness,
        best_fitness_result=tracer.best_result,
        n_evaluations=len(tracer.history),
        wall_time_s=wall,
        method="bayesian_opt",
        seed=seed,
        dimensionality=d,
        history=tracer.history,
        extra={"n_startup_trials": n_startup_trials},
    )
