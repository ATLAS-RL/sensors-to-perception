"""Real-coded genetic algorithm on the [0, 1]^d box via DEAP.

Defaults tuned for 18-D:
  - population_size=20 (vs exp-1's 12 at 5-D)
  - budget=150 → ~7 generations

Operators: tournament selection, blend crossover (cxBlend α=0.5), Gaussian mutation
with per-gene probability ≈ 1/d. Elitism preserves the top-`elite_size` individuals
unchanged across generations.
"""

from __future__ import annotations

import random
import time
from typing import Any

import numpy as np
from deap import base, creator, tools

from ._common import EvalFn, OptimizerResult, _Tracer

# Register DEAP types idempotently — multiple `optimize` calls in one session
# would otherwise trigger "class already defined" errors.
if not hasattr(creator, "_Exp5FitnessMax"):
    creator.create("_Exp5FitnessMax", base.Fitness, weights=(1.0,))
if not hasattr(creator, "_Exp5Individual"):
    creator.create("_Exp5Individual", list, fitness=creator._Exp5FitnessMax)


def _clip_inplace(ind: list, lo: np.ndarray, hi: np.ndarray) -> None:
    for i in range(len(ind)):
        ind[i] = float(np.clip(ind[i], lo[i], hi[i]))


def optimize(
    eval_fn: EvalFn,
    space: Any,
    budget: int = 150,
    seed: int = 42,
    population_size: int = 20,
    crossover_prob: float = 0.7,
    mutation_prob: float = 0.3,
    mutation_sigma: float = 0.15,
    tournament_size: int = 3,
    elite_size: int = 2,
    **_: Any,
) -> OptimizerResult:
    d = int(space.dimensionality)
    lo, hi = space.bounds()
    tracer = _Tracer(eval_fn, budget=budget)

    random.seed(int(seed))
    rng = np.random.default_rng(int(seed))

    toolbox = base.Toolbox()
    toolbox.register("attr_float", lambda: float(rng.random()))
    toolbox.register(
        "individual",
        tools.initRepeat,
        creator._Exp5Individual,
        toolbox.attr_float,
        n=d,
    )
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    def evaluate(ind: list) -> tuple:
        x = np.clip(np.asarray(ind, dtype=float), lo, hi)
        return (float(tracer(x).compute_fitness()),)

    toolbox.register("evaluate", evaluate)
    toolbox.register("mate", tools.cxBlend, alpha=0.5)
    toolbox.register("mutate", tools.mutGaussian, mu=0.0, sigma=mutation_sigma, indpb=1.0 / d)
    toolbox.register("select", tools.selTournament, tournsize=tournament_size)

    t0 = time.monotonic()

    pop = toolbox.population(n=population_size)
    for ind in pop:
        if tracer.budget_exhausted:
            break
        _clip_inplace(ind, lo, hi)
        ind.fitness.values = toolbox.evaluate(ind)

    gen = 0
    while not tracer.budget_exhausted:
        gen += 1

        elite = [toolbox.clone(ind) for ind in tools.selBest(pop, elite_size)]

        offspring = toolbox.select(pop, k=population_size - elite_size)
        offspring = [toolbox.clone(ind) for ind in offspring]

        for c1, c2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < crossover_prob:
                toolbox.mate(c1, c2)
                _clip_inplace(c1, lo, hi)
                _clip_inplace(c2, lo, hi)
                del c1.fitness.values
                del c2.fitness.values

        for ind in offspring:
            if random.random() < mutation_prob:
                toolbox.mutate(ind)
                _clip_inplace(ind, lo, hi)
                del ind.fitness.values

        for ind in offspring:
            if tracer.budget_exhausted:
                break
            if not ind.fitness.valid:
                ind.fitness.values = toolbox.evaluate(ind)

        pop = elite + offspring

    wall = time.monotonic() - t0

    return OptimizerResult(
        best_x=tracer.best_x if tracer.best_x is not None else np.full(d, 0.5),
        best_fitness=tracer.best_fitness,
        best_fitness_result=tracer.best_result,
        n_evaluations=len(tracer.history),
        wall_time_s=wall,
        method="ga",
        seed=seed,
        dimensionality=d,
        history=tracer.history,
        extra={
            "population_size": population_size,
            "generations": gen,
            "elite_size": elite_size,
            "mutation_sigma": mutation_sigma,
            "crossover_prob": crossover_prob,
            "mutation_prob": mutation_prob,
            "tournament_size": tournament_size,
        },
    )
