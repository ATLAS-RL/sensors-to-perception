"""Hyperband-style two-stage TPE optimizer.

Multi-fidelity hyperparameter search via successive halving on top of Optuna's
TPE sampler. Two-stage variant calibrated for the AutoML 2026 acceptance-lift
experiment on the 5-D reward-weight space:

1. Stage 1 (low fidelity): TPE samples ``budget`` candidates, each evaluated by
   ``eval_fn_low`` (typically a reduced-training-episodes evaluator).
2. Stage 2 (full fidelity): top ``budget // eta`` candidates re-evaluated by
   ``eval_fn``. The best stage-2 chromosome is returned.

If ``eval_fn_low`` is None, the optimizer degrades gracefully to single-stage
TPE at full fidelity (equivalent to BO-TPE; useful for smoke tests on the mock
evaluator and for parity baselines on Hydra).
"""

from __future__ import annotations

import time
from copy import deepcopy
from typing import Callable, List, Optional, Tuple

import numpy as np
import optuna
from exp0.ga.chromosome import RewardWeightChromosome
from exp0.ga.evolution import FitnessResult
from optuna.samplers import TPESampler

from ._common import EvaluationRecord, OptimizerResult


def optimize(
    eval_fn: Callable[[RewardWeightChromosome], FitnessResult],
    space,
    budget: int = 50,
    seed: int = 42,
    *,
    eval_fn_low: Optional[Callable[[RewardWeightChromosome], FitnessResult]] = None,
    eta: int = 3,
    survivors_high: Optional[int] = None,
    **_,
) -> OptimizerResult:
    """Two-stage Hyperband-style TPE.

    Args:
        eval_fn: Full-fidelity evaluator (stage 2). Always used; stage 2 is mandatory.
        space: Design space exposing ``gene_configs``.
        budget: Number of stage-1 TPE candidates.
        seed: TPE sampler seed.
        eval_fn_low: Low-fidelity evaluator (stage 1). If None, single-stage TPE.
        eta: Successive-halving factor; survivors = max(1, budget // eta) by default.
        survivors_high: Explicit stage-2 survivor count; overrides ``eta`` when set.

    Returns:
        OptimizerResult with best chromosome from stage 2 (or stage 1 if no eval_fn_low).
        ``history`` concatenates stage-1 and stage-2 evaluation records.
    """
    gene_configs = deepcopy(space.gene_configs)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    stage1_records: List[Tuple[RewardWeightChromosome, float, FitnessResult]] = []
    history: List[EvaluationRecord] = []
    eval_idx = 0
    stage1_eval_fn = eval_fn_low if eval_fn_low is not None else eval_fn

    def stage1_objective(trial: optuna.Trial) -> float:
        nonlocal eval_idx
        genes = [trial.suggest_float(cfg.name, 0.0, 1.0) for cfg in gene_configs]
        chrom = RewardWeightChromosome.from_array(np.array(genes), deepcopy(gene_configs))
        result = stage1_eval_fn(chrom)
        fitness = float(result.compute_fitness())
        eval_idx += 1
        history.append(
            EvaluationRecord(
                eval_idx=eval_idx,
                genes=[float(g) for g in chrom.to_array()],
                fitness=fitness,
                success_rate=float(result.success_rate),
            )
        )
        stage1_records.append((chrom.copy(), fitness, result))
        return fitness

    t0 = time.monotonic()
    study.optimize(stage1_objective, n_trials=budget)

    if eval_fn_low is None:
        wall = time.monotonic() - t0
        best_chrom, best_fit, best_res = max(stage1_records, key=lambda r: r[1])
        return OptimizerResult(
            best_chromosome=best_chrom,
            best_fitness=best_fit,
            best_fitness_result=best_res,
            n_evaluations=eval_idx,
            wall_time_s=wall,
            method="hyperband_tpe",
            seed=seed,
            history=history,
            extra={
                "two_stage": False,
                "stage1_budget": budget,
                "stage2_budget": 0,
                "eta": eta,
            },
        )

    n_survivors = survivors_high if survivors_high is not None else max(1, budget // eta)
    n_survivors = min(n_survivors, len(stage1_records))
    stage1_sorted = sorted(stage1_records, key=lambda r: r[1], reverse=True)
    survivors = stage1_sorted[:n_survivors]

    stage2_records: List[Tuple[RewardWeightChromosome, float, FitnessResult]] = []
    for chrom, _s1_fit, _s1_res in survivors:
        result_high = eval_fn(chrom)
        fitness_high = float(result_high.compute_fitness())
        eval_idx += 1
        history.append(
            EvaluationRecord(
                eval_idx=eval_idx,
                genes=[float(g) for g in chrom.to_array()],
                fitness=fitness_high,
                success_rate=float(result_high.success_rate),
            )
        )
        stage2_records.append((chrom.copy(), fitness_high, result_high))

    wall = time.monotonic() - t0
    best_chrom, best_fit, best_res = max(stage2_records, key=lambda r: r[1])
    return OptimizerResult(
        best_chromosome=best_chrom,
        best_fitness=best_fit,
        best_fitness_result=best_res,
        n_evaluations=eval_idx,
        wall_time_s=wall,
        method="hyperband_tpe",
        seed=seed,
        history=history,
        extra={
            "two_stage": True,
            "stage1_budget": budget,
            "stage2_budget": n_survivors,
            "eta": eta,
        },
    )
