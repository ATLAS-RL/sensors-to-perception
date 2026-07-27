"""
Bayesian optimization baseline using Optuna's TPE sampler.

Performs sequential model-based optimization over the reward weight space.
Optuna's Tree-structured Parzen Estimator (TPE) builds a probabilistic
model of the objective and uses it to pick promising configurations,
offering a strong baseline against the GA.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

import numpy as np
import optuna
from optuna.samplers import TPESampler

from ..ga.chromosome import (
    DEFAULT_GENE_CONFIGS,
    GeneConfig,
    RewardWeightChromosome,
)
from ..ga.evolution import FitnessResult


@dataclass
class BayesianOptResult:
    """Outcome of a Bayesian optimization run."""

    best_chromosome: RewardWeightChromosome
    best_fitness: float
    best_fitness_result: FitnessResult
    all_results: List[Tuple[RewardWeightChromosome, FitnessResult]]
    n_trials: int
    study: Any  # optuna.Study


class BayesianOptimizer:
    """
    Bayesian optimization over the reward weight space via Optuna TPE.

    Each trial suggests normalized gene values in [0, 1] which are decoded
    into a ``RewardWeightChromosome`` and evaluated through the supplied
    fitness function.

    Args:
        gene_configs: Gene configuration list. Defaults to DEFAULT_GENE_CONFIGS.
        n_trials: Number of optimization trials (evaluation budget).
        seed: Random seed for the TPE sampler.
    """

    def __init__(
        self,
        gene_configs: Optional[List[GeneConfig]] = None,
        n_trials: int = 92,
        seed: int = 42,
    ):
        self.gene_configs = (
            deepcopy(gene_configs) if gene_configs else deepcopy(DEFAULT_GENE_CONFIGS)
        )
        self.n_trials = n_trials
        self.seed = seed

    def run(
        self,
        evaluate_fn: Callable[[RewardWeightChromosome], FitnessResult],
        progress_callback: Optional[Callable[[int, int, float], None]] = None,
    ) -> BayesianOptResult:
        """
        Execute Bayesian optimization using Optuna TPE.

        Args:
            evaluate_fn: Callable that takes a chromosome and returns a
                FitnessResult.
            progress_callback: Optional ``(step, total, fitness)`` callback
                invoked after every trial.

        Returns:
            BayesianOptResult with the best chromosome and full history.
        """
        sampler = TPESampler(seed=self.seed)
        study = optuna.create_study(direction="maximize", sampler=sampler)

        all_results: List[Tuple[RewardWeightChromosome, FitnessResult]] = []

        def objective(trial: optuna.Trial) -> float:
            # Suggest normalized gene values in [0, 1]
            genes = []
            for cfg in self.gene_configs:
                val = trial.suggest_float(cfg.name, 0.0, 1.0)
                genes.append(val)

            chromosome = RewardWeightChromosome.from_array(
                np.array(genes), deepcopy(self.gene_configs)
            )
            result = evaluate_fn(chromosome)
            fitness = result.compute_fitness()
            all_results.append((chromosome.copy(), result))

            if progress_callback is not None:
                progress_callback(len(all_results), self.n_trials, fitness)

            return fitness

        # Suppress Optuna's default trial-level logging
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study.optimize(objective, n_trials=self.n_trials)

        # Reconstruct the best chromosome from the best trial's parameters
        best_trial = study.best_trial
        best_genes = [best_trial.params[cfg.name] for cfg in self.gene_configs]
        best_chromosome = RewardWeightChromosome.from_array(
            np.array(best_genes), deepcopy(self.gene_configs)
        )

        # The trial number is a zero-based index into all_results
        best_idx = best_trial.number
        best_result = all_results[best_idx][1]

        return BayesianOptResult(
            best_chromosome=best_chromosome,
            best_fitness=study.best_value,
            best_fitness_result=best_result,
            all_results=all_results,
            n_trials=self.n_trials,
            study=study,
        )
