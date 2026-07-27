"""
Random search baseline optimizer.

Samples reward weight vectors uniformly at random and evaluates each one,
keeping track of the best solution found. Provides a compute-matched
baseline: given the same evaluation budget as the GA (population_size *
generations), random search uses that many independent samples.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from ..ga.chromosome import (
    DEFAULT_GENE_CONFIGS,
    ChromosomeFactory,
    GeneConfig,
    RewardWeightChromosome,
)
from ..ga.evolution import FitnessResult


@dataclass
class RandomSearchResult:
    """Outcome of a random search run."""

    best_chromosome: RewardWeightChromosome
    best_fitness: float
    best_fitness_result: FitnessResult
    all_results: List[Tuple[RewardWeightChromosome, FitnessResult]]
    n_evaluations: int


class RandomSearchOptimizer:
    """
    Random search over the reward weight space.

    Generates *n_evaluations* independent random chromosomes, evaluates each
    one through the supplied fitness function, and returns the best.

    Args:
        gene_configs: Gene configuration list. Defaults to DEFAULT_GENE_CONFIGS.
        n_evaluations: Total number of random samples to evaluate.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        gene_configs: Optional[List[GeneConfig]] = None,
        n_evaluations: int = 92,
        seed: int = 42,
    ):
        self.gene_configs = (
            deepcopy(gene_configs) if gene_configs else deepcopy(DEFAULT_GENE_CONFIGS)
        )
        self.n_evaluations = n_evaluations
        self.seed = seed

    def run(
        self,
        evaluate_fn: Callable[[RewardWeightChromosome], FitnessResult],
        progress_callback: Optional[Callable[[int, int, float], None]] = None,
    ) -> RandomSearchResult:
        """
        Execute random search.

        Args:
            evaluate_fn: Callable that takes a chromosome and returns a
                FitnessResult.
            progress_callback: Optional ``(step, total, fitness)`` callback
                invoked after every evaluation.

        Returns:
            RandomSearchResult with the best chromosome and full history.
        """
        factory = ChromosomeFactory(gene_configs=deepcopy(self.gene_configs), seed=self.seed)

        all_results: List[Tuple[RewardWeightChromosome, FitnessResult]] = []
        best_fitness = -float("inf")
        best_chromosome: Optional[RewardWeightChromosome] = None
        best_result: Optional[FitnessResult] = None

        # If evaluate_fn supports batch evaluation, generate all chromosomes
        # upfront and evaluate them in parallel.
        if hasattr(evaluate_fn, "evaluate_batch"):
            chromosomes = [factory.create_random() for _ in range(self.n_evaluations)]
            results = evaluate_fn.evaluate_batch(chromosomes)
            for i, (chromosome, result) in enumerate(zip(chromosomes, results)):
                fitness = result.compute_fitness()
                all_results.append((chromosome.copy(), result))

                if fitness > best_fitness:
                    best_fitness = fitness
                    best_chromosome = chromosome.copy()
                    best_result = result

                if progress_callback is not None:
                    progress_callback(i + 1, self.n_evaluations, fitness)
        else:
            for i in range(self.n_evaluations):
                chromosome = factory.create_random()
                result = evaluate_fn(chromosome)
                fitness = result.compute_fitness()
                all_results.append((chromosome.copy(), result))

                if fitness > best_fitness:
                    best_fitness = fitness
                    best_chromosome = chromosome.copy()
                    best_result = result

                if progress_callback is not None:
                    progress_callback(i + 1, self.n_evaluations, fitness)

        assert best_chromosome is not None and best_result is not None

        return RandomSearchResult(
            best_chromosome=best_chromosome,
            best_fitness=best_fitness,
            best_fitness_result=best_result,
            all_results=all_results,
            n_evaluations=self.n_evaluations,
        )
