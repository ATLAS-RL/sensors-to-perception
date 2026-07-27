"""
Genetic Algorithm Operators.

Implements selection, crossover, and mutation operators for
reward weight chromosome evolution.
"""

from typing import List, Optional, Tuple

import numpy as np

from .chromosome import RewardWeightChromosome


def tournament_selection(
    population: List[RewardWeightChromosome],
    tournament_size: int = 3,
    rng: Optional[np.random.Generator] = None,
) -> RewardWeightChromosome:
    """
    Tournament selection operator.

    Randomly selects tournament_size individuals and returns the best one.
    """
    if rng is None:
        rng = np.random.default_rng()

    indices = rng.choice(len(population), size=tournament_size, replace=False)
    tournament = [population[i] for i in indices]
    best = max(tournament, key=lambda c: c.fitness[0] if c.fitness else float("-inf"))
    return best.copy()


def roulette_wheel_selection(
    population: List[RewardWeightChromosome],
    rng: Optional[np.random.Generator] = None,
) -> RewardWeightChromosome:
    """Roulette wheel (fitness proportionate) selection."""
    if rng is None:
        rng = np.random.default_rng()

    fitnesses = np.array([c.fitness[0] if c.fitness else 0.0 for c in population])
    min_fitness = fitnesses.min()
    if min_fitness < 0:
        fitnesses = fitnesses - min_fitness + 1e-6

    probs = fitnesses / fitnesses.sum()
    idx = rng.choice(len(population), p=probs)
    return population[idx].copy()


def rank_selection(
    population: List[RewardWeightChromosome],
    selection_pressure: float = 2.0,
    rng: Optional[np.random.Generator] = None,
) -> RewardWeightChromosome:
    """Rank-based selection."""
    if rng is None:
        rng = np.random.default_rng()

    n = len(population)
    sorted_pop = sorted(population, key=lambda c: c.fitness[0] if c.fitness else float("-inf"))

    ranks = np.arange(1, n + 1)
    probs = (2 - selection_pressure + 2 * (selection_pressure - 1) * (ranks - 1) / (n - 1)) / n
    probs = probs / probs.sum()

    idx = rng.choice(n, p=probs)
    return sorted_pop[idx].copy()


def uniform_crossover(
    parent1: RewardWeightChromosome,
    parent2: RewardWeightChromosome,
    crossover_prob: float = 0.5,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[RewardWeightChromosome, RewardWeightChromosome]:
    """Uniform crossover operator."""
    return parent1.crossover(parent2, crossover_type="uniform", rng=rng)


def one_point_crossover(
    parent1: RewardWeightChromosome,
    parent2: RewardWeightChromosome,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[RewardWeightChromosome, RewardWeightChromosome]:
    """One-point crossover operator."""
    return parent1.crossover(parent2, crossover_type="one_point", rng=rng)


def two_point_crossover(
    parent1: RewardWeightChromosome,
    parent2: RewardWeightChromosome,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[RewardWeightChromosome, RewardWeightChromosome]:
    """Two-point crossover operator."""
    return parent1.crossover(parent2, crossover_type="two_point", rng=rng)


def blend_crossover(
    parent1: RewardWeightChromosome,
    parent2: RewardWeightChromosome,
    alpha: float = 0.5,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[RewardWeightChromosome, RewardWeightChromosome]:
    """BLX-alpha (blend) crossover for continuous values."""
    return parent1.crossover(parent2, crossover_type="blend", rng=rng)


def gaussian_mutation(
    chromosome: RewardWeightChromosome,
    sigma: float = 0.1,
    mutation_prob: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> RewardWeightChromosome:
    """Gaussian mutation operator."""
    return chromosome.mutate(sigma=sigma, mutation_prob=mutation_prob, rng=rng)


def polynomial_mutation(
    chromosome: RewardWeightChromosome,
    eta: float = 20.0,
    mutation_prob: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> RewardWeightChromosome:
    """Polynomial mutation operator."""
    if rng is None:
        rng = np.random.default_rng()

    new_genes = chromosome.genes.copy()

    for i in range(len(new_genes)):
        if rng.random() < mutation_prob:
            y = new_genes[i]
            delta1 = y
            delta2 = 1.0 - y

            u = rng.random()

            if u < 0.5:
                xy = 1.0 - delta1
                val = 2.0 * u + (1.0 - 2.0 * u) * (xy ** (eta + 1.0))
                deltaq = (val ** (1.0 / (eta + 1.0))) - 1.0
            else:
                xy = 1.0 - delta2
                val = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (xy ** (eta + 1.0))
                deltaq = 1.0 - (val ** (1.0 / (eta + 1.0)))

            new_genes[i] = np.clip(y + deltaq, 0.0, 1.0)

    return RewardWeightChromosome.from_array(new_genes, chromosome.gene_configs)


def adaptive_mutation(
    chromosome: RewardWeightChromosome,
    generation: int,
    max_generations: int,
    sigma_start: float = 0.2,
    sigma_end: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> RewardWeightChromosome:
    """Adaptive mutation with decaying mutation strength."""
    progress = generation / max_generations
    sigma = sigma_start + progress * (sigma_end - sigma_start)
    return gaussian_mutation(chromosome, sigma=sigma, rng=rng)


class SelectionOperator:
    """Wrapper class for selection operators."""

    def __init__(
        self,
        method: str = "tournament",
        tournament_size: int = 3,
        selection_pressure: float = 2.0,
        seed: Optional[int] = None,
    ):
        self.method = method
        self.tournament_size = tournament_size
        self.selection_pressure = selection_pressure
        self.rng = np.random.default_rng(seed)

    def __call__(self, population: List[RewardWeightChromosome]) -> RewardWeightChromosome:
        if self.method == "tournament":
            return tournament_selection(population, self.tournament_size, self.rng)
        elif self.method == "roulette":
            return roulette_wheel_selection(population, self.rng)
        elif self.method == "rank":
            return rank_selection(population, self.selection_pressure, self.rng)
        else:
            raise ValueError(f"Unknown selection method: {self.method}")


class CrossoverOperator:
    """Wrapper class for crossover operators."""

    def __init__(
        self,
        method: str = "uniform",
        crossover_prob: float = 0.5,
        alpha: float = 0.5,
        seed: Optional[int] = None,
    ):
        self.method = method
        self.crossover_prob = crossover_prob
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)

    def __call__(
        self,
        parent1: RewardWeightChromosome,
        parent2: RewardWeightChromosome,
    ) -> Tuple[RewardWeightChromosome, RewardWeightChromosome]:
        if self.method == "uniform":
            return uniform_crossover(parent1, parent2, self.crossover_prob, self.rng)
        elif self.method == "one_point":
            return one_point_crossover(parent1, parent2, self.rng)
        elif self.method == "two_point":
            return two_point_crossover(parent1, parent2, self.rng)
        elif self.method == "blend":
            return blend_crossover(parent1, parent2, self.alpha, self.rng)
        else:
            raise ValueError(f"Unknown crossover method: {self.method}")


class MutationOperator:
    """Wrapper class for mutation operators."""

    def __init__(
        self,
        method: str = "gaussian",
        sigma: float = 0.1,
        mutation_prob: float = 1.0,
        eta: float = 20.0,
        adaptive: bool = False,
        sigma_start: float = 0.2,
        sigma_end: float = 0.05,
        seed: Optional[int] = None,
    ):
        self.method = method
        self.sigma = sigma
        self.mutation_prob = mutation_prob
        self.eta = eta
        self.adaptive = adaptive
        self.sigma_start = sigma_start
        self.sigma_end = sigma_end
        self.rng = np.random.default_rng(seed)

        self.generation = 0
        self.max_generations = 1

    def set_generation_info(self, generation: int, max_generations: int) -> None:
        """Update generation info for adaptive mutation."""
        self.generation = generation
        self.max_generations = max_generations

    def __call__(self, chromosome: RewardWeightChromosome) -> RewardWeightChromosome:
        if self.adaptive:
            return adaptive_mutation(
                chromosome,
                self.generation,
                self.max_generations,
                self.sigma_start,
                self.sigma_end,
                self.rng,
            )
        elif self.method == "gaussian":
            return gaussian_mutation(chromosome, self.sigma, self.mutation_prob, self.rng)
        elif self.method == "polynomial":
            return polynomial_mutation(chromosome, self.eta, self.mutation_prob, self.rng)
        else:
            raise ValueError(f"Unknown mutation method: {self.method}")
