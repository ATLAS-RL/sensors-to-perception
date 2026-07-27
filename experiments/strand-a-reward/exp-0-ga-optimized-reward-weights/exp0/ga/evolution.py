"""
Evolution Engine with DEAP Integration.

Main GA loop for evolving reward weight chromosomes.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from deap import base, creator

from .chromosome import ChromosomeFactory, GeneConfig, RewardWeightChromosome
from .operators import CrossoverOperator, MutationOperator, SelectionOperator


@dataclass
class FitnessResult:
    """Result of fitness evaluation for a chromosome."""

    success_rate: float
    efficiency: float
    average_reward: float
    episodes_completed: int
    total_steps: int
    extra_metrics: Dict[str, float] = field(default_factory=dict)

    def compute_fitness(
        self,
        success_weight: float = 0.4,
        efficiency_weight: float = 0.3,
        reward_weight: float = 0.3,
        early_learning_weight: float = 0.0,
    ) -> float:
        """Compute weighted fitness score."""
        fitness = (
            success_weight * self.success_rate
            + efficiency_weight * self.efficiency
            + reward_weight * self.average_reward
        )
        if early_learning_weight > 0.0:
            early_learning = self.extra_metrics.get("early_learning", 0.0)
            fitness += early_learning_weight * early_learning
        return fitness


@dataclass
class GenerationStats:
    """Statistics for a generation."""

    generation: int
    best_fitness: float
    avg_fitness: float
    std_fitness: float
    min_fitness: float
    max_fitness: float
    best_chromosome: Dict[str, float]
    population_diversity: float


class EvolutionEngine:
    """
    Main evolution engine using DEAP.

    Manages population evolution with elitism, selection, crossover, and mutation.
    """

    def __init__(
        self,
        population_size: int = 20,
        elite_size: int = 2,
        crossover_prob: float = 0.7,
        mutation_prob: float = 0.2,
        tournament_size: int = 3,
        mutation_sigma: float = 0.1,
        fitness_weights: Tuple[float, ...] = (0.4, 0.3, 0.3),
        gene_configs: Optional[List[GeneConfig]] = None,
        seed: Optional[int] = None,
    ):
        self.population_size = population_size
        self.elite_size = elite_size
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.fitness_weights = fitness_weights

        self.rng = np.random.default_rng(seed)

        self.chromosome_factory = ChromosomeFactory(gene_configs, seed)

        self.selection = SelectionOperator("tournament", tournament_size, seed=seed)
        self.crossover = CrossoverOperator("uniform", seed=seed)
        self.mutation = MutationOperator("gaussian", mutation_sigma, seed=seed)

        self.population: List[RewardWeightChromosome] = []
        self.generation = 0
        self.history: List[GenerationStats] = []
        self.best_ever: Optional[RewardWeightChromosome] = None

        self._setup_deap()

    def _setup_deap(self) -> None:
        """Setup DEAP creator and toolbox."""
        if not hasattr(creator, "FitnessMax"):
            creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        if not hasattr(creator, "Individual"):
            creator.create("Individual", list, fitness=creator.FitnessMax)

        self.toolbox = base.Toolbox()

    def initialize_population(self) -> List[RewardWeightChromosome]:
        """Create initial random population."""
        self.population = self.chromosome_factory.create_population(self.population_size)
        self.generation = 0
        return self.population

    def evaluate_population(
        self,
        fitness_func: Callable[[RewardWeightChromosome], FitnessResult],
        population: Optional[List[RewardWeightChromosome]] = None,
    ) -> List[RewardWeightChromosome]:
        """Evaluate fitness for all chromosomes in population.

        If *fitness_func* exposes an ``evaluate_batch`` method (e.g.
        :class:`RayParallelEvaluator`), unevaluated chromosomes are submitted
        as a single batch for parallel execution.  Otherwise falls back to
        sequential evaluation.
        """
        if population is None:
            population = self.population

        unevaluated = [(i, c) for i, c in enumerate(population) if c.fitness is None]
        if not unevaluated:
            return population

        if hasattr(fitness_func, "evaluate_batch") and len(unevaluated) > 1:
            indices, chromosomes = zip(*unevaluated)
            results = fitness_func.evaluate_batch(list(chromosomes))
            for idx, result in zip(indices, results):
                fitness = result.compute_fitness(*self.fitness_weights)
                population[idx].fitness = (fitness,)
        else:
            for _idx, chromosome in unevaluated:
                result = fitness_func(chromosome)
                fitness = result.compute_fitness(*self.fitness_weights)
                chromosome.fitness = (fitness,)

        return population

    def select_parents(self, num_parents: int) -> List[RewardWeightChromosome]:
        """Select parents for next generation."""
        return [self.selection(self.population) for _ in range(num_parents)]

    def create_offspring(
        self,
        parents: List[RewardWeightChromosome],
    ) -> List[RewardWeightChromosome]:
        """Create offspring through crossover and mutation."""
        offspring = []

        for i in range(0, len(parents) - 1, 2):
            parent1, parent2 = parents[i], parents[i + 1]

            if self.rng.random() < self.crossover_prob:
                child1, child2 = self.crossover(parent1, parent2)
            else:
                child1, child2 = parent1.copy(), parent2.copy()

            offspring.extend([child1, child2])

        if len(parents) % 2 == 1:
            offspring.append(parents[-1].copy())

        for i in range(len(offspring)):
            if self.rng.random() < self.mutation_prob:
                offspring[i] = self.mutation(offspring[i])

        return offspring

    def get_elite(self) -> List[RewardWeightChromosome]:
        """Get elite individuals (best fitness)."""
        sorted_pop = sorted(
            self.population,
            key=lambda c: c.fitness[0] if c.fitness else float("-inf"),
            reverse=True,
        )
        return [c.copy() for c in sorted_pop[: self.elite_size]]

    def evolve_generation(
        self,
        fitness_func: Callable[[RewardWeightChromosome], FitnessResult],
    ) -> GenerationStats:
        """Evolve one generation."""
        self.evaluate_population(fitness_func)

        stats = self._compute_stats()
        self.history.append(stats)

        best_current = max(self.population, key=lambda c: c.fitness[0])
        if self.best_ever is None or best_current.fitness[0] > self.best_ever.fitness[0]:
            self.best_ever = best_current.copy()

        elite = self.get_elite()

        num_offspring = self.population_size - self.elite_size
        parents = self.select_parents(num_offspring)

        offspring = self.create_offspring(parents)
        offspring = offspring[:num_offspring]

        self.population = elite + offspring

        for chromosome in self.population[self.elite_size :]:
            chromosome.fitness = None

        self.generation += 1

        self.mutation.set_generation_info(self.generation, 50)

        return stats

    def run(
        self,
        fitness_func: Callable[[RewardWeightChromosome], FitnessResult],
        generations: int,
        callback: Optional[Callable[[int, GenerationStats], bool]] = None,
    ) -> RewardWeightChromosome:
        """Run evolution for multiple generations."""
        if not self.population:
            self.initialize_population()

        for gen in range(generations):
            stats = self.evolve_generation(fitness_func)

            if callback is not None:
                should_stop = callback(gen, stats)
                if should_stop:
                    break

        return self.best_ever

    def _compute_stats(self) -> GenerationStats:
        """Compute statistics for current generation."""
        fitnesses = [c.fitness[0] for c in self.population if c.fitness]

        if not fitnesses:
            return GenerationStats(
                generation=self.generation,
                best_fitness=0.0,
                avg_fitness=0.0,
                std_fitness=0.0,
                min_fitness=0.0,
                max_fitness=0.0,
                best_chromosome={},
                population_diversity=0.0,
            )

        best_idx = np.argmax(fitnesses)
        best = self.population[best_idx]

        diversity = self._compute_diversity()

        return GenerationStats(
            generation=self.generation,
            best_fitness=max(fitnesses),
            avg_fitness=np.mean(fitnesses),
            std_fitness=np.std(fitnesses),
            min_fitness=min(fitnesses),
            max_fitness=max(fitnesses),
            best_chromosome=best.get_scaled_weights(),
            population_diversity=diversity,
        )

    def _compute_diversity(self) -> float:
        """Compute population diversity as average pairwise distance."""
        if len(self.population) < 2:
            return 0.0

        total_distance = 0.0
        count = 0

        for i in range(len(self.population)):
            for j in range(i + 1, len(self.population)):
                total_distance += self.population[i].distance(self.population[j])
                count += 1

        return total_distance / count if count > 0 else 0.0

    def save_checkpoint(self, path: str) -> None:
        """Save evolution state to file."""
        checkpoint = {
            "generation": self.generation,
            "population": [c.to_dict() for c in self.population],
            "best_ever": self.best_ever.to_dict() if self.best_ever else None,
            "history": [
                {
                    "generation": s.generation,
                    "best_fitness": s.best_fitness,
                    "avg_fitness": s.avg_fitness,
                    "std_fitness": s.std_fitness,
                    "min_fitness": s.min_fitness,
                    "max_fitness": s.max_fitness,
                    "best_chromosome": s.best_chromosome,
                    "population_diversity": s.population_diversity,
                }
                for s in self.history
            ],
            "config": {
                "population_size": self.population_size,
                "elite_size": self.elite_size,
                "crossover_prob": self.crossover_prob,
                "mutation_prob": self.mutation_prob,
                "fitness_weights": self.fitness_weights,
            },
        }

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(checkpoint, f, indent=2)

    def load_checkpoint(self, path: str) -> None:
        """Load evolution state from file."""
        with open(path, "r") as f:
            checkpoint = json.load(f)

        self.generation = checkpoint["generation"]
        self.population = [RewardWeightChromosome.from_dict(c) for c in checkpoint["population"]]
        if checkpoint["best_ever"]:
            self.best_ever = RewardWeightChromosome.from_dict(checkpoint["best_ever"])

        self.history = [GenerationStats(**s) for s in checkpoint["history"]]

    def get_best_chromosomes(self, n: int = 5) -> List[RewardWeightChromosome]:
        """Get top N chromosomes from current population."""
        sorted_pop = sorted(
            self.population,
            key=lambda c: c.fitness[0] if c.fitness else float("-inf"),
            reverse=True,
        )
        return [c.copy() for c in sorted_pop[:n]]


def create_evolution_engine(
    config: Dict[str, Any],
    gene_configs: Optional[List[GeneConfig]] = None,
) -> EvolutionEngine:
    """Factory function to create evolution engine from config."""
    pop_config = config.get("population", {})
    evo_config = config.get("evolution", {})
    mut_config = config.get("mutation", {})
    fit_config = config.get("fitness", {})

    weights = [
        fit_config.get("success_rate_weight", 0.4),
        fit_config.get("efficiency_weight", 0.3),
        fit_config.get("reward_weight", 0.3),
    ]
    early_learning_weight = fit_config.get("early_learning_weight", 0.0)
    if early_learning_weight > 0.0:
        weights.append(early_learning_weight)

    return EvolutionEngine(
        population_size=pop_config.get("size", 20),
        elite_size=pop_config.get("elite_size", 2),
        crossover_prob=evo_config.get("crossover_probability", 0.7),
        mutation_prob=evo_config.get("mutation_probability", 0.2),
        tournament_size=evo_config.get("tournament_size", 3),
        mutation_sigma=mut_config.get("sigma", 0.1),
        fitness_weights=tuple(weights),
        gene_configs=gene_configs,
    )
