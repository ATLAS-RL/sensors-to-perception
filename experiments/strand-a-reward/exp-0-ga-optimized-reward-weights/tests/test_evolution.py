"""Tests for the evolution engine and fitness computation."""

import numpy as np
import pytest

from exp0.ga.chromosome import RewardWeightChromosome
from exp0.ga.evolution import EvolutionEngine, FitnessResult, GenerationStats

# ---------------------------------------------------------------------------
# FitnessResult
# ---------------------------------------------------------------------------


class TestFitnessResult:
    def test_compute_fitness_default_weights(self):
        """compute_fitness with default weights (0.4, 0.3, 0.3)."""
        fr = FitnessResult(
            success_rate=1.0,
            efficiency=1.0,
            average_reward=1.0,
            episodes_completed=10,
            total_steps=1000,
        )
        fitness = fr.compute_fitness()
        # 0.4*1.0 + 0.3*1.0 + 0.3*1.0 = 1.0
        assert fitness == pytest.approx(1.0)

    def test_compute_fitness_custom_weights(self):
        """compute_fitness respects custom weight combinations."""
        fr = FitnessResult(
            success_rate=0.5,
            efficiency=0.8,
            average_reward=0.6,
            episodes_completed=10,
            total_steps=1000,
        )
        fitness = fr.compute_fitness(success_weight=0.5, efficiency_weight=0.25, reward_weight=0.25)
        expected = 0.5 * 0.5 + 0.25 * 0.8 + 0.25 * 0.6
        assert fitness == pytest.approx(expected)

    def test_compute_fitness_zero_weights(self):
        """All zero weights yields zero fitness."""
        fr = FitnessResult(
            success_rate=0.9,
            efficiency=0.9,
            average_reward=0.9,
            episodes_completed=10,
            total_steps=1000,
        )
        fitness = fr.compute_fitness(success_weight=0, efficiency_weight=0, reward_weight=0)
        assert fitness == pytest.approx(0.0)

    def test_compute_fitness_with_early_learning(self):
        """Early learning weight is included when positive and metric is provided."""
        fr = FitnessResult(
            success_rate=0.5,
            efficiency=0.5,
            average_reward=0.5,
            episodes_completed=10,
            total_steps=1000,
            extra_metrics={"early_learning": 1.0},
        )
        fitness = fr.compute_fitness(
            success_weight=0.3,
            efficiency_weight=0.3,
            reward_weight=0.3,
            early_learning_weight=0.1,
        )
        expected = 0.3 * 0.5 + 0.3 * 0.5 + 0.3 * 0.5 + 0.1 * 1.0
        assert fitness == pytest.approx(expected)


# ---------------------------------------------------------------------------
# EvolutionEngine
# ---------------------------------------------------------------------------


def _deterministic_fitness_fn(chromosome):
    """Fitness proportional to the sum of genes (deterministic)."""
    gene_sum = float(np.sum(chromosome.genes))
    return FitnessResult(
        success_rate=gene_sum / 5.0,
        efficiency=gene_sum / 5.0,
        average_reward=gene_sum / 5.0,
        episodes_completed=10,
        total_steps=1000,
    )


class TestEvolutionEngineInit:
    def test_engine_population_size(self):
        """Engine stores the configured population size."""
        engine = EvolutionEngine(population_size=15, seed=42)
        assert engine.population_size == 15

    def test_engine_defaults(self):
        """Engine has sensible defaults."""
        engine = EvolutionEngine(seed=42)
        assert engine.population_size == 20
        assert engine.elite_size == 2
        assert engine.generation == 0


class TestInitializePopulation:
    def test_correct_count(self):
        """initialize_population creates the right number of chromosomes."""
        engine = EvolutionEngine(population_size=12, seed=42)
        pop = engine.initialize_population()
        assert len(pop) == 12
        assert len(engine.population) == 12

    def test_all_chromosomes_valid(self):
        """All chromosomes in initial population have genes in [0, 1]."""
        engine = EvolutionEngine(population_size=10, seed=42)
        pop = engine.initialize_population()
        for c in pop:
            assert np.all(c.genes >= 0.0)
            assert np.all(c.genes <= 1.0)


class TestEvolveGeneration:
    def test_returns_generation_stats(self, dummy_fitness_fn):
        """evolve_generation returns a GenerationStats with valid fields."""
        engine = EvolutionEngine(population_size=10, elite_size=2, seed=42)
        engine.initialize_population()

        stats = engine.evolve_generation(dummy_fitness_fn)

        assert isinstance(stats, GenerationStats)
        assert stats.generation == 0
        assert stats.best_fitness >= stats.min_fitness
        assert stats.max_fitness >= stats.avg_fitness
        assert stats.std_fitness >= 0.0
        assert stats.population_diversity >= 0.0
        assert isinstance(stats.best_chromosome, dict)

    def test_generation_counter_increments(self, dummy_fitness_fn):
        """Generation counter increments after each evolve call."""
        engine = EvolutionEngine(population_size=8, seed=42)
        engine.initialize_population()

        engine.evolve_generation(dummy_fitness_fn)
        assert engine.generation == 1

        engine.evolve_generation(dummy_fitness_fn)
        assert engine.generation == 2


class TestMultiGeneration:
    def test_fitness_improves_over_generations(self):
        """With a deterministic fitness (sum-of-genes), best fitness should not decrease."""
        engine = EvolutionEngine(
            population_size=20,
            elite_size=2,
            crossover_prob=0.8,
            mutation_prob=0.3,
            seed=42,
        )
        engine.initialize_population()

        best_fitnesses = []
        for _ in range(10):
            stats = engine.evolve_generation(_deterministic_fitness_fn)
            best_fitnesses.append(stats.best_fitness)

        # With elitism, best fitness should be non-decreasing
        for i in range(1, len(best_fitnesses)):
            assert best_fitnesses[i] >= best_fitnesses[i - 1] - 1e-9

    def test_run_method(self):
        """engine.run() returns the best-ever chromosome after multiple generations."""
        engine = EvolutionEngine(population_size=10, seed=42)
        best = engine.run(_deterministic_fitness_fn, generations=5)
        assert isinstance(best, RewardWeightChromosome)
        assert best.fitness is not None


class TestGetBest:
    def test_get_best_returns_highest_fitness(self, dummy_fitness_fn):
        """get_best_chromosomes returns chromosomes sorted by fitness (descending)."""
        engine = EvolutionEngine(population_size=10, seed=42)
        engine.initialize_population()

        # Evaluate twice so the population has fitnesses assigned after evolution
        engine.evolve_generation(dummy_fitness_fn)
        engine.evaluate_population(dummy_fitness_fn)

        top3 = engine.get_best_chromosomes(n=3)
        assert len(top3) == 3
        fitnesses = [c.fitness[0] for c in top3]
        assert fitnesses == sorted(fitnesses, reverse=True)


class TestElitePreservation:
    def test_best_survives_across_generations(self):
        """The best-ever chromosome is preserved across generations."""
        engine = EvolutionEngine(
            population_size=10,
            elite_size=2,
            seed=42,
        )
        engine.initialize_population()

        # Run several generations
        for _ in range(5):
            engine.evolve_generation(_deterministic_fitness_fn)

        assert engine.best_ever is not None
        best_fitness = engine.best_ever.fitness[0]

        # Run more generations -- best_ever should not decrease
        for _ in range(5):
            engine.evolve_generation(_deterministic_fitness_fn)

        assert engine.best_ever.fitness[0] >= best_fitness - 1e-9
