"""Tests for GA selection, crossover, and mutation operators."""

import numpy as np
import pytest

from exp0.ga.chromosome import RewardWeightChromosome
from exp0.ga.operators import (
    CrossoverOperator,
    MutationOperator,
    SelectionOperator,
    blend_crossover,
    gaussian_mutation,
    one_point_crossover,
    polynomial_mutation,
    rank_selection,
    roulette_wheel_selection,
    tournament_selection,
    uniform_crossover,
)


def _make_population_with_fitness(n=10, seed=42):
    """Create a population where every chromosome has a fitness assigned."""
    rng = np.random.default_rng(seed)
    pop = []
    for i in range(n):
        c = RewardWeightChromosome.random(rng=rng)
        c.fitness = (float(i) / n,)  # increasing fitness: 0.0, 0.1, ...
        pop.append(c)
    return pop


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


class TestTournamentSelection:
    def test_returns_chromosome_from_population(self):
        """Tournament selection returns a chromosome that came from the population."""
        pop = _make_population_with_fitness()
        rng = np.random.default_rng(0)
        selected = tournament_selection(pop, tournament_size=3, rng=rng)
        assert isinstance(selected, RewardWeightChromosome)

    def test_returns_copy(self):
        """Selected chromosome is a copy, not a reference to one in the population."""
        pop = _make_population_with_fitness()
        rng = np.random.default_rng(0)
        selected = tournament_selection(pop, tournament_size=3, rng=rng)
        assert selected is not pop[0]

    def test_operator_wrapper(self):
        """SelectionOperator('tournament') is callable and returns a chromosome."""
        pop = _make_population_with_fitness()
        op = SelectionOperator(method="tournament", tournament_size=3, seed=42)
        selected = op(pop)
        assert isinstance(selected, RewardWeightChromosome)


class TestRouletteSelection:
    def test_returns_valid_chromosome(self):
        """Roulette selection returns a valid chromosome."""
        pop = _make_population_with_fitness()
        rng = np.random.default_rng(0)
        selected = roulette_wheel_selection(pop, rng=rng)
        assert isinstance(selected, RewardWeightChromosome)

    def test_handles_zero_fitness(self):
        """Roulette selection handles populations where some fitnesses are zero."""
        pop = _make_population_with_fitness()
        pop[0].fitness = (0.0,)
        rng = np.random.default_rng(0)
        selected = roulette_wheel_selection(pop, rng=rng)
        assert isinstance(selected, RewardWeightChromosome)

    def test_operator_wrapper(self):
        """SelectionOperator('roulette') works as a callable."""
        pop = _make_population_with_fitness()
        op = SelectionOperator(method="roulette", seed=42)
        selected = op(pop)
        assert isinstance(selected, RewardWeightChromosome)


class TestRankSelection:
    def test_returns_valid_chromosome(self):
        """Rank selection returns a valid chromosome."""
        pop = _make_population_with_fitness()
        rng = np.random.default_rng(0)
        selected = rank_selection(pop, rng=rng)
        assert isinstance(selected, RewardWeightChromosome)

    def test_operator_wrapper(self):
        """SelectionOperator('rank') works as a callable."""
        pop = _make_population_with_fitness()
        op = SelectionOperator(method="rank", seed=42)
        selected = op(pop)
        assert isinstance(selected, RewardWeightChromosome)


# ---------------------------------------------------------------------------
# Crossover
# ---------------------------------------------------------------------------


class TestUniformCrossover:
    def test_produces_two_children(self):
        """Uniform crossover returns a tuple of two children."""
        rng = np.random.default_rng(42)
        p1 = RewardWeightChromosome.from_array(np.array([0.1, 0.2, 0.3, 0.4, 0.5]))
        p2 = RewardWeightChromosome.from_array(np.array([0.6, 0.7, 0.8, 0.9, 1.0]))
        c1, c2 = uniform_crossover(p1, p2, rng=rng)
        assert isinstance(c1, RewardWeightChromosome)
        assert isinstance(c2, RewardWeightChromosome)

    def test_operator_wrapper(self):
        """CrossoverOperator('uniform') is callable."""
        p1 = RewardWeightChromosome.from_array(np.array([0.1, 0.2, 0.3, 0.4, 0.5]))
        p2 = RewardWeightChromosome.from_array(np.array([0.6, 0.7, 0.8, 0.9, 1.0]))
        op = CrossoverOperator(method="uniform", seed=42)
        c1, c2 = op(p1, p2)
        assert c1.genes.shape == (5,)
        assert c2.genes.shape == (5,)


class TestOnePointCrossover:
    def test_children_have_mixed_genes(self):
        """One-point crossover children contain genes from both parents."""
        rng = np.random.default_rng(42)
        p1 = RewardWeightChromosome.from_array(np.zeros(5))
        p2 = RewardWeightChromosome.from_array(np.ones(5))
        c1, c2 = one_point_crossover(p1, p2, rng=rng)

        # At least one child should have a mix of 0s and non-zeros (or 1s and non-ones)
        c1_has_both = not (np.all(c1.genes == 0.0) or np.all(c1.genes == 1.0))
        c2_has_both = not (np.all(c2.genes == 0.0) or np.all(c2.genes == 1.0))
        assert c1_has_both or c2_has_both


class TestBlendCrossover:
    def test_genes_in_range(self):
        """Blend crossover produces children with genes in [0, 1]."""
        rng = np.random.default_rng(42)
        p1 = RewardWeightChromosome.from_array(np.array([0.2, 0.3, 0.4, 0.5, 0.6]))
        p2 = RewardWeightChromosome.from_array(np.array([0.7, 0.8, 0.9, 0.1, 0.0]))
        c1, c2 = blend_crossover(p1, p2, rng=rng)
        assert np.all(c1.genes >= 0.0) and np.all(c1.genes <= 1.0)
        assert np.all(c2.genes >= 0.0) and np.all(c2.genes <= 1.0)


# ---------------------------------------------------------------------------
# Mutation
# ---------------------------------------------------------------------------


class TestGaussianMutation:
    def test_modifies_genes(self):
        """Gaussian mutation with high sigma modifies at least one gene."""
        rng = np.random.default_rng(42)
        c = RewardWeightChromosome.from_array(np.full(5, 0.5))
        mutated = gaussian_mutation(c, sigma=0.5, mutation_prob=1.0, rng=rng)
        assert not np.allclose(c.genes, mutated.genes)

    def test_genes_stay_in_range(self):
        """Mutated genes remain in [0, 1]."""
        rng = np.random.default_rng(42)
        c = RewardWeightChromosome.from_array(np.full(5, 0.5))
        mutated = gaussian_mutation(c, sigma=1.0, mutation_prob=1.0, rng=rng)
        assert np.all(mutated.genes >= 0.0)
        assert np.all(mutated.genes <= 1.0)

    def test_operator_wrapper(self):
        """MutationOperator('gaussian') is callable."""
        c = RewardWeightChromosome.from_array(np.full(5, 0.5))
        op = MutationOperator(method="gaussian", sigma=0.5, mutation_prob=1.0, seed=42)
        mutated = op(c)
        assert isinstance(mutated, RewardWeightChromosome)


class TestPolynomialMutation:
    def test_genes_in_range(self):
        """Polynomial mutation keeps genes in [0, 1]."""
        rng = np.random.default_rng(42)
        c = RewardWeightChromosome.from_array(np.full(5, 0.5))
        mutated = polynomial_mutation(c, eta=20.0, mutation_prob=1.0, rng=rng)
        assert np.all(mutated.genes >= 0.0)
        assert np.all(mutated.genes <= 1.0)

    def test_modifies_genes(self):
        """Polynomial mutation modifies genes when mutation_prob=1."""
        rng = np.random.default_rng(42)
        c = RewardWeightChromosome.from_array(np.full(5, 0.5))
        mutated = polynomial_mutation(c, eta=5.0, mutation_prob=1.0, rng=rng)
        assert not np.allclose(c.genes, mutated.genes)

    def test_operator_wrapper(self):
        """MutationOperator('polynomial') is callable."""
        c = RewardWeightChromosome.from_array(np.full(5, 0.5))
        op = MutationOperator(method="polynomial", eta=20.0, mutation_prob=1.0, seed=42)
        mutated = op(c)
        assert isinstance(mutated, RewardWeightChromosome)


class TestUnknownOperatorMethod:
    def test_unknown_selection_raises(self):
        """Unknown selection method raises ValueError."""
        pop = _make_population_with_fitness()
        op = SelectionOperator(method="unknown")
        with pytest.raises(ValueError, match="Unknown selection method"):
            op(pop)

    def test_unknown_crossover_raises(self):
        """Unknown crossover method raises ValueError."""
        p1 = RewardWeightChromosome.from_array(np.full(5, 0.5))
        p2 = RewardWeightChromosome.from_array(np.full(5, 0.5))
        op = CrossoverOperator(method="unknown")
        with pytest.raises(ValueError, match="Unknown crossover method"):
            op(p1, p2)

    def test_unknown_mutation_raises(self):
        """Unknown mutation method raises ValueError."""
        c = RewardWeightChromosome.from_array(np.full(5, 0.5))
        op = MutationOperator(method="unknown")
        with pytest.raises(ValueError, match="Unknown mutation method"):
            op(c)
