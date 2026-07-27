"""Tests for RewardWeightChromosome creation, scaling, mutation, crossover, and serialization."""

import numpy as np
import pytest

from exp0.ga.chromosome import (
    DEFAULT_GENE_CONFIGS,
    ChromosomeFactory,
    GeneConfig,
    RewardWeightChromosome,
)


class TestDefaultGeneConfigs:
    def test_default_gene_configs_count(self):
        """DEFAULT_GENE_CONFIGS should contain exactly 5 genes."""
        assert len(DEFAULT_GENE_CONFIGS) == 5

    def test_default_gene_configs_names(self):
        """All 5 expected gene names are present."""
        names = [cfg.name for cfg in DEFAULT_GENE_CONFIGS]
        assert "curiosity_weight" in names
        assert "exploration_bonus" in names
        assert "skill_completion_bonus" in names
        assert "death_penalty_scale" in names
        assert "action_entropy_weight" in names

    def test_default_gene_configs_ranges(self):
        """Each gene config has min_scaled < max_scaled."""
        for cfg in DEFAULT_GENE_CONFIGS:
            assert cfg.min_scaled < cfg.max_scaled, f"{cfg.name}: min >= max"


class TestRandomCreation:
    def test_random_creation_genes_in_unit_range(self, rng):
        """Randomly created chromosome genes are all in [0, 1]."""
        c = RewardWeightChromosome.random(rng=rng)
        assert c.genes.shape == (5,)
        assert np.all(c.genes >= 0.0)
        assert np.all(c.genes <= 1.0)

    def test_random_creation_has_no_fitness(self, rng):
        """Newly created random chromosomes have no fitness assigned."""
        c = RewardWeightChromosome.random(rng=rng)
        assert c.fitness is None


class TestFromArray:
    def test_from_array_basic(self):
        """from_array creates a chromosome with the given genes."""
        arr = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        c = RewardWeightChromosome.from_array(arr)
        np.testing.assert_allclose(c.genes, arr)

    def test_from_array_clips_values(self):
        """Values outside [0, 1] are clipped."""
        arr = np.array([-0.5, 0.5, 1.5, 0.0, 1.0])
        c = RewardWeightChromosome.from_array(arr)
        assert np.all(c.genes >= 0.0)
        assert np.all(c.genes <= 1.0)
        assert c.genes[0] == 0.0
        assert c.genes[2] == 1.0


class TestScaledWeights:
    def test_get_scaled_weights_keys(self, sample_chromosome):
        """Scaled weights dictionary has all gene names as keys."""
        weights = sample_chromosome.get_scaled_weights()
        expected_names = {cfg.name for cfg in DEFAULT_GENE_CONFIGS}
        assert set(weights.keys()) == expected_names

    def test_get_scaled_weights_correct_scaling(self):
        """Scaling maps 0 -> min_scaled and 1 -> max_scaled."""
        c_zero = RewardWeightChromosome.from_array(np.zeros(5))
        c_one = RewardWeightChromosome.from_array(np.ones(5))

        w_zero = c_zero.get_scaled_weights()
        w_one = c_one.get_scaled_weights()

        for cfg in DEFAULT_GENE_CONFIGS:
            assert w_zero[cfg.name] == pytest.approx(cfg.min_scaled)
            assert w_one[cfg.name] == pytest.approx(cfg.max_scaled)

    def test_get_scaled_weights_midpoint(self):
        """Gene value 0.5 maps to the midpoint of the scaled range."""
        c = RewardWeightChromosome.from_array(np.full(5, 0.5))
        weights = c.get_scaled_weights()
        for cfg in DEFAULT_GENE_CONFIGS:
            expected = (cfg.min_scaled + cfg.max_scaled) / 2.0
            assert weights[cfg.name] == pytest.approx(expected)


class TestGetSetGeneValue:
    def test_round_trip_scaled(self, sample_chromosome):
        """Setting and getting a scaled gene value round-trips correctly."""
        name = "curiosity_weight"
        sample_chromosome.set_gene_value(name, 1.5, scaled=True)
        retrieved = sample_chromosome.get_gene_value(name, scaled=True)
        assert retrieved == pytest.approx(1.5)

    def test_round_trip_normalized(self, sample_chromosome):
        """Setting and getting a normalized gene value round-trips correctly."""
        name = "exploration_bonus"
        sample_chromosome.set_gene_value(name, 0.7, scaled=False)
        retrieved = sample_chromosome.get_gene_value(name, scaled=False)
        assert retrieved == pytest.approx(0.7)

    def test_unknown_gene_raises(self, sample_chromosome):
        """Accessing an unknown gene name raises ValueError."""
        with pytest.raises(ValueError, match="Unknown gene name"):
            sample_chromosome.get_gene_value("nonexistent_gene")

        with pytest.raises(ValueError, match="Unknown gene name"):
            sample_chromosome.set_gene_value("nonexistent_gene", 0.5)


class TestMutate:
    def test_mutate_returns_new_chromosome(self, sample_chromosome, rng):
        """Mutation returns a new chromosome, not the original."""
        mutated = sample_chromosome.mutate(sigma=0.1, rng=rng)
        assert mutated is not sample_chromosome

    def test_mutate_genes_in_range(self, sample_chromosome, rng):
        """Mutated genes remain in [0, 1]."""
        mutated = sample_chromosome.mutate(sigma=0.5, mutation_prob=1.0, rng=rng)
        assert np.all(mutated.genes >= 0.0)
        assert np.all(mutated.genes <= 1.0)

    def test_mutate_changes_genes(self, rng):
        """With high sigma and full mutation probability, genes should change."""
        c = RewardWeightChromosome.from_array(np.full(5, 0.5))
        mutated = c.mutate(sigma=0.5, mutation_prob=1.0, rng=rng)
        assert not np.allclose(c.genes, mutated.genes)


class TestCrossover:
    @pytest.mark.parametrize("crossover_type", ["uniform", "one_point", "two_point", "blend"])
    def test_crossover_types_produce_valid_children(self, crossover_type, rng):
        """All crossover types produce two children with genes in [0, 1]."""
        parent1 = RewardWeightChromosome.from_array(np.array([0.1, 0.2, 0.3, 0.4, 0.5]))
        parent2 = RewardWeightChromosome.from_array(np.array([0.6, 0.7, 0.8, 0.9, 1.0]))

        child1, child2 = parent1.crossover(parent2, crossover_type=crossover_type, rng=rng)

        assert child1.genes.shape == (5,)
        assert child2.genes.shape == (5,)
        assert np.all(child1.genes >= 0.0) and np.all(child1.genes <= 1.0)
        assert np.all(child2.genes >= 0.0) and np.all(child2.genes <= 1.0)

    def test_crossover_unknown_type_raises(self, sample_chromosome, rng):
        """Unknown crossover type raises ValueError."""
        other = sample_chromosome.copy()
        with pytest.raises(ValueError, match="Unknown crossover type"):
            sample_chromosome.crossover(other, crossover_type="invalid", rng=rng)

    def test_crossover_mismatched_length_raises(self, rng):
        """Crossover between chromosomes with different gene counts raises ValueError."""
        configs_3 = [GeneConfig(f"g{i}", 0, 1) for i in range(3)]
        c1 = RewardWeightChromosome.random(gene_configs=configs_3, rng=rng)
        c2 = RewardWeightChromosome.random(rng=rng)  # default 5 genes
        with pytest.raises(ValueError, match="same number of genes"):
            c1.crossover(c2, rng=rng)


class TestSerialization:
    def test_to_dict_from_dict_round_trip(self, sample_chromosome):
        """to_dict/from_dict preserves genes and configs."""
        data = sample_chromosome.to_dict()
        restored = RewardWeightChromosome.from_dict(data)

        np.testing.assert_allclose(restored.genes, sample_chromosome.genes)
        assert len(restored.gene_configs) == len(sample_chromosome.gene_configs)
        for orig, rest in zip(sample_chromosome.gene_configs, restored.gene_configs):
            assert orig.name == rest.name
            assert orig.min_scaled == rest.min_scaled
            assert orig.max_scaled == rest.max_scaled

    def test_to_dict_from_dict_with_fitness(self):
        """Fitness is preserved through serialization round-trip."""
        c = RewardWeightChromosome.from_array(np.array([0.1, 0.2, 0.3, 0.4, 0.5]))
        c.fitness = (0.75,)
        data = c.to_dict()
        restored = RewardWeightChromosome.from_dict(data)
        assert restored.fitness == (0.75,)

    def test_to_dict_contains_scaled_weights(self, sample_chromosome):
        """to_dict includes a 'scaled_weights' field."""
        data = sample_chromosome.to_dict()
        assert "scaled_weights" in data
        assert set(data["scaled_weights"].keys()) == {cfg.name for cfg in DEFAULT_GENE_CONFIGS}


class TestEqualityAndHash:
    def test_equality_same_genes(self):
        """Chromosomes with identical genes are equal."""
        arr = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        c1 = RewardWeightChromosome.from_array(arr)
        c2 = RewardWeightChromosome.from_array(arr.copy())
        assert c1 == c2

    def test_inequality_different_genes(self):
        """Chromosomes with different genes are not equal."""
        c1 = RewardWeightChromosome.from_array(np.array([0.1, 0.2, 0.3, 0.4, 0.5]))
        c2 = RewardWeightChromosome.from_array(np.array([0.9, 0.8, 0.7, 0.6, 0.5]))
        assert c1 != c2

    def test_hash_equal_chromosomes(self):
        """Equal chromosomes have the same hash."""
        arr = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        c1 = RewardWeightChromosome.from_array(arr)
        c2 = RewardWeightChromosome.from_array(arr.copy())
        assert hash(c1) == hash(c2)

    def test_usable_in_set(self):
        """Chromosomes can be used in sets."""
        arr = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        c1 = RewardWeightChromosome.from_array(arr)
        c2 = RewardWeightChromosome.from_array(arr.copy())
        s = {c1, c2}
        assert len(s) == 1


class TestDistance:
    def test_self_distance_is_zero(self, sample_chromosome):
        """Distance from a chromosome to itself is 0."""
        assert sample_chromosome.distance(sample_chromosome) == pytest.approx(0.0)

    def test_distance_symmetry(self, rng):
        """Distance is symmetric: d(a, b) == d(b, a)."""
        a = RewardWeightChromosome.random(rng=rng)
        b = RewardWeightChromosome.random(rng=rng)
        assert a.distance(b) == pytest.approx(b.distance(a))

    def test_distance_positive_for_different(self):
        """Distance between different chromosomes is positive."""
        c1 = RewardWeightChromosome.from_array(np.zeros(5))
        c2 = RewardWeightChromosome.from_array(np.ones(5))
        assert c1.distance(c2) > 0.0


class TestChromosomeFactory:
    def test_create_population_size(self, chromosome_factory):
        """Factory creates a population with the requested size."""
        pop = chromosome_factory.create_population(15)
        assert len(pop) == 15

    def test_create_population_all_valid(self, chromosome_factory):
        """All chromosomes in a factory-created population have valid genes."""
        pop = chromosome_factory.create_population(10)
        for c in pop:
            assert c.genes.shape == (5,)
            assert np.all(c.genes >= 0.0)
            assert np.all(c.genes <= 1.0)

    def test_factory_from_weights(self, chromosome_factory):
        """create_from_weights correctly sets scaled values."""
        weights = {
            "curiosity_weight": 1.0,
            "exploration_bonus": 0.5,
            "skill_completion_bonus": 2.5,
            "death_penalty_scale": 5.0,
            "action_entropy_weight": 0.05,
        }
        c = chromosome_factory.create_from_weights(weights)
        scaled = c.get_scaled_weights()

        for name, expected in weights.items():
            assert scaled[name] == pytest.approx(expected, abs=1e-6)

    def test_factory_reproducibility(self):
        """Two factories with the same seed produce identical populations."""
        f1 = ChromosomeFactory(seed=99)
        f2 = ChromosomeFactory(seed=99)
        pop1 = f1.create_population(5)
        pop2 = f2.create_population(5)
        for c1, c2 in zip(pop1, pop2):
            np.testing.assert_array_equal(c1.genes, c2.genes)
