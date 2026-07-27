"""Tests for baseline optimizers and fixed-weight configurations."""

import numpy as np
import pytest

from exp0.baselines.fixed_weights import get_fixed_chromosome, list_configs
from exp0.baselines.random_search import RandomSearchOptimizer
from exp0.ga.chromosome import RewardWeightChromosome
from exp0.ga.evolution import FitnessResult


def _simple_eval_fn(chromosome):
    """Simple evaluation that uses gene sum as proxy for all metrics."""
    gene_sum = float(np.sum(chromosome.genes)) / len(chromosome.genes)
    return FitnessResult(
        success_rate=gene_sum,
        efficiency=gene_sum,
        average_reward=gene_sum,
        episodes_completed=10,
        total_steps=1000,
    )


# ---------------------------------------------------------------------------
# Random search
# ---------------------------------------------------------------------------


class TestRandomSearch:
    def test_returns_correct_number_of_results(self):
        """Random search evaluates exactly n_evaluations chromosomes."""
        optimizer = RandomSearchOptimizer(n_evaluations=15, seed=42)
        result = optimizer.run(_simple_eval_fn)
        assert len(result.all_results) == 15
        assert result.n_evaluations == 15

    def test_best_fitness_is_max(self):
        """best_fitness equals the maximum fitness across all evaluations."""
        optimizer = RandomSearchOptimizer(n_evaluations=20, seed=42)
        result = optimizer.run(_simple_eval_fn)

        all_fitnesses = [r.compute_fitness() for _, r in result.all_results]
        assert result.best_fitness == pytest.approx(max(all_fitnesses))

    def test_best_chromosome_is_valid(self):
        """The best chromosome has genes in [0, 1]."""
        optimizer = RandomSearchOptimizer(n_evaluations=10, seed=42)
        result = optimizer.run(_simple_eval_fn)
        assert np.all(result.best_chromosome.genes >= 0.0)
        assert np.all(result.best_chromosome.genes <= 1.0)

    def test_progress_callback(self):
        """Progress callback is called n_evaluations times."""
        call_count = 0

        def callback(step, total, fitness):
            nonlocal call_count
            call_count += 1

        optimizer = RandomSearchOptimizer(n_evaluations=10, seed=42)
        optimizer.run(_simple_eval_fn, progress_callback=callback)
        assert call_count == 10


# ---------------------------------------------------------------------------
# Bayesian optimization
# ---------------------------------------------------------------------------


class TestBayesianOpt:
    def test_returns_n_trials_results(self):
        """Bayesian optimizer evaluates exactly n_trials chromosomes."""
        # Import here since optuna may produce log output
        from exp0.baselines.bayesian_opt import BayesianOptimizer

        optimizer = BayesianOptimizer(n_trials=10, seed=42)
        result = optimizer.run(_simple_eval_fn)
        assert len(result.all_results) == 10
        assert result.n_trials == 10

    def test_best_chromosome_valid(self):
        """Best chromosome from Bayesian optimization has genes in [0, 1]."""
        from exp0.baselines.bayesian_opt import BayesianOptimizer

        optimizer = BayesianOptimizer(n_trials=10, seed=42)
        result = optimizer.run(_simple_eval_fn)
        assert np.all(result.best_chromosome.genes >= 0.0)
        assert np.all(result.best_chromosome.genes <= 1.0)


# ---------------------------------------------------------------------------
# Fixed configs
# ---------------------------------------------------------------------------


class TestFixedConfigs:
    def test_all_configs_loadable(self):
        """Every named config in FIXED_CONFIGS can be loaded as a chromosome."""
        names = list_configs()
        assert len(names) == 6
        for name in names:
            c = get_fixed_chromosome(name)
            assert isinstance(c, RewardWeightChromosome)
            assert c.genes.shape == (5,)

    def test_hand_tuned_weights(self):
        """hand_tuned config has the documented scaled values."""
        c = get_fixed_chromosome("hand_tuned")
        weights = c.get_scaled_weights()
        assert weights["curiosity_weight"] == pytest.approx(1.0, abs=1e-6)
        assert weights["exploration_bonus"] == pytest.approx(0.5, abs=1e-6)
        assert weights["skill_completion_bonus"] == pytest.approx(2.0, abs=1e-6)
        assert weights["death_penalty_scale"] == pytest.approx(5.0, abs=1e-6)
        assert weights["action_entropy_weight"] == pytest.approx(0.05, abs=1e-6)

    def test_extrinsic_only_all_zero(self):
        """extrinsic_only config has all scaled weights at 0."""
        c = get_fixed_chromosome("extrinsic_only")
        weights = c.get_scaled_weights()
        for val in weights.values():
            assert val == pytest.approx(0.0, abs=1e-6)

    def test_unknown_config_raises(self):
        """Requesting an unknown config name raises KeyError."""
        with pytest.raises(KeyError, match="Unknown fixed config"):
            get_fixed_chromosome("nonexistent_config")

    def test_list_configs_contents(self):
        """list_configs returns all expected configuration names."""
        names = list_configs()
        expected = {
            "hand_tuned",
            "uniform",
            "extrinsic_only",
            "curiosity_dominant",
            "skill_dominant",
            "ga_evolved",
        }
        assert set(names) == expected
