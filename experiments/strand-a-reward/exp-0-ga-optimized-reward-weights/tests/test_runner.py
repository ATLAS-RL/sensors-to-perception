"""Tests for the experiment runner (path formatting, save/load, resumability)."""

import json

import pytest

from exp0.training.runner import ExperimentRunner, SeedResult


def _make_seed_result(seed=42, method="test_method"):
    """Create a minimal SeedResult for testing."""
    return SeedResult(
        seed=seed,
        method=method,
        best_chromosome={
            "genes": [0.5, 0.5, 0.5, 0.5, 0.5],
            "gene_configs": [],
            "fitness": None,
            "scaled_weights": {},
        },
        best_fitness=0.75,
        best_fitness_result={
            "success_rate": 0.5,
            "efficiency": 0.8,
            "average_reward": 0.7,
            "episodes_completed": 10,
            "total_steps": 1000,
            "extra_metrics": {},
        },
        wall_time=12.5,
        n_evaluations=50,
        generation_stats=None,
        all_fitnesses=[0.5, 0.6, 0.7, 0.75],
    )


class TestSeedResultPath:
    def test_correct_path_format(self, tmp_path):
        """_seed_result_path builds output_dir/method/seed_XXXX/results.json."""
        runner = ExperimentRunner(output_dir=tmp_path, seeds=[42], verbose=False)
        path = runner._seed_result_path("ga", 42)
        assert path == tmp_path / "ga" / "seed_0042" / "results.json"

    def test_path_zero_padded(self, tmp_path):
        """Seed numbers are zero-padded to 4 digits."""
        runner = ExperimentRunner(output_dir=tmp_path, seeds=[7], verbose=False)
        path = runner._seed_result_path("random_search", 7)
        assert "seed_0007" in str(path)

    def test_large_seed_path(self, tmp_path):
        """Large seed numbers work correctly in path."""
        runner = ExperimentRunner(output_dir=tmp_path, seeds=[99999], verbose=False)
        path = runner._seed_result_path("ga", 99999)
        assert "seed_99999" in str(path)


class TestSaveLoadSeedResult:
    def test_round_trip(self, tmp_path):
        """Saving and loading a SeedResult preserves all fields."""
        runner = ExperimentRunner(output_dir=tmp_path, seeds=[42], verbose=False)
        original = _make_seed_result(seed=42, method="test")

        runner._save_seed_result("test", 42, original)
        loaded = runner._load_seed_result("test", 42)

        assert loaded is not None
        assert loaded.seed == original.seed
        assert loaded.method == original.method
        assert loaded.best_fitness == pytest.approx(original.best_fitness)
        assert loaded.wall_time == pytest.approx(original.wall_time)
        assert loaded.n_evaluations == original.n_evaluations
        assert loaded.all_fitnesses == original.all_fitnesses

    def test_load_nonexistent_returns_none(self, tmp_path):
        """Loading a result that does not exist returns None."""
        runner = ExperimentRunner(output_dir=tmp_path, seeds=[42], verbose=False)
        loaded = runner._load_seed_result("nonexistent", 42)
        assert loaded is None

    def test_save_creates_directories(self, tmp_path):
        """Saving creates intermediate directories as needed."""
        runner = ExperimentRunner(output_dir=tmp_path, verbose=False)
        result = _make_seed_result(seed=123, method="deep_method")
        runner._save_seed_result("deep_method", 123, result)
        path = runner._seed_result_path("deep_method", 123)
        assert path.exists()

    def test_saved_file_is_valid_json(self, tmp_path):
        """The saved file is valid JSON with expected top-level keys."""
        runner = ExperimentRunner(output_dir=tmp_path, verbose=False)
        result = _make_seed_result()
        runner._save_seed_result("test", 42, result)
        path = runner._seed_result_path("test", 42)
        with open(path) as f:
            data = json.load(f)
        assert "seed" in data
        assert "best_fitness" in data
        assert "method" in data


class TestResumability:
    def test_skips_existing_results(self, tmp_path):
        """When a result file exists, the runner skips re-evaluation."""
        runner = ExperimentRunner(output_dir=tmp_path, seeds=[42], verbose=False)

        # Pre-save a result
        result = _make_seed_result(seed=42, method="ga")
        runner._save_seed_result("ga", 42, result)

        # Loading should find the cached result
        cached = runner._load_seed_result("ga", 42)
        assert cached is not None
        assert cached.best_fitness == pytest.approx(0.75)

    def test_multiple_seeds_partial_resume(self, tmp_path):
        """Runner can detect which seeds have existing results."""
        runner = ExperimentRunner(output_dir=tmp_path, seeds=[42, 123, 456], verbose=False)

        # Only save result for seed 123
        result = _make_seed_result(seed=123, method="ga")
        runner._save_seed_result("ga", 123, result)

        # Seed 42 and 456 should not have cached results
        assert runner._load_seed_result("ga", 42) is None
        assert runner._load_seed_result("ga", 123) is not None
        assert runner._load_seed_result("ga", 456) is None
