"""Tests for experiment runner (using dummy env)."""

import tempfile

import pytest
from omegaconf import OmegaConf

from exp2.sensory.conditions import full_perception
from exp2.training.runner import ExperimentRunner


@pytest.fixture
def test_cfg():
    """Minimal test configuration."""
    return OmegaConf.create(
        {
            "agent": {
                "network": {
                    "encoder": {
                        "input_channels": 3,
                        "input_height": 63,
                        "input_width": 63,
                        "feature_dim": 64,
                    },
                    "q_network": {
                        "hidden_dims": [64],
                        "dueling": True,
                        "noisy": False,
                    },
                },
                "learning": {
                    "learning_rate": 3e-4,
                    "gamma": 0.99,
                    "batch_size": 16,
                    "buffer_size": 500,
                    "learning_starts": 50,
                    "train_frequency": 4,
                },
                "target": {"update_frequency": 100, "tau": 1.0},
                "exploration": {
                    "epsilon_start": 1.0,
                    "epsilon_end": 0.05,
                    "epsilon_decay_steps": 200,
                },
                "double_dqn": True,
            },
            "reward": {
                "curiosity": {"enabled": False},
                "exploration": {"enabled": False},
                "skill_completion": {
                    "enabled": True,
                    "tracked_items": ["collect_wood"],
                    "bonus_per_item": 1.0,
                    "diminishing_returns": False,
                    "diminishing_factor": 0.5,
                },
                "death_penalty": {"enabled": True, "base_penalty": -1.0, "scale_by_progress": True},
                "action_entropy": {"enabled": False},
                "normalization": {"enabled": False, "clip_range": [-10, 10]},
            },
            "task": {
                "craftax": {
                    "variant": "classic",
                    "image_size": None,
                    "max_episode_steps": 50,
                },
            },
            "training": {
                "total_timesteps": 200,
                "max_steps_per_episode": 50,
                "checkpoint_interval": 100,
                "checkpoint_eval_episodes": 3,
                "final_eval_episodes": 5,
            },
            "experiment": {"device": "cpu"},
        }
    )


class TestExperimentRunner:
    def test_single_condition_run(self, test_cfg):
        """Run a single condition with dummy env."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = ExperimentRunner(
                cfg=test_cfg,
                output_dir=tmpdir,
                device="cpu",
                use_dummy_env=True,
                checkpoint_interval=100,
                checkpoint_eval_episodes=3,
                final_eval_episodes=5,
            )

            schedule, mode = full_perception()
            result = runner.run_condition(
                name="Test Full",
                schedule=schedule,
                progress_mode=mode,
                seeds=[42],
                experiment_name="test",
            )

            assert "condition" in result
            assert "eval_success_mean" in result
            assert "seed_results" in result
            assert len(result["seed_results"]) == 1

    def test_resumability(self, test_cfg):
        """Runner should skip seeds with existing results."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = ExperimentRunner(
                cfg=test_cfg,
                output_dir=tmpdir,
                device="cpu",
                use_dummy_env=True,
                checkpoint_interval=100,
                checkpoint_eval_episodes=3,
                final_eval_episodes=5,
            )

            schedule, mode = full_perception()

            # First run
            result1 = runner.run_condition(
                name="Test",
                schedule=schedule,
                progress_mode=mode,
                seeds=[42],
                experiment_name="resume_test",
            )

            # Second run should load from cache
            result2 = runner.run_condition(
                name="Test",
                schedule=schedule,
                progress_mode=mode,
                seeds=[42],
                experiment_name="resume_test",
            )

            assert result1["eval_success_mean"] == result2["eval_success_mean"]
