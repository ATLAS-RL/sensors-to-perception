#!/usr/bin/env python3
"""Smoke test with dummy env (no JAX required)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import hydra
from omegaconf import DictConfig

from src.sensory.conditions import early_clearing, full_perception
from src.training.runner import ExperimentRunner
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    setup_logging()
    # Override for quick test
    cfg.training.total_timesteps = 1000
    cfg.training.max_steps_per_episode = 50

    runner = ExperimentRunner(
        cfg=cfg,
        output_dir="tmp",
        device="cpu",
        use_dummy_env=True,
        checkpoint_interval=500,
        checkpoint_eval_episodes=5,
        final_eval_episodes=10,
    )

    conditions = [
        ("Full Perception", *full_perception()),
        ("Early Clearing", *early_clearing()),
    ]

    # Reformat: (name, schedule, mode) tuples
    condition_list = [(c[0], c[1], c[2]) for c in conditions]

    runner.run_experiment(
        conditions=condition_list,
        seeds=[42],
        experiment_name="quick_test",
    )

    logger.info("Smoke test passed")


if __name__ == "__main__":
    main()
