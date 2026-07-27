#!/usr/bin/env python3
"""Experiment 6: Training Length Scaling (3 conditions x 5 budgets x 10 seeds = 150 runs)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import hydra
from omegaconf import DictConfig, open_dict


def _parse_ray_args():
    """Extract Ray arguments before Hydra consumes sys.argv."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--ray", action="store_true")
    parser.add_argument("--gpus-per-task", type=float, default=1.0)
    parser.add_argument("--cpus-per-task", type=int, default=2)
    parser.add_argument("--ray-address", type=str, default="auto")
    args, remaining = parser.parse_known_args()
    sys.argv = sys.argv[:1] + remaining
    return args


_RAY_ARGS = _parse_ray_args()

from src.sensory.conditions import early_clearing, full_perception, late_clearing
from src.training.runner import ExperimentRunner
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


SEEDS = [42, 123, 456, 789, 1337, 2024, 3141, 4242, 5678, 9999]
BUDGETS = [25000, 50000, 100000, 200000, 500000]


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    setup_logging()
    for budget in BUDGETS:
        with open_dict(cfg):
            cfg.training.total_timesteps = budget
            cfg.training.checkpoint_interval = max(budget // 10, 1000)

        runner = ExperimentRunner(
            cfg=cfg,
            output_dir="tmp",
            device=cfg.experiment.device,
            checkpoint_interval=cfg.training.checkpoint_interval,
            checkpoint_eval_episodes=cfg.training.checkpoint_eval_episodes,
            final_eval_episodes=cfg.training.final_eval_episodes,
            use_ray=_RAY_ARGS.ray,
            num_gpus_per_task=_RAY_ARGS.gpus_per_task,
            num_cpus_per_task=_RAY_ARGS.cpus_per_task,
            ray_address=_RAY_ARGS.ray_address,
        )

        conditions = [
            ("Full Perception", *full_perception()),
            ("Early Clearing", *early_clearing(0.20)),
            ("Late Clearing", *late_clearing(0.80)),
        ]

        runner.run_experiment(
            conditions=conditions,
            seeds=SEEDS,
            experiment_name=f"exp6_scaling_{budget // 1000}k",
        )


if __name__ == "__main__":
    main()
