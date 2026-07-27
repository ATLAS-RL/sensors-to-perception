#!/usr/bin/env python3
"""Step 6: 10-Seed Expansion at 100k steps.

Expand Step 5 from 5 to 10 seeds for publication-quality statistical tests
(Wilcoxon, bootstrap CI, Cohen's d). Reuses the step5_scale_100k experiment
directory so the 5 existing seeds per condition are cached.

4 conditions x 10 seeds = 40 total (20 cached, 20 new).
"""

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

from src.sensory.conditions import (
    absolute_clearing,
    full_perception,
    inverse_development,
)
from src.training.runner import ExperimentRunner
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)

TOTAL_TIMESTEPS = 100_000
SEEDS = [42, 123, 456, 789, 1337, 2024, 3141, 4242, 5678, 9999]


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    setup_logging()

    with open_dict(cfg):
        cfg.training.total_timesteps = TOTAL_TIMESTEPS
        cfg.training.checkpoint_interval = max(TOTAL_TIMESTEPS // 10, 1000)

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
        ("Abs Clear 500", *absolute_clearing(500, TOTAL_TIMESTEPS)),
        ("Abs Clear 2500", *absolute_clearing(2500, TOTAL_TIMESTEPS)),
        ("Inverse Development", *inverse_development()),
    ]

    runner.run_experiment(
        conditions=conditions,
        seeds=SEEDS,
        experiment_name="step5_scale_100k",
    )


if __name__ == "__main__":
    main()
