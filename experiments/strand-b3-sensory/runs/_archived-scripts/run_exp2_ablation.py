#!/usr/bin/env python3
"""Experiment 2: Single-Dimension Ablation (4 conditions x 10 seeds = 40 runs)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import hydra
from omegaconf import DictConfig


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

from src.sensory.conditions import blur_only, color_only, fov_only, resolution_only
from src.training.runner import ExperimentRunner
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


SEEDS = [42, 123, 456, 789, 1337, 2024, 3141, 4242, 5678, 9999]


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    setup_logging()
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
        ("Blur Only", *blur_only(0.20)),
        ("Resolution Only", *resolution_only(0.20)),
        ("FOV Only", *fov_only(0.20)),
        ("Color Only", *color_only(0.20)),
    ]

    runner.run_experiment(
        conditions=conditions,
        seeds=SEEDS,
        experiment_name="exp2_dimension_ablation",
    )


if __name__ == "__main__":
    main()
