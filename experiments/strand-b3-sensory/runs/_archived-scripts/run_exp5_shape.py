#!/usr/bin/env python3
"""Experiment 5: Schedule Shape (5 conditions x 10 seeds = 50 runs).

Tests different mathematical forms for the schedule transition.
Note: This experiment requires modifying the SensorySchedule to support
different interpolation functions. For now, it varies sigmoid steepness
as a proxy for shape differences.
"""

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

from src.sensory.schedule import SensorySchedule
from src.training.runner import ExperimentRunner
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


SEEDS = [42, 123, 456, 789, 1337, 2024, 3141, 4242, 5678, 9999]


def _make_schedule(k: float) -> SensorySchedule:
    """Create bio-ordered early-clearing schedule with given steepness."""
    return SensorySchedule(
        blur_start_sigma=2.0, blur_end_sigma=0.0, blur_midpoint=0.13,
        resolution_start=48.0, resolution_end=63.0, resolution_midpoint=0.09,
        fov_start=0.7, fov_end=1.0, fov_midpoint=0.05,
        color_start_alpha=0.5, color_end_alpha=1.0, color_midpoint=0.17,
        sigmoid_k=k,
    )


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

    # Varying sigmoid steepness approximates different schedule shapes:
    # Low k (~3) ≈ linear-like gradual transition
    # Medium k (~10) ≈ standard sigmoid
    # High k (~30) ≈ step-like abrupt transition
    conditions = [
        ("Sigmoid k=10", _make_schedule(10.0), "linear"),
        ("Near-Linear k=3", _make_schedule(3.0), "linear"),
        ("Step-Like k=30", _make_schedule(30.0), "linear"),
        ("Gentle k=5", _make_schedule(5.0), "linear"),
        ("Sharp k=20", _make_schedule(20.0), "linear"),
    ]

    runner.run_experiment(
        conditions=conditions,
        seeds=SEEDS,
        experiment_name="exp5_schedule_shape",
    )


if __name__ == "__main__":
    main()
