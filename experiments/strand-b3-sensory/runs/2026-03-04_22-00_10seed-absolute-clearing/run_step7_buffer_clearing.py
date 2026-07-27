#!/usr/bin/env python3
"""Step 7: Buffer-Aware Sensory Curriculum.

The 10-seed expansion (Step 6) showed no significant difference between
absolute clearing and full perception — the 5-seed signal was noise.

Root cause: the replay buffer stores degraded observations permanently.
After sensory quality clears, the 20k-capacity buffer still holds thousands
of stale degraded-observation transitions that conflict with learning on
clear observations.

Fix: clear the replay buffer at the sensory transition point. Network weights
(rough policy) are preserved — only the buffer data is reset.

3 conditions x 3 seeds = 9 runs at 100k steps (~35 min).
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

from src.sensory.conditions import absolute_clearing, full_perception
from src.training.runner import ExperimentRunner
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)

TOTAL_TIMESTEPS = 100_000
SEEDS = [42, 123, 456]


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
        ("Abs Clear 2500", *absolute_clearing(2500, TOTAL_TIMESTEPS)),
        ("Abs Clear 2500 + Buffer Clear", *absolute_clearing(2500, TOTAL_TIMESTEPS),
         {"clear_buffer_at_step": 2500}),
    ]

    runner.run_experiment(
        conditions=conditions,
        seeds=SEEDS,
        experiment_name="step7_buffer_clearing",
    )


if __name__ == "__main__":
    main()
