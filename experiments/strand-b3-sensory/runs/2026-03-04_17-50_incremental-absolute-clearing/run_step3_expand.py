#!/usr/bin/env python3
"""Step 3: Expand Winners (25k steps, ~15 min).

Take the top 2 clearing times from Step 2 (Abs Clear 500, Abs Clear 1000),
expand to 5 seeds for statistical confidence.

3 conditions x 5 seeds = 15 runs (6 new, 9 cached from Step 2).

Gate criteria:
  GO:   Advantage confirmed with 5 seeds → scale to 50k (Step 4).
  STOP: Advantage disappears with more seeds → rethink.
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

TOTAL_TIMESTEPS = 25_000
SEEDS = [42, 123, 456, 789, 1337]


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
        ("Abs Clear 1000", *absolute_clearing(1000, TOTAL_TIMESTEPS)),
    ]

    runner.run_experiment(
        conditions=conditions,
        seeds=SEEDS,
        experiment_name="step2_quick_sweep",  # Reuse Step 2 dir for resumability
    )


if __name__ == "__main__":
    main()
