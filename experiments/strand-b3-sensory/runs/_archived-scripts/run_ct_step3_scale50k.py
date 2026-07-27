#!/usr/bin/env python3
"""Clean Transition Step 3: Scale to 50k (5 seeds).

Top 3 winners from Step 2 + Full Perception.
4 conditions x 5 seeds = 20 runs.

GO if: Winner >= 5pp above Full Perception (critical — previous experiments reversed here).

NOTE: Update the winner conditions below based on Step 2 results before running.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def _parse_ray_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--ray", action="store_true")
    parser.add_argument("--gpus-per-task", type=float, default=1.0)
    parser.add_argument("--ray-address", type=str, default="auto")
    args, remaining = parser.parse_known_args()
    sys.argv = sys.argv[:1] + remaining
    return args


_RAY_ARGS = _parse_ray_args()

import hydra
from omegaconf import DictConfig

from src.sensory.conditions import (
    absolute_clearing,
    blur_color_absolute,
    blur_only_absolute,
    color_only_absolute,
    full_perception,
)
from src.training.runner import ExperimentRunner
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)

SEEDS = [42, 123, 456, 789, 1337]
TOTAL_TIMESTEPS = 50000

# Top 3 winners from Step 2 (updated from actual results)
WINNERS = [
    ("BlurColor @5000", blur_color_absolute, {"clearing_step": 5000,
                                               "total_timesteps": TOTAL_TIMESTEPS,
                                               "blur_sigma": 1.5, "color_alpha": 0.7},
     {"clear_buffer_at_step": 5000, "reset_rewards_at_step": 5000}),
    ("Blur @2500", blur_only_absolute, {"clearing_step": 2500,
                                         "total_timesteps": TOTAL_TIMESTEPS,
                                         "blur_sigma": 1.5},
     {"clear_buffer_at_step": 2500, "reset_rewards_at_step": 2500}),
    ("Blur @5000", blur_only_absolute, {"clearing_step": 5000,
                                         "total_timesteps": TOTAL_TIMESTEPS,
                                         "blur_sigma": 1.5},
     {"clear_buffer_at_step": 5000, "reset_rewards_at_step": 5000}),
]


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    setup_logging()
    cfg.training.total_timesteps = TOTAL_TIMESTEPS
    device = cfg.experiment.device

    runner = ExperimentRunner(
        cfg=cfg,
        output_dir="tmp",
        device=device,
        checkpoint_interval=10000,
        checkpoint_eval_episodes=30,
        final_eval_episodes=100,
        use_ray=_RAY_ARGS.ray,
        num_gpus_per_task=_RAY_ARGS.gpus_per_task,
        ray_address=_RAY_ARGS.ray_address,
    )

    fp_sched, fp_mode = full_perception()
    conditions = [("Full Perception", fp_sched, fp_mode)]

    for name, cond_fn, cond_kwargs, clean_kwargs in WINNERS:
        s, m = cond_fn(**cond_kwargs)
        conditions.append((name, s, m, clean_kwargs))

    runner.run_experiment(
        conditions=conditions,
        seeds=SEEDS,
        experiment_name="ct_step3_scale50k",
    )


if __name__ == "__main__":
    main()
