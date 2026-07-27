#!/usr/bin/env python3
"""Clean Transition Step 2: Dimension & Timing Sweep (25k, 3 seeds).

Sweep degradation types and clearing times, all with full clean transition:
  - Degradation: blur-only, color-only, blur+color, all-dims-mild
  - Clearing times: 1000, 2500, 5000 steps
  - Plus Full Perception baseline

13 conditions x 3 seeds = 39 runs.

GO if: Any condition >= 8pp above Full Perception.
STOP if: No condition beats baseline.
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

SEEDS = [42, 123, 456]
TOTAL_TIMESTEPS = 25000
CLEARING_TIMES = [1000, 2500, 5000]


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    setup_logging()
    cfg.training.total_timesteps = TOTAL_TIMESTEPS
    device = cfg.experiment.device

    runner = ExperimentRunner(
        cfg=cfg,
        output_dir="tmp",
        device=device,
        checkpoint_interval=5000,
        checkpoint_eval_episodes=30,
        final_eval_episodes=100,
        use_ray=_RAY_ARGS.ray,
        num_gpus_per_task=_RAY_ARGS.gpus_per_task,
        ray_address=_RAY_ARGS.ray_address,
    )

    fp_sched, fp_mode = full_perception()
    conditions = [("Full Perception", fp_sched, fp_mode)]

    for clear_step in CLEARING_TIMES:
        clean_kwargs = {
            "clear_buffer_at_step": clear_step,
            "reset_rewards_at_step": clear_step,
        }

        # Blur-only
        s, m = blur_only_absolute(clear_step, TOTAL_TIMESTEPS, 1.5)
        conditions.append((f"Blur @{clear_step}", s, m, clean_kwargs))

        # Color-only
        s, m = color_only_absolute(clear_step, TOTAL_TIMESTEPS, 0.7)
        conditions.append((f"Color @{clear_step}", s, m, clean_kwargs))

        # Blur + Color
        s, m = blur_color_absolute(clear_step, TOTAL_TIMESTEPS, 1.5, 0.7)
        conditions.append((f"BlurColor @{clear_step}", s, m, clean_kwargs))

        # All dims mild
        s, m = absolute_clearing(clear_step, TOTAL_TIMESTEPS, "mild")
        conditions.append((f"AllMild @{clear_step}", s, m, clean_kwargs))

    runner.run_experiment(
        conditions=conditions,
        seeds=SEEDS,
        experiment_name="ct_step2_sweep",
    )


if __name__ == "__main__":
    main()
