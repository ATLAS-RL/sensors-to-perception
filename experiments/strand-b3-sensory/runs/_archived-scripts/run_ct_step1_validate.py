#!/usr/bin/env python3
"""Clean Transition Step 1: Infrastructure Validation + Direction (25k, 3 seeds).

5 conditions isolating each intervention component:
  1. Full Perception (baseline)
  2. Mild No Reset (sensory curriculum only, no clean transition)
  3. Mild Buffer Only (clear buffer at transition)
  4. Mild Full Clean (clear buffer + reset rewards at transition)
  5. Blur Only Full Clean (single-dim variant with full clean)

GO if: Condition 4 or 5 beats Condition 2 by >= 5pp.
STOP if: No difference.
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

from src.sensory.conditions import absolute_clearing, blur_only_absolute, full_perception
from src.training.runner import ExperimentRunner
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)

SEEDS = [42, 123, 456]
TOTAL_TIMESTEPS = 25000
CLEARING_STEP = 2500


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
    mild_sched, mild_mode = absolute_clearing(CLEARING_STEP, TOTAL_TIMESTEPS, "mild")
    blur_sched, blur_mode = blur_only_absolute(CLEARING_STEP, TOTAL_TIMESTEPS, 1.5)

    conditions = [
        ("Full Perception", fp_sched, fp_mode),
        ("Mild No Reset", mild_sched, mild_mode),
        ("Mild Buffer Only", mild_sched, mild_mode, {
            "clear_buffer_at_step": CLEARING_STEP,
        }),
        ("Mild Full Clean", mild_sched, mild_mode, {
            "clear_buffer_at_step": CLEARING_STEP,
            "reset_rewards_at_step": CLEARING_STEP,
        }),
        ("Blur Only Full Clean", blur_sched, blur_mode, {
            "clear_buffer_at_step": CLEARING_STEP,
            "reset_rewards_at_step": CLEARING_STEP,
        }),
    ]

    runner.run_experiment(
        conditions=conditions,
        seeds=SEEDS,
        experiment_name="ct_step1_validate",
    )


if __name__ == "__main__":
    main()
