#!/usr/bin/env python3
"""Distillation Step 1: Verify symbolic >> pixel gap (25k, 3 seeds).

2 conditions:
  1. pixel_baseline — Standard DQN on 63x63 pixel obs
  2. symbolic_baseline — DQN on 1345-dim symbolic obs (upper bound)

GO if: symbolic_baseline substantially outperforms pixel_baseline.
STOP if: No meaningful gap (the lever doesn't exist).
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
    parser.add_argument("--target-worker", type=str, default=None, help="Worker IP to pin tasks to")
    args, remaining = parser.parse_known_args()
    sys.argv = sys.argv[:1] + remaining
    return args


_RAY_ARGS = _parse_ray_args()

import hydra
from omegaconf import DictConfig, OmegaConf

from src.distillation.runner import DistillationExperimentRunner
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)

SEEDS = [42, 123, 456]
TOTAL_TIMESTEPS = 25000


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    setup_logging()
    cfg.training.total_timesteps = TOTAL_TIMESTEPS
    device = cfg.experiment.device

    distill_cfg = OmegaConf.to_container(
        OmegaConf.load(
            Path(__file__).parent.parent / "configs" / "experiment" / "distillation.yaml"
        ),
        resolve=True,
    )["distillation"]

    output_dir = "/Users/ivantha/workspace/atlas-rl/exp-2-progressive-sensory-development/tmp"

    runner = DistillationExperimentRunner(
        cfg=cfg,
        output_dir=output_dir,
        device=device,
        checkpoint_interval=5000,
        checkpoint_eval_episodes=30,
        final_eval_episodes=100,
        use_ray=_RAY_ARGS.ray,
        num_gpus_per_task=_RAY_ARGS.gpus_per_task,
        ray_address=_RAY_ARGS.ray_address,
        target_node_ip=_RAY_ARGS.target_worker,
        distill_cfg=distill_cfg,
    )

    conditions = [
        ("Pixel Baseline", "pixel_baseline"),
        ("Symbolic Baseline", "symbolic_baseline"),
    ]

    runner.run_experiment(
        conditions=conditions,
        seeds=SEEDS,
        experiment_name="distill_step1",
    )


if __name__ == "__main__":
    main()
