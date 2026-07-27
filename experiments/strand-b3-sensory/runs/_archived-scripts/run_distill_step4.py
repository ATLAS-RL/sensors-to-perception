#!/usr/bin/env python3
"""Distillation Step 4: Publication scale (100k, 10 seeds).

Full statistical analysis with all 5 conditions.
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

SEEDS = [42, 123, 456, 789, 1337, 2024, 3141, 4242, 5678, 9999]
TOTAL_TIMESTEPS = 100000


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
        ("Distill Q-Values", "distill_q_values"),
        ("Auxiliary Prediction", "auxiliary_prediction"),
        ("Progressive Withdrawal", "progressive_withdrawal"),
    ]

    runner.run_experiment(
        conditions=conditions,
        seeds=SEEDS,
        experiment_name="distill_step4",
    )


if __name__ == "__main__":
    main()
