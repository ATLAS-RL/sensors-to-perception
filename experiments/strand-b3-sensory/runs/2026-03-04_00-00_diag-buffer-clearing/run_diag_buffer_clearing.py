#!/usr/bin/env python3
"""Diagnostic: Does absolute clearing work at default buffer_size=20000?

Phase 2 showed +20pp at 50k steps with buffer_size=5000, but Phase 3 reversed
at 100k steps. This isolates the buffer confound by using default config
(buffer_size=20000) with multiple clearing points.

5 conditions x 5 seeds = 25 runs.

Gate criteria:
  GO:       Any clearing >= 3pp above Full Perception → expand to 10 seeds
  MARGINAL: Any clearing 1-3pp above → expand to 10 seeds + intensity variants
  STOP:     All within 1pp or below → report as negative result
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

from src.sensory.conditions import early_clearing, full_perception
from src.training.runner import ExperimentRunner
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


SEEDS = [42, 123, 456, 789, 1337]


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    setup_logging()
    device = cfg.experiment.device

    runner = ExperimentRunner(
        cfg=cfg,
        output_dir="tmp",
        device=device,
        checkpoint_interval=cfg.training.checkpoint_interval,
        checkpoint_eval_episodes=cfg.training.checkpoint_eval_episodes,
        final_eval_episodes=cfg.training.final_eval_episodes,
        use_ray=_RAY_ARGS.ray,
        num_gpus_per_task=_RAY_ARGS.gpus_per_task,
        num_cpus_per_task=_RAY_ARGS.cpus_per_task,
        ray_address=_RAY_ARGS.ray_address,
    )

    # Clearing points as fractions: abs_steps / total_timesteps (100k)
    conditions = [
        ("Full Perception", *full_perception()),
        ("Abs Clear 1000", *early_clearing(0.01)),    # 1k steps
        ("Abs Clear 2500", *early_clearing(0.025)),   # 2.5k steps
        ("Abs Clear 5000", *early_clearing(0.05)),    # 5k steps
        ("Abs Clear 10000", *early_clearing(0.10)),   # 10k steps
    ]

    runner.run_experiment(
        conditions=conditions,
        seeds=SEEDS,
        experiment_name="diag_buffer_clearing",
    )


if __name__ == "__main__":
    main()
