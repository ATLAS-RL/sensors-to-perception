#!/usr/bin/env python3
"""Distillation Step 1: Verify symbolic >> pixel gap (25k, 3 seeds).

2 conditions:
  1. pixel_baseline -- Standard DQN on 63x63 pixel obs
  2. symbolic_baseline -- DQN on 1345-dim symbolic obs (upper bound)

GO if: symbolic_baseline substantially outperforms pixel_baseline.
STOP if: No meaningful gap (the lever doesn't exist).
"""

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _parse_seed_args():
    """Parse --seed arg before Hydra consumes sys.argv."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--seed", type=int, default=None, help="Run a single seed (for parallel dispatch)")
    args, remaining = parser.parse_known_args()
    sys.argv = sys.argv[:1] + remaining
    return args


_SEED_ARGS = _parse_seed_args()

import hydra
from omegaconf import DictConfig, OmegaConf

from src.distillation.runner import DistillationExperimentRunner
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)

ALL_SEEDS = [42, 123, 456]
TOTAL_TIMESTEPS = 25_000

# Resolve output dir from project root so it works on both Mac and workers
# (workers have a tmp symlink → /mnt/mac/.../tmp which resolves correctly)
OUTPUT_DIR = str(PROJECT_ROOT / "tmp")


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    setup_logging()

    seeds = [_SEED_ARGS.seed] if _SEED_ARGS.seed is not None else ALL_SEEDS

    # Override training length for step 1
    cfg.training.total_timesteps = TOTAL_TIMESTEPS

    device = cfg.experiment.device
    logger.info("Step 1 config", device=device, timesteps=TOTAL_TIMESTEPS, seeds=seeds)

    # Load distillation-specific config
    distill_yaml = Path(__file__).parent.parent / "configs" / "experiment" / "distillation.yaml"
    distill_cfg = OmegaConf.to_container(
        OmegaConf.load(distill_yaml), resolve=True
    )["distillation"]

    runner = DistillationExperimentRunner(
        cfg=cfg,
        output_dir=OUTPUT_DIR,
        device=device,
        checkpoint_interval=5000,
        checkpoint_eval_episodes=30,
        final_eval_episodes=100,
        distill_cfg=distill_cfg,
    )

    conditions = [
        ("Pixel Baseline", "pixel_baseline"),
        ("Symbolic Baseline", "symbolic_baseline"),
    ]

    results = runner.run_experiment(
        conditions=conditions,
        seeds=seeds,
        experiment_name="distill_step1",
    )

    # Print summary table
    print("\n" + "=" * 60)
    print(f"STEP 1 RESULTS (seeds={seeds})")
    print("=" * 60)
    for cond in results["conditions"]:
        print(
            f"  {cond['condition']:25s}  "
            f"success={cond['eval_success_mean']:.1%} +/- {cond['eval_success_std']:.1%}  "
            f"reward={cond['eval_reward_mean']:.1f} +/- {cond['eval_reward_std']:.1f}"
        )
    print("=" * 60)


if __name__ == "__main__":
    main()
