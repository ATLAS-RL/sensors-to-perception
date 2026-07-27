#!/usr/bin/env python3
"""PLAN4 A1 — Progressive sensory curriculum (hedged).

After Plan 3 (auxiliary symbolic prediction) produced a null at pooled n=14,
Plan 4 tests two genuinely different mechanisms for a sensory curriculum on
Craftax, both on the same pixel-only evaluation protocol:

  1. progwd_abs10k — `ProgressiveWithdrawalNetwork` with a linear withdrawal
     of symbolic input that completes at step 10k (absolute schedule).
  2. pixcur_abs10k — pixel resolution curriculum with absolute schedule.
     Start 16x16, linear increase to 63x63 by step 10k.

A1 (n=5): 3 conditions × 5 seeds = 15 runs on worker-0 (CPU).

Gate (see PLAN4.md):
  GO  -> best treatment beats pixel by >= 5pp AND d_z > 0.3
         AND Wilson 95% CI on Δ-sign excludes 0.
  STOP -> both treatments null. Write up three-null thesis chapter.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _parse_cli_args():
    """Parse --seed, --condition, and smoke-test overrides before Hydra."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--condition", type=str, default=None)
    # Smoke-test knobs. Production A1 leaves these at their defaults.
    parser.add_argument("--timesteps", type=int, default=25_000)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--final-eval-episodes", type=int, default=100)
    args, remaining = parser.parse_known_args()
    sys.argv = sys.argv[:1] + remaining
    return args


_CLI_ARGS = _parse_cli_args()

import hydra  # noqa: E402
from atlas_commons import campaign_from_env, get_logger, setup_logging  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

from exp2.distillation.runner import DistillationExperimentRunner  # noqa: E402

logger = get_logger(__name__)

ALL_SEEDS = [10001, 10002, 10003, 10004, 10005]

# (campaign_condition_name, trainer_mode, extra_kwargs_for_distill_cfg)
ALL_CONDITIONS = [
    ("pixel_baseline", "pixel_baseline", {}),
    (
        "progwd_abs10k",
        "progressive_withdrawal",
        {
            "withdrawal_schedule": "linear",
            "withdrawal_horizon_steps": 10_000,
        },
    ),
    (
        "pixcur_abs10k",
        "pixel_resolution_curriculum",
        {
            "resolution_schedule": "linear",
            "resolution_start_px": 16,
            "resolution_end_px": 63,
            "resolution_horizon_steps": 10_000,
        },
    ),
]

OUTPUT_DIR = str(PROJECT_ROOT / "tmp")
CAMPAIGN_DESCRIPTION = "plan4-a1"


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    setup_logging()

    cfg.training.total_timesteps = _CLI_ARGS.timesteps
    cfg.training.max_steps_per_episode = _CLI_ARGS.max_steps
    device = cfg.experiment.device

    seeds = [_CLI_ARGS.seed] if _CLI_ARGS.seed is not None else ALL_SEEDS

    if _CLI_ARGS.condition is not None:
        conditions = [c for c in ALL_CONDITIONS if c[0] == _CLI_ARGS.condition]
        if not conditions:
            raise SystemExit(
                f"Unknown condition '{_CLI_ARGS.condition}'. "
                f"Expected one of: {[c[0] for c in ALL_CONDITIONS]}"
            )
    else:
        conditions = ALL_CONDITIONS

    campaign = campaign_from_env(CAMPAIGN_DESCRIPTION)

    logger.info(
        "PLAN4 A1 config",
        campaign=str(campaign),
        device=device,
        timesteps=_CLI_ARGS.timesteps,
        max_steps=_CLI_ARGS.max_steps,
        final_eval_eps=_CLI_ARGS.final_eval_episodes,
        seeds=seeds,
        conditions=[c[0] for c in conditions],
    )

    distill_yaml = PROJECT_ROOT / "configs" / "experiment" / "distillation.yaml"
    distill_cfg = OmegaConf.to_container(OmegaConf.load(distill_yaml), resolve=True)["distillation"]

    runner = DistillationExperimentRunner(
        cfg=cfg,
        output_dir=OUTPUT_DIR,
        device=device,
        checkpoint_interval=5000,
        checkpoint_eval_episodes=30,
        final_eval_episodes=_CLI_ARGS.final_eval_episodes,
        distill_cfg=distill_cfg,
        campaign=campaign,
    )

    results = runner.run_experiment(
        conditions=conditions,
        seeds=seeds,
        experiment_name="plan4_a1",
    )

    print("\n" + "=" * 72)
    print(f"PLAN4 A1 RESULTS (campaign={campaign.name}, seeds={seeds})")
    print("=" * 72)
    for cond in results["conditions"]:
        print(
            f"  {cond['condition']:20s}  "
            f"success={cond['eval_success_mean']:.1%} +/- {cond['eval_success_std']:.1%}  "
            f"reward={cond['eval_reward_mean']:.1f} +/- {cond['eval_reward_std']:.1f}"
        )
    print("=" * 72)


if __name__ == "__main__":
    main()
