#!/usr/bin/env python3
"""PLAN3 Thread A — Auxiliary Symbolic Prediction.

Adds an MSE auxiliary head that predicts 1345-dim symbolic obs from CNN
features. Tests whether this enriches the encoder enough to improve final
pixel-only policy quality.

A1 (this script's default): 5 conditions x 3 seeds x 25k steps = 15 runs.

Gate (see PLAN3.md):
  GO  -> any aux_wX > pixel_baseline by >= 5pp mean eval success.
  STOP -> no aux condition beats pixel by >= 5pp.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _parse_cli_args():
    """Parse --seed and --condition before Hydra consumes sys.argv."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Run a single seed (for parallel dispatch)",
    )
    parser.add_argument(
        "--condition",
        type=str,
        default=None,
        help="Run a single condition (for parallel dispatch)",
    )
    args, remaining = parser.parse_known_args()
    sys.argv = sys.argv[:1] + remaining
    return args


_CLI_ARGS = _parse_cli_args()

import hydra  # noqa: E402
from atlas_commons import campaign_from_env, get_logger, setup_logging  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

from exp2.distillation.runner import DistillationExperimentRunner  # noqa: E402

logger = get_logger(__name__)

ALL_SEEDS = [42, 123, 456]
TOTAL_TIMESTEPS = 25_000

# (campaign_condition_name, trainer_mode, extra_kwargs_for_distill_cfg)
ALL_CONDITIONS = [
    ("pixel_baseline", "pixel_baseline", {}),
    ("aux_w0.1", "auxiliary_prediction", {"aux_weight": 0.1}),
    ("aux_w0.5", "auxiliary_prediction", {"aux_weight": 0.5}),
    ("aux_w1.0", "auxiliary_prediction", {"aux_weight": 1.0}),
    ("aux_w2.0", "auxiliary_prediction", {"aux_weight": 2.0}),
]

OUTPUT_DIR = str(PROJECT_ROOT / "tmp")
CAMPAIGN_DESCRIPTION = "plan3-a1-aux-prediction"


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    setup_logging()

    cfg.training.total_timesteps = TOTAL_TIMESTEPS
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

    # Shared campaign directory. Resolved from $ATLAS_CAMPAIGN_DIR when the
    # dispatcher sets it, else auto-created from today's date + description.
    campaign = campaign_from_env(CAMPAIGN_DESCRIPTION)

    logger.info(
        "PLAN3 A1 config",
        campaign=str(campaign),
        device=device,
        timesteps=TOTAL_TIMESTEPS,
        seeds=seeds,
        conditions=[c[0] for c in conditions],
    )

    # Pull auxiliary-prediction defaults from the distillation experiment config.
    distill_yaml = PROJECT_ROOT / "configs" / "experiment" / "distillation.yaml"
    distill_cfg = OmegaConf.to_container(OmegaConf.load(distill_yaml), resolve=True)["distillation"]

    runner = DistillationExperimentRunner(
        cfg=cfg,
        output_dir=OUTPUT_DIR,
        device=device,
        checkpoint_interval=5000,
        checkpoint_eval_episodes=30,
        final_eval_episodes=100,
        distill_cfg=distill_cfg,
        campaign=campaign,
    )

    results = runner.run_experiment(
        conditions=conditions,
        seeds=seeds,
        experiment_name="plan3_a1",
    )

    # Print summary
    print("\n" + "=" * 72)
    print(f"PLAN3 A1 RESULTS (campaign={campaign.name}, seeds={seeds})")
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
