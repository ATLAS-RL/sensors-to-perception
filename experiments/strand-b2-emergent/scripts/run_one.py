"""Run a single (condition, seed) training job — intended for parallel dispatch.

Usage (dispatched per-seed by dispatch.py --commands-file):
    uv run python scripts/run_one.py \\
        --phase phase1 \\
        --condition learned_beta_1e-3 \\
        --mask-policy learned \\
        --mask-beta 1e-3 \\
        --seed 42 \\
        --total-timesteps 50000

The script writes `tmp/<phase>/<condition>/seed_<N>/results.json` (or the
campaign/seed-dir layout when ATLAS_CAMPAIGN_DIR is set) and, if enabled,
a WandB run. Resumable: skips if results.json already exists.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atlas_commons import (
    campaign_from_env,
    finalize_seed,
    finish_wandb_run,
    init_wandb_run,
)
from atlas_commons import seed_dir as make_seed_dir
from hydra import compose, initialize
from omegaconf import DictConfig, OmegaConf

from exp4.training.trainer import train_single_run


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-seed training entry point (exp-4)")
    p.add_argument("--phase", required=True, help="phase name (e.g., phase0, phase1, phase2)")
    p.add_argument("--condition", required=True, help="condition label (appears in paths)")
    p.add_argument(
        "--mask-policy", required=True, choices=["learned", "uniform", "onehot_center", "none"]
    )
    p.add_argument(
        "--mask-beta", type=float, default=None, help="Entropy penalty beta for mask_policy=learned"
    )
    p.add_argument("--mask-sigma-max", type=float, default=None)
    p.add_argument("--mask-pyramid-levels", type=int, default=None)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--total-timesteps", type=int, default=50000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--use-wandb", type=lambda s: s.lower() == "true", default=True)
    p.add_argument("--wandb-tags", default="")
    p.add_argument(
        "--output-dir", default=None, help="Override tmp/<phase>/<condition>/seed_<N> layout"
    )
    p.add_argument("--checkpoint-interval", type=int, default=10000)
    p.add_argument("--final-eval-episodes", type=int, default=50)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    with initialize(version_base=None, config_path="../configs"):
        cfg: DictConfig = compose(config_name="default")

    cfg.experiment.device = args.device
    cfg.training.total_timesteps = int(args.total_timesteps)

    # Decide output location: prefer campaign/seed-dir layout (via ATLAS_CAMPAIGN_DIR
    # or auto-created runs/ dir). Fall back to tmp/<phase>/<condition>/seed_<N>/.
    campaign = None
    if os.environ.get("ATLAS_CAMPAIGN_DIR") is not None:
        campaign = campaign_from_env(fallback_description=f"{args.phase}-{args.condition}")
    if campaign is not None:
        seed_path = make_seed_dir(campaign, args.condition, args.seed)
        result_path = seed_path / "results.json"
        output_dir = seed_path
    else:
        output_dir = Path(
            args.output_dir or f"tmp/{args.phase}/{args.condition}/seed_{args.seed:04d}"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        result_path = output_dir / "results.json"
        seed_path = None

    if result_path.exists():
        print(f"[run_one] cached result at {result_path}, skipping.")
        return

    wandb_run = init_wandb_run(
        project=cfg.logging.wandb_project,
        experiment_name=args.phase,
        method_or_condition=args.condition,
        seed=args.seed,
        config=OmegaConf.to_container(cfg, resolve=True),
        notes=f"{args.phase}/{args.condition}/seed_{args.seed}",
        extra_tags=(
            [args.phase, args.condition, args.mask_policy]
            + (args.wandb_tags.split(",") if args.wandb_tags else [])
        ),
        enabled=bool(args.use_wandb),
        output_dir=str(output_dir),
        seed_dir=seed_path,
    )

    print(
        f"[run_one] phase={args.phase} condition={args.condition} "
        f"seed={args.seed} mask_policy={args.mask_policy} beta={args.mask_beta} "
        f"device={args.device} steps={args.total_timesteps}"
    )

    t0 = time.time()
    result = train_single_run(
        cfg=cfg,
        seed=args.seed,
        mask_policy=args.mask_policy,
        mask_beta=args.mask_beta,
        mask_sigma_max=args.mask_sigma_max,
        mask_pyramid_levels=args.mask_pyramid_levels,
        device=args.device,
        use_dummy_env=False,
        checkpoint_interval=args.checkpoint_interval,
        checkpoint_eval_episodes=10,
        final_eval_episodes=args.final_eval_episodes,
        show_progress=False,
        wandb_run=wandb_run,
        total_timesteps=args.total_timesteps,
    )
    elapsed = time.time() - t0
    result["elapsed_seconds"] = float(elapsed)
    result["condition"] = args.condition
    result["phase"] = args.phase

    with open(result_path, "w") as f:
        json.dump(result, f, indent=2, default=str)

    if seed_path is not None:
        finalize_seed(
            seed_path,
            condition=args.condition,
            seed=args.seed,
            wandb_run=wandb_run,
            status="completed",
            final_metrics={
                "eval_success_rate": float(result["eval_success_rate"]),
                "eval_avg_reward": float(result["eval_avg_reward"]),
            },
        )
    else:
        finish_wandb_run(wandb_run)

    stats = result.get("final_mask_stats", {})
    print(
        f"[run_one] DONE phase={args.phase} condition={args.condition} seed={args.seed} "
        f"eval_success={result['eval_success_rate']:.2%} "
        f"eval_reward={result['eval_avg_reward']:.2f} "
        f"mask_ent={stats.get('entropy', 0.0):.3f} "
        f"mask_top1={stats.get('top1_mass', 0.0):.3f} "
        f"elapsed={elapsed:.0f}s"
    )


if __name__ == "__main__":
    main()
