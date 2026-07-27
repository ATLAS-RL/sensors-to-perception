"""Run a single (condition, seed) training job — intended for parallel dispatch.

Usage (dispatched per-seed by dispatch.py --commands-file):
    uv run python scripts/run_one.py \
        --phase phase1 \
        --condition learned \
        --seed 42 \
        --total-timesteps 50000

The script writes `tmp/<phase>/<condition>/seed_<N>/results.json` and, if
enabled, a WandB run. Resumable: skips if results.json already exists.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atlas_commons import finish_wandb_run, init_wandb_run
from hydra import compose, initialize
from omegaconf import DictConfig, OmegaConf

from exp3.sensory import FoveaHP
from exp3.training.trainer import train_single_run


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-seed training entry point")
    p.add_argument("--phase", required=True, help="phase name (e.g., phase1, phase0)")
    p.add_argument(
        "--condition", required=True, help="condition name (e.g., learned, fixed_center, random)"
    )
    p.add_argument("--seed", type=int, required=True)
    p.add_argument(
        "--gaze-policy", default=None, help="Gaze policy; defaults to --condition if not given"
    )
    p.add_argument("--total-timesteps", type=int, default=50000)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--output-dir", default=None, help="Override tmp/<phase>/<condition>/seed_<N> layout"
    )
    # Fovea HP overrides (for Phase 2 BO trials)
    p.add_argument("--fovea-radius", type=float, default=None)
    p.add_argument("--base-blur", type=float, default=None)
    p.add_argument("--peripheral-blur", type=float, default=None)
    p.add_argument("--gaze-loss-weight", type=float, default=None)
    p.add_argument("--gaze-entropy-beta", type=float, default=None)
    p.add_argument("--use-wandb", type=lambda s: s.lower() == "true", default=True)
    p.add_argument("--wandb-tags", default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    gaze_policy = args.gaze_policy or args.condition

    # Load Hydra config non-interactively
    with initialize(version_base=None, config_path="../configs"):
        cfg: DictConfig = compose(config_name="default")

    cfg.experiment.device = args.device
    cfg.training.total_timesteps = int(args.total_timesteps)

    # Apply fovea HP overrides
    fovea_cfg = dict(cfg.fovea)
    if args.fovea_radius is not None:
        fovea_cfg["fovea_radius"] = float(args.fovea_radius)
    if args.base_blur is not None:
        fovea_cfg["base_blur"] = float(args.base_blur)
    if args.peripheral_blur is not None:
        fovea_cfg["peripheral_blur"] = float(args.peripheral_blur)

    # Apply gaze-loss override
    if args.gaze_loss_weight is not None:
        cfg.agent.gaze.gaze_loss_weight = float(args.gaze_loss_weight)
    if args.gaze_entropy_beta is not None:
        cfg.agent.gaze.gaze_entropy_beta = float(args.gaze_entropy_beta)

    fovea_hp = FoveaHP(
        fovea_radius=float(fovea_cfg["fovea_radius"]),
        base_blur=float(fovea_cfg["base_blur"]),
        peripheral_blur=float(fovea_cfg["peripheral_blur"]),
        blur_falloff=float(fovea_cfg["blur_falloff"]),
        num_blur_levels=int(fovea_cfg["num_blur_levels"]),
    )

    # Output layout — runs/ is campaign-scoped; tmp/ is results-scoped.
    output_dir = Path(args.output_dir or f"tmp/{args.phase}/{args.condition}/seed_{args.seed:04d}")
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "results.json"

    # Resumability
    if result_path.exists():
        print(f"[run_one] cached result at {result_path}, skipping.")
        return

    # WandB
    wandb_run = init_wandb_run(
        project=cfg.logging.wandb_project,
        experiment_name=args.phase,
        method_or_condition=args.condition,
        seed=args.seed,
        config=OmegaConf.to_container(cfg, resolve=True),
        notes=f"{args.phase}/{args.condition}/seed_{args.seed}",
        extra_tags=[args.phase, args.condition, gaze_policy]
        + (args.wandb_tags.split(",") if args.wandb_tags else []),
        enabled=bool(args.use_wandb),
        output_dir=str(output_dir),
    )

    print(
        f"[run_one] phase={args.phase} condition={args.condition} "
        f"seed={args.seed} gaze_policy={gaze_policy} device={args.device} "
        f"steps={args.total_timesteps} fovea={fovea_hp}"
    )

    t0 = time.time()
    result = train_single_run(
        cfg=cfg,
        seed=args.seed,
        gaze_policy=gaze_policy,
        fovea_hp=fovea_hp,
        device=args.device,
        use_dummy_env=False,
        checkpoint_interval=10000,
        checkpoint_eval_episodes=10,
        final_eval_episodes=50,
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

    finish_wandb_run(wandb_run)
    print(
        f"[run_one] DONE phase={args.phase} condition={args.condition} "
        f"seed={args.seed} "
        f"eval_success={result['eval_success_rate']:.2%} "
        f"eval_reward={result['eval_avg_reward']:.2f} "
        f"elapsed={elapsed:.0f}s"
    )


if __name__ == "__main__":
    main()
