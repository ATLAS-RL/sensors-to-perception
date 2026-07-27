#!/usr/bin/env python3
"""Train a single (condition, seed) CFS experiment.

Entry point dispatched via odysseus for every Phase 0 / 1 / 2 / 3 task.
Resumable: skips if results.json already exists.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--condition", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output-dir", required=True, help="Seed directory.")
    p.add_argument("--total-timesteps", type=int, default=25000)
    p.add_argument("--learning-starts", type=int, default=1000)
    p.add_argument("--checkpoint-interval", type=int, default=5000)
    p.add_argument("--final-eval-episodes", type=int, default=30)
    p.add_argument("--max-episode-steps", type=int, default=500)
    p.add_argument("--device", default="cuda")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb-project", default="exp-6-cortical-frequency-scaffolding")
    p.add_argument("--wandb-entity", default=None)
    p.add_argument(
        "--schedule-overrides",
        default="",
        help=(
            "Comma-separated key=value pairs, overriding CFSSchedule fields. "
            "Numeric or string. e.g. k=8.0,midpoint=0.3"
        ),
    )
    return p.parse_args()


def _parse_overrides(s: str) -> dict:
    if not s:
        return {}
    out: dict = {}
    for chunk in s.split(","):
        if not chunk.strip():
            continue
        if "=" not in chunk:
            raise ValueError(f"Override '{chunk}' must be key=value")
        k, v = chunk.split("=", 1)
        k = k.strip()
        v = v.strip()
        try:
            out[k] = float(v) if "." in v or "e" in v.lower() else int(v)
        except ValueError:
            out[k] = v
    return out


def main() -> int:
    args = _parse()
    overrides = _parse_overrides(args.schedule_overrides)

    # Guard early: if results already exist, no-op fast.
    out_dir = Path(args.output_dir)
    results_file = out_dir / "results.json"
    if results_file.exists():
        print(f"[run_one] Skipping {args.condition}/{args.seed}: results exist.", flush=True)
        return 0

    from exp6.training.trainer import TrainingConfig, train_one

    cfg = TrainingConfig(
        total_timesteps=args.total_timesteps,
        learning_starts=args.learning_starts,
        checkpoint_interval=args.checkpoint_interval,
        final_eval_episodes=args.final_eval_episodes,
        max_episode_steps=args.max_episode_steps,
        device=args.device,
        wandb_enabled=args.wandb,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
    )

    results = train_one(
        condition=args.condition,
        seed=args.seed,
        output_dir=out_dir,
        cfg=cfg,
        schedule_overrides=overrides,
    )
    print(
        json.dumps(
            {
                "condition": args.condition,
                "seed": args.seed,
                "eval_success_rate": results.get("eval_success_rate"),
                "eval_fitness": results.get("eval_fitness"),
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
