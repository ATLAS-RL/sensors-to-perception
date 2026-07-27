"""Evaluate a single fixed x on the joint design space — Phase 3 factorial slice.

Unlike run_phase0_single.py which sweeps via an optimizer, this runs exactly one
training+evaluation of a pre-specified x vector and writes a results.json. Used
by scripts/run_phase3_factorial.py to evaluate factorial cells (top-k × sensor
regimes × reward regimes).

Usage:
    uv run python scripts/run_fixed_x.py \
        --x-json tmp/phase3-factorial/top1_full_perception.json \
        --seed 42 --device cuda \
        --training-episodes 100 --eval-episodes 80 --max-steps 500 \
        --output-dir tmp/phase3-factorial --wandb --wandb-tags phase3,factorial

The input --x-json file must contain:
    {"best_x": [18 floats], "label": "top1_full_perception",
     "source_config_idx": 1, "source_method": "cma_es",
     "variant_axis": "sensor", "variant_name": "full_perception"}

Results are written to <output-dir>/<label>/seed_<NNNN>/results.json, resumable.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from atlas_commons.runtime import finalize_seed, init_wandb_run


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--x-json", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--training-episodes", type=int, default=100)
    parser.add_argument("--eval-episodes", type=int, default=80)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cuda"))
    parser.add_argument("--output-dir", type=Path, default=Path("tmp/phase3-factorial"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument(
        "--wandb-project",
        default=os.environ.get("WANDB_PROJECT", "exp-5-reward-sensory-coevolution"),
    )
    parser.add_argument("--wandb-tags", default="")
    args = parser.parse_args()

    payload = json.loads(args.x_json.read_text())
    label = payload["label"]
    best_x = payload["best_x"]
    if len(best_x) != 18:
        raise ValueError(f"Expected 18-D best_x, got {len(best_x)}-D in {args.x_json}")

    import numpy as np

    x_arr = np.asarray(best_x, dtype=float)

    out_dir = args.output_dir / label / f"seed_{args.seed:04d}"
    result_path = out_dir / "results.json"
    if result_path.exists() and not args.force:
        print(f"[skip] {result_path} already exists")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)

    # Seed everything (mirrors reevaluate_single.py).
    import torch

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    from exp5.design_spaces.joint import JointDesignSpace
    from exp5.evaluation.joint import CoevolutionEvaluator

    space = JointDesignSpace()
    evaluator = CoevolutionEvaluator(
        space=space,
        variant=os.environ.get("CRAFTAX_VARIANT", "classic"),
        training_episodes=args.training_episodes,
        eval_episodes=args.eval_episodes,
        max_steps_per_episode=args.max_steps,
        device=args.device,
        verbose=False,
    )

    started_at = datetime.now(timezone.utc).isoformat()

    tags = [t.strip() for t in args.wandb_tags.split(",") if t.strip()]
    wandb_run = init_wandb_run(
        project=args.wandb_project,
        experiment_name="phase3",
        method_or_condition=label,
        seed=args.seed,
        config={**vars(args), **payload},
        extra_tags=tags + [label],
        enabled=args.wandb,
        seed_dir=out_dir,
    )

    try:
        import time

        t0 = time.monotonic()
        result = evaluator(x_arr)
        wall = time.monotonic() - t0
    finally:
        try:
            evaluator.close()
        except Exception:
            pass

    fitness = float(result.compute_fitness())
    ended_at = datetime.now(timezone.utc).isoformat()

    out = {
        "label": label,
        "variant_axis": payload.get("variant_axis"),
        "variant_name": payload.get("variant_name"),
        "source_config_idx": payload.get("source_config_idx"),
        "source_method": payload.get("source_method"),
        "seed": args.seed,
        "best_x": [float(v) for v in x_arr],
        "dimensionality": 18,
        "best_fitness": fitness,
        "best_fitness_result": {
            "success_rate": float(result.success_rate),
            "efficiency": float(result.efficiency),
            "average_reward": float(result.average_reward),
            "episodes_completed": int(result.episodes_completed),
            "total_steps": int(result.total_steps),
            "extra_metrics": dict(result.extra_metrics),
        },
        "wall_time_s": wall,
        "started_at": started_at,
        "ended_at": ended_at,
        "hostname": socket.gethostname(),
        "git_sha": _git_sha(),
        "args": vars(args),
    }

    def _json_default(o):
        try:
            return float(o)
        except (TypeError, ValueError):
            return str(o)

    result_path.write_text(json.dumps(out, indent=2, default=_json_default))

    if wandb_run is not None:
        wandb_run.summary["best_fitness"] = fitness
        wandb_run.summary["success_rate"] = float(result.success_rate)
        wandb_run.summary["efficiency"] = float(result.efficiency)
        wandb_run.summary["wall_time_s"] = wall

    finalize_seed(
        out_dir,
        condition=label,
        seed=args.seed,
        wandb_run=wandb_run,
        status="completed",
        final_metrics={
            "best_fitness": fitness,
            "success_rate": float(result.success_rate),
            "efficiency": float(result.efficiency),
            "wall_time_s": wall,
        },
    )

    print(f"[done] {label}/seed_{args.seed:04d}  fitness={fitness:.4f}  wall={wall:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
