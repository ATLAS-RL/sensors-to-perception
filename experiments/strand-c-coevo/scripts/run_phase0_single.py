"""Phase 0 single-run entry: one (method, seed) tuple per invocation.

Usage:
    # Mock smoke (no training, 5 sec on Mac):
    uv run python scripts/run_phase0_single.py \
        --method random_search --seed 42 --env mock --budget 8

    # Real Craftax smoke (worker-1, ~1 min on CUDA at budget=4):
    uv run python scripts/run_phase0_single.py \
        --method random_search --seed 42 --env craftax \
        --budget 4 --training-episodes 10 --eval-episodes 5 \
        --max-steps 500 --device cuda \
        --output-dir tmp/phase0 --wandb

    # Sanity-reproduction probe (extrinsic_only + full_perception, should match exp-1):
    uv run python scripts/run_phase0_single.py \
        --method extrinsic_only --seed 42 --env craftax \
        --training-episodes 100 --eval-episodes 80 --max-steps 500 \
        --device cuda --output-dir tmp/phase0-sanity --wandb

Resumable: skips if <output-dir>/<method>/seed_<NNNN>/results.json already exists.

Space: the joint 18-D reward × sensory space by default. Pass --space reward to
restrict to the 5-D reward space (useful for the sanity reproduction where we want
to match exp-1's behavior under fixed sensors).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from atlas_commons.runtime import finalize_seed, init_wandb_run, make_logged_eval_fn

METHODS = [
    "ga",
    "random_search",
    "bayesian_opt",
    "cma_es",
    "extrinsic_only",
    "uniform",
    "hand_tuned",
]


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _make_space(space_name: str):
    if space_name == "joint":
        from exp5.design_spaces.joint import JointDesignSpace

        return JointDesignSpace()
    if space_name == "reward":
        from exp5.design_spaces.reward_weights import RewardWeightSpace

        return RewardWeightSpace()
    if space_name == "sensory":
        from exp5.design_spaces.sensory_schedules import SensoryScheduleSpace

        return SensoryScheduleSpace()
    raise ValueError(f"unknown space: {space_name}")


def _make_evaluator(
    env_name: str,
    space,
    seed: int,
    training_episodes: int,
    eval_episodes: int,
    max_steps: int,
    device: str,
):
    if env_name == "mock":
        from exp5.evaluation.mock import MockEvaluator

        ev = MockEvaluator(dimensionality=space.dimensionality, seed=seed)
        return ev, ev.close
    if env_name == "craftax":
        from exp5.design_spaces.joint import JointDesignSpace

        if not isinstance(space, JointDesignSpace):
            raise ValueError(
                "craftax evaluator currently supports JointDesignSpace only; "
                "use --space joint (or fall back to --env mock for reward-only)."
            )

        from exp5.evaluation.joint import CoevolutionEvaluator

        ev = CoevolutionEvaluator(
            space=space,
            variant=os.environ.get("CRAFTAX_VARIANT", "classic"),
            training_episodes=training_episodes,
            eval_episodes=eval_episodes,
            max_steps_per_episode=max_steps,
            device=device,
            verbose=False,
        )
        return ev, ev.close
    raise ValueError(f"Unknown env: {env_name}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env", choices=["mock", "craftax"], default="mock")
    parser.add_argument("--space", choices=["joint", "reward", "sensory"], default="joint")
    parser.add_argument(
        "--budget",
        type=int,
        default=150,
        help="Total evaluations for search methods; ignored for fixed methods.",
    )
    parser.add_argument(
        "--training-episodes",
        type=int,
        default=100,
        help="Per-evaluation DQN training episodes (craftax only).",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=80,
        help="Per-evaluation DQN eval episodes (craftax only).",
    )
    parser.add_argument("--max-steps", type=int, default=500, help="Max env steps per episode.")
    parser.add_argument("--device", default=os.environ.get("DEVICE", "auto"))
    parser.add_argument("--output-dir", default="tmp/phase0")
    parser.add_argument("--force", action="store_true", help="Overwrite existing results.json")
    parser.add_argument("--wandb", action="store_true", help="Log this run to WandB.")
    parser.add_argument(
        "--wandb-project",
        default=os.environ.get("WANDB_PROJECT", "exp-5-reward-sensory-coevolution"),
    )
    parser.add_argument(
        "--wandb-tags", default="", help="Comma-separated WandB tags (e.g. 'phase0-smoke,worker-1')"
    )
    args = parser.parse_args()

    out_root = Path(args.output_dir)
    seed_dir = out_root / args.method / f"seed_{args.seed:04d}"
    result_path = seed_dir / "results.json"

    if result_path.exists() and not args.force:
        print(f"[skip] {result_path} already exists (use --force to overwrite)")
        return 0

    seed_dir.mkdir(parents=True, exist_ok=True)

    space = _make_space(args.space)
    eval_fn, teardown = _make_evaluator(
        args.env,
        space,
        args.seed,
        args.training_episodes,
        args.eval_episodes,
        args.max_steps,
        args.device,
    )

    print(
        f"[run] method={args.method} seed={args.seed} env={args.env} "
        f"space={args.space}(d={space.dimensionality}) budget={args.budget}"
    )
    started_at = datetime.now(timezone.utc).isoformat()

    tags = [t.strip() for t in args.wandb_tags.split(",") if t.strip()]
    wandb_run = init_wandb_run(
        project=args.wandb_project,
        experiment_name=args.space,
        method_or_condition=args.method,
        seed=args.seed,
        config=vars(args),
        extra_tags=tags,
        enabled=args.wandb,
        seed_dir=seed_dir,
    )

    def _eval_metrics(r):
        return {
            "fitness": float(r.compute_fitness()),
            "success_rate": float(r.success_rate),
        }

    eval_counter = [0]
    eval_fn = make_logged_eval_fn(
        eval_fn, wandb_run, eval_counter, extract=_eval_metrics, extra={"fidelity": "high"}
    )

    try:
        module = importlib.import_module(f"exp5.baselines.{args.method}")
        result = module.optimize(eval_fn, space, budget=args.budget, seed=args.seed)
    finally:
        if teardown:
            try:
                teardown()
            except Exception:
                pass

    ended_at = datetime.now(timezone.utc).isoformat()

    if wandb_run is not None:
        wandb_run.summary["best_fitness"] = float(result.best_fitness)
        wandb_run.summary["n_evaluations"] = int(result.n_evaluations)
        wandb_run.summary["wall_time_s"] = float(result.wall_time_s)
        wandb_run.summary["best_x"] = [float(v) for v in result.best_x]
        wandb_run.summary["dimensionality"] = int(result.dimensionality)

    finalize_seed(
        seed_dir,
        condition=args.method,
        seed=args.seed,
        wandb_run=wandb_run,
        status="completed",
        final_metrics={
            "best_fitness": float(result.best_fitness),
            "n_evaluations": int(result.n_evaluations),
            "wall_time_s": float(result.wall_time_s),
        },
    )

    payload = result.to_dict()
    payload["environment"] = args.env
    payload["space"] = args.space
    payload["started_at"] = started_at
    payload["ended_at"] = ended_at
    payload["hostname"] = socket.gethostname()
    payload["git_sha"] = _git_sha()
    payload["args"] = vars(args)

    result_path.write_text(json.dumps(payload, indent=2))
    print(
        f"[done] {args.method}/seed_{args.seed:04d}  fitness={result.best_fitness:.4f}  "
        f"evals={result.n_evaluations}  wall={result.wall_time_s:.1f}s  -> {result_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
