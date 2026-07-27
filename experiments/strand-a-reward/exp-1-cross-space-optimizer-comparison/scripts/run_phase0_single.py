"""Phase 0 single-run entry: one (method, seed) tuple per invocation.

Usage:
    uv run python scripts/run_phase0_single.py \
        --method ga --seed 42 --env mock --budget 8

    uv run python scripts/run_phase0_single.py \
        --method bayesian_opt --seed 42 --env craftax \
        --budget 12 --training-episodes 5 --eval-episodes 3 \
        --output-dir tmp/phase0-smoke

Resumable: skips if <output-dir>/<method>/seed_<NNNN>/results.json already exists.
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
    "hyperband_tpe",
    "bohb",
    "cma_es",
    "extrinsic_only",
    "uniform",
    "hand_tuned",
]

SPACES = ["reward_weights", "sensory_schedules"]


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
    if space_name == "reward_weights":
        from exp1.design_spaces.reward_weights import RewardWeightSpace

        return RewardWeightSpace()
    if space_name == "sensory_schedules":
        from exp1.design_spaces.sensory_schedules import SensoryScheduleSpace

        return SensoryScheduleSpace()
    raise ValueError(f"Unknown space: {space_name}")


def _make_evaluator(
    env_name: str,
    space_name: str,
    seed: int,
    training_episodes: int,
    eval_episodes: int,
    max_steps: int,
    device: str,
    dimensionality: int,
):
    if env_name == "mock":
        from exp1.evaluation.mock import MockEvaluator

        ev = MockEvaluator(seed=seed, dimensionality=dimensionality)
        return ev, None
    if env_name == "craftax":
        # Audit F0: pass the documented DQN defaults explicitly so the evaluator
        # no longer runs on implicit DQNConfig() dataclass defaults. No-op on the
        # effective values (see tests/test_agent_config_noop.py).
        from exp1.utils.agent_config import load_agent_config

        agent_config = load_agent_config()
        if space_name == "reward_weights":
            from exp1.evaluation.craftax import CraftaxEvaluator

            ev = CraftaxEvaluator(
                variant=os.environ.get("CRAFTAX_VARIANT", "classic"),
                agent_config=agent_config,
                training_episodes=training_episodes,
                eval_episodes=eval_episodes,
                max_steps_per_episode=max_steps,
                device=device,
                verbose=False,
            )
            return ev, ev.close
        if space_name == "sensory_schedules":
            from exp1.evaluation.sensory import SensoryScheduleEvaluator

            ev = SensoryScheduleEvaluator(
                variant=os.environ.get("CRAFTAX_VARIANT", "classic"),
                agent_config=agent_config,
                training_episodes=training_episodes,
                eval_episodes=eval_episodes,
                max_steps_per_episode=max_steps,
                device=device,
                verbose=False,
            )
            return ev, ev.close
        raise ValueError(f"Unknown space for craftax env: {space_name}")
    raise ValueError(f"Unknown env: {env_name}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env", choices=["mock", "craftax"], default="mock")
    parser.add_argument(
        "--space",
        choices=SPACES,
        default="reward_weights",
        help="Design space: reward_weights (Phase 1, 5-D) or " "sensory_schedules (Phase 2, 13-D).",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=12,
        help="Total evaluations for search methods; ignored for fixed methods.",
    )
    parser.add_argument(
        "--training-episodes",
        type=int,
        default=5,
        help="Per-evaluation DQN training episodes (craftax only).",
    )
    parser.add_argument(
        "--training-episodes-low",
        type=int,
        default=None,
        help="Stage-1 low-fidelity training episodes for multi-fidelity methods "
        "(hyperband_tpe, bohb); if unset, both run single-stage at full fidelity.",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=3,
        help="Per-evaluation DQN eval episodes (craftax only).",
    )
    parser.add_argument("--max-steps", type=int, default=200, help="Max env steps per episode.")
    parser.add_argument("--device", default=os.environ.get("DEVICE", "auto"))
    parser.add_argument("--output-dir", default="tmp/phase0")
    parser.add_argument("--force", action="store_true", help="Overwrite existing results.json")
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Log this run to WandB. Project defaults to exp1, tags include the campaign tag.",
    )
    parser.add_argument(
        "--wandb-project",
        default=os.environ.get("WANDB_PROJECT", "exp-1-cross-space-optimizer-comparison"),
    )
    parser.add_argument(
        "--wandb-tags", default="", help="Comma-separated WandB tags (e.g. 'phase0-repro,worker-1')"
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
        args.space,
        args.seed,
        args.training_episodes,
        args.eval_episodes,
        args.max_steps,
        args.device,
        dimensionality=space.dimensionality,
    )
    eval_fn_low = None
    teardown_low = None
    if args.training_episodes_low is not None:
        eval_fn_low, teardown_low = _make_evaluator(
            args.env,
            args.space,
            args.seed,
            args.training_episodes_low,
            args.eval_episodes,
            args.max_steps,
            args.device,
            dimensionality=space.dimensionality,
        )

    print(
        f"[run] method={args.method} space={args.space} seed={args.seed} "
        f"env={args.env} budget={args.budget}"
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
    if eval_fn_low is not None:
        eval_fn_low = make_logged_eval_fn(
            eval_fn_low, wandb_run, eval_counter, extract=_eval_metrics, extra={"fidelity": "low"}
        )

    try:
        module = importlib.import_module(f"exp1.baselines.{args.method}")
        kwargs = {}
        if args.method in ("hyperband_tpe", "bohb") and eval_fn_low is not None:
            kwargs["eval_fn_low"] = eval_fn_low
        result = module.optimize(eval_fn, space, budget=args.budget, seed=args.seed, **kwargs)
    finally:
        if teardown:
            try:
                teardown()
            except Exception:
                pass
        if teardown_low:
            try:
                teardown_low()
            except Exception:
                pass

    ended_at = datetime.now(timezone.utc).isoformat()

    if wandb_run is not None:
        wandb_run.summary["best_fitness"] = float(result.best_fitness)
        wandb_run.summary["n_evaluations"] = int(result.n_evaluations)
        wandb_run.summary["wall_time_s"] = float(result.wall_time_s)
        wandb_run.summary["best_chromosome"] = result.best_chromosome.to_dict()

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
