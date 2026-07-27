"""Single-cell cross-env evaluation: retrain a winning chromosome on a target substrate.

Loads `best_chromosome` from an existing per-seed `results.json`, then runs
one training + eval pass under the substrate's evaluator. Writes a single
`crossenv_<env>_seed_<NNNN>.json` next to the input.

Routing matrix (source_space -> target_env -> evaluator):

    sensory_schedules + crafter           -> CrafterSensoryEvaluator
    sensory_schedules + procgen_coinrun   -> ProcgenSensoryEvaluator
    reward_weights    + minatar_breakout  -> MinatarRewardEvaluator

Mismatched (source_space, target_env) pairs raise a clear error -- e.g. a
13-D sensory chromosome on MinAtar's 10x10 binary planes is undefined.

Resumable: skips if the output path already exists (unless --force).
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from atlas_commons.runtime import ProgressWriter
from exp0.ga.chromosome import RewardWeightChromosome

TARGET_ENVS = ("crafter", "minatar_breakout", "procgen_coinrun")

# (source_space, target_env) -> "module.ClassName"
EVALUATOR_ROUTES = {
    ("sensory_schedules", "crafter"): "exp1.evaluation.crafter_sensory:CrafterSensoryEvaluator",
    (
        "sensory_schedules",
        "procgen_coinrun",
    ): "exp1.evaluation.procgen_sensory:ProcgenSensoryEvaluator",
    ("reward_weights", "minatar_breakout"): "exp1.evaluation.minatar_reward:MinatarRewardEvaluator",
}


def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_evaluator(source_space: str, target_env: str):
    key = (source_space, target_env)
    if key not in EVALUATOR_ROUTES:
        valid = ", ".join(f"{s}+{t}" for s, t in EVALUATOR_ROUTES.keys())
        raise ValueError(
            f"No evaluator for source_space={source_space!r} on target_env={target_env!r}. "
            f"Valid (source_space, target_env) pairs: {valid}."
        )
    module_path, class_name = EVALUATOR_ROUTES[key].split(":")
    import importlib

    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-json",
        type=Path,
        required=True,
        help="Path to the source per-seed results.json whose best_chromosome we re-evaluate",
    )
    parser.add_argument("--target-env", default="crafter", choices=TARGET_ENVS)
    parser.add_argument(
        "--seed", type=int, required=True, help="Fresh seed for training + eval on the target env."
    )
    parser.add_argument("--training-episodes", type=int, default=100)
    parser.add_argument(
        "--training-timesteps",
        type=int,
        default=None,
        help=(
            "Optional cumulative env-step budget. When set, training terminates as soon as "
            "this many env steps have been taken; --training-episodes acts as a safety cap "
            "(auto-bumped to ensure the timestep budget terminates first). Also used as the "
            "sensory-schedule curriculum's total_steps so the curriculum completes alongside "
            "training. When unset (default), training is episode-budgeted as before."
        ),
    )
    parser.add_argument("--eval-episodes", type=int, default=80)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cuda"))
    parser.add_argument(
        "--output-name", default=None, help="Defaults to crossenv_<target-env>_seed_<seed>.json"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory (default: alongside the source results.json).",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    payload = json.loads(args.results_json.read_text())
    method = payload["method"]
    source_seed = int(payload["seed"])
    source_space = payload.get("space") or "reward_weights"

    output_name = args.output_name or f"crossenv_{args.target_env}_seed_{args.seed:04d}.json"
    out_dir = args.output_dir if args.output_dir is not None else args.results_json.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / output_name
    if out_path.exists() and not args.force:
        print(f"[skip] {out_path} already exists (use --force to overwrite)")
        return 0

    evaluator_cls = _resolve_evaluator(source_space, args.target_env)
    chromo = RewardWeightChromosome.from_dict(payload["best_chromosome"])
    _seed_everything(args.seed)

    evaluator_kwargs = dict(
        training_episodes=args.training_episodes,
        eval_episodes=args.eval_episodes,
        max_steps_per_episode=args.max_steps,
        device=args.device,
        verbose=False,
    )
    if args.training_timesteps is not None:
        if args.target_env != "procgen_coinrun":
            raise SystemExit(
                f"--training-timesteps is only supported for --target-env procgen_coinrun "
                f"(got {args.target_env!r})."
            )
        # Bump episode safety cap so the timestep budget terminates first. Conservative
        # 50-step lower bound on Coinrun episodes (typical avg is ~100-300).
        effective_episodes = max(args.training_episodes, args.training_timesteps // 50 + 100)
        evaluator_kwargs["training_episodes"] = effective_episodes
        evaluator_kwargs["training_timesteps"] = args.training_timesteps

    evaluator = evaluator_cls(**evaluator_kwargs)

    progress_total = args.training_timesteps or evaluator_kwargs["training_episodes"]
    progress_writer = ProgressWriter(out_dir, total=progress_total)

    cumulative_steps = [0]

    def _progress_cb(_episode_idx, episode_result):
        if args.training_timesteps is not None:
            cumulative_steps[0] += int(episode_result.steps)
            progress_writer.update(step=cumulative_steps[0])
        else:
            progress_writer.update(step=_episode_idx + 1)

    t0 = time.monotonic()
    try:
        result = evaluator(chromo, progress_callback=_progress_cb)
    finally:
        progress_writer.update(step=progress_total, force=True)
    wall = time.monotonic() - t0
    try:
        evaluator.close()
    except Exception:
        pass

    crossenv_fitness = float(result.compute_fitness())
    source_fitness = float(payload["best_fitness"])

    out = {
        "method": method,
        "source_seed": source_seed,
        "source_space": source_space,
        "source_env": payload.get("environment", "craftax"),
        "target_env": args.target_env,
        "target_seed": args.seed,
        "source_fitness": source_fitness,
        "crossenv_fitness": crossenv_fitness,
        "crossenv_success_rate": float(result.success_rate),
        "crossenv_efficiency": float(result.efficiency),
        "crossenv_avg_reward": float(result.average_reward),
        "training_episodes_requested": args.training_episodes,
        "training_timesteps_requested": args.training_timesteps,
        "training_episodes_effective": evaluator_kwargs["training_episodes"],
        "eval_episodes": args.eval_episodes,
        "max_steps_per_episode": args.max_steps,
        "wall_time_s": wall,
        "hostname": socket.gethostname(),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }
    out_path.write_text(json.dumps(out, indent=2))
    print(
        f"[crossenv] {method}/source_seed_{source_seed:04d} -> "
        f"{args.target_env}_seed_{args.seed:04d}"
        f"  source={source_fitness:.4f}  crossenv={crossenv_fitness:.4f}"
        f"  wall={wall:.0f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
