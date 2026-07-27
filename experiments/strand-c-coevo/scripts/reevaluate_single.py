"""Single-config re-evaluation: retrain DQN with the same best_x but fresh RNG.

Called by scripts/reevaluate.py per (method, seed). Writes reevaluation.json next
to the input results.json. See reevaluate.py for motivation (winner's-curse).

Contract: reads `best_x` (np.ndarray of shape [d]) from results.json and decodes
via the appropriate DesignSpace (recorded in results.json's `dimensionality`).
For 18-D → JointDesignSpace; for 5-D → RewardWeightSpace; for 13-D → SensoryScheduleSpace.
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


def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_space(dimensionality: int):
    if dimensionality == 18:
        from exp5.design_spaces.joint import JointDesignSpace

        return JointDesignSpace()
    if dimensionality == 5:
        from exp5.design_spaces.reward_weights import RewardWeightSpace

        return RewardWeightSpace()
    if dimensionality == 13:
        from exp5.design_spaces.sensory_schedules import SensoryScheduleSpace

        return SensoryScheduleSpace()
    raise ValueError(f"Unknown dimensionality for reeval: {dimensionality}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-json", type=Path, required=True)
    parser.add_argument("--seed-offset", type=int, default=10000)
    parser.add_argument("--training-episodes", type=int, default=100)
    parser.add_argument("--eval-episodes", type=int, default=80)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cuda"))
    parser.add_argument("--output-name", default="reevaluation.json")
    args = parser.parse_args()

    payload = json.loads(args.results_json.read_text())
    method = payload["method"]
    orig_seed = int(payload["seed"])
    reeval_seed = orig_seed + args.seed_offset
    dimensionality = int(payload.get("dimensionality", len(payload.get("best_x", []))))
    best_x = np.asarray(payload["best_x"], dtype=float)

    if best_x.shape != (dimensionality,):
        raise ValueError(
            f"best_x shape mismatch in {args.results_json}: "
            f"expected ({dimensionality},), got {best_x.shape}"
        )

    _seed_everything(reeval_seed)

    space = _make_space(dimensionality)

    # Currently the only real Craftax evaluator is CoevolutionEvaluator (joint space).
    # For 5-D reward-only or 13-D sensory-only reeval, extend this switch when needed.
    if dimensionality == 18:
        from exp5.evaluation.joint import CoevolutionEvaluator

        evaluator = CoevolutionEvaluator(
            space=space,
            variant=os.environ.get("CRAFTAX_VARIANT", "classic"),
            training_episodes=args.training_episodes,
            eval_episodes=args.eval_episodes,
            max_steps_per_episode=args.max_steps,
            device=args.device,
            verbose=False,
        )
    else:
        raise NotImplementedError(
            f"reevaluate_single: only joint (18-D) reeval is wired for real Craftax. "
            f"Got dim={dimensionality}. Extend _make_evaluator in this script if needed."
        )

    t0 = time.monotonic()
    result = evaluator(best_x)
    wall = time.monotonic() - t0
    try:
        evaluator.close()
    except Exception:
        pass

    reeval_fitness = float(result.compute_fitness())
    orig_fitness = float(payload["best_fitness"])
    gap = orig_fitness - reeval_fitness

    out = {
        "method": method,
        "seed": orig_seed,
        "reeval_seed": reeval_seed,
        "seed_offset": int(args.seed_offset),
        "dimensionality": int(dimensionality),
        "best_x": [float(v) for v in best_x],
        "orig_fitness": orig_fitness,
        "reeval_fitness": reeval_fitness,
        "gap": gap,
        "reeval_success_rate": float(result.success_rate),
        "reeval_efficiency": float(result.efficiency),
        "reeval_avg_reward": float(result.average_reward),
        "wall_time_s": wall,
        "hostname": socket.gethostname(),
        "reevaluated_at": datetime.now(timezone.utc).isoformat(),
    }
    out_path = args.results_json.parent / args.output_name
    out_path.write_text(json.dumps(out, indent=2))
    print(
        f"[reeval] {method}/seed_{orig_seed:04d}  orig={orig_fitness:.4f}  "
        f"reeval={reeval_fitness:.4f}  gap={gap:+.4f}  wall={wall:.0f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
