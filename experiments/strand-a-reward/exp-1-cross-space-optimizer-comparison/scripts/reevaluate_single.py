"""Single-chromosome re-evaluation: retrain DQN with same chromosome but fresh RNG.

Called by scripts/reevaluate.py per (method, seed). Writes reevaluation.json next
to the input results.json. See reevaluate.py for motivation (winner's-curse).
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

from exp0.ga.chromosome import RewardWeightChromosome

from exp1.utils.determinism import enable_determinism


def _seed_everything(seed: int) -> None:
    # Shared deterministic regime (slice-01 ablation): seeds every RNG and enables
    # torch deterministic algorithms + the cuBLAS workspace pin so a fixed seed is
    # reproducible across reruns. See exp1/utils/determinism.py.
    enable_determinism(seed)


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
    # Phase 2 results carry a `space` field; Phase 1 runs predate it.
    space_name = payload.get("space", "reward_weights")

    chromo = RewardWeightChromosome.from_dict(payload["best_chromosome"])

    _seed_everything(reeval_seed)

    variant = os.environ.get("CRAFTAX_VARIANT", "classic")
    # Audit F0: pass the documented DQN defaults explicitly so reevaluation no
    # longer runs on implicit DQNConfig() dataclass defaults. No-op on the
    # effective values (see tests/test_agent_config_noop.py).
    from exp1.utils.agent_config import load_agent_config

    agent_config = load_agent_config()
    if space_name == "reward_weights":
        from exp1.evaluation.craftax import CraftaxEvaluator

        evaluator = CraftaxEvaluator(
            variant=variant,
            agent_config=agent_config,
            training_episodes=args.training_episodes,
            eval_episodes=args.eval_episodes,
            max_steps_per_episode=args.max_steps,
            device=args.device,
            verbose=False,
        )
    elif space_name == "sensory_schedules":
        from exp1.evaluation.sensory import SensoryScheduleEvaluator

        evaluator = SensoryScheduleEvaluator(
            variant=variant,
            agent_config=agent_config,
            training_episodes=args.training_episodes,
            eval_episodes=args.eval_episodes,
            max_steps_per_episode=args.max_steps,
            device=args.device,
            verbose=False,
        )
    else:
        raise ValueError(f"Unknown space in payload: {space_name!r}")

    t0 = time.monotonic()
    result = evaluator(chromo)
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
