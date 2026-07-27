"""Winner's-curse re-evaluation: re-train each best_chromosome with a fresh seed.

For each existing results.json (method, seed), load best_chromosome and run an
independent DQN training + evaluation at the same training_episodes/eval_episodes
settings but with a different stochastic draw (seed + seed_offset). Writes
reevaluation.json alongside results.json.

The expectation (PLAN §3.1): methods with stronger selection pressure on noisy
fitness (GA in particular) will show a larger drop between optimization-phase
fitness and re-evaluation fitness than methods with weaker selection pressure
(RS < BO/CMA-ES < GA).

Usage:
    uv run python scripts/reevaluate.py \
        --results-dir tmp/phase1-full \
        --seed-offset 10000 \
        --training-episodes 100 \
        --eval-episodes 80 \
        --max-steps 500 \
        --max-concurrent 6
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

WORKER_CMD_TEMPLATE = [
    "uv",
    "run",
    "python",
    "scripts/reevaluate_single.py",
]


def _run_one(result_path: Path, args) -> tuple[Path, int, str]:
    reeval_path = result_path.parent / args.output_name
    if reeval_path.exists() and not args.force:
        return (result_path, 0, "[skip] already re-evaluated")
    cmd = list(WORKER_CMD_TEMPLATE) + [
        "--results-json",
        str(result_path),
        "--seed-offset",
        str(args.seed_offset),
        "--training-episodes",
        str(args.training_episodes),
        "--eval-episodes",
        str(args.eval_episodes),
        "--max-steps",
        str(args.max_steps),
        "--device",
        args.device,
        "--output-name",
        args.output_name,
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
    wall = time.monotonic() - t0
    tail = (proc.stdout.splitlines() + proc.stderr.splitlines())[-2:]
    return (result_path, proc.returncode, f"wall={wall:.1f}s " + " | ".join(tail))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Root dir containing <method>/seed_<NNNN>/results.json",
    )
    parser.add_argument(
        "--seed-offset", type=int, default=10000, help="Added to each seed for re-eval RNG."
    )
    parser.add_argument("--training-episodes", type=int, default=100)
    parser.add_argument("--eval-episodes", type=int, default=80)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cuda"))
    parser.add_argument("--max-concurrent", type=int, default=6)
    parser.add_argument(
        "--output-name",
        default="reevaluation.json",
        help="Per-seed output filename (use different names for multi-offset passes).",
    )
    parser.add_argument("--force", action="store_true", help="Re-run even if output already exists")
    args = parser.parse_args()

    root = args.results_dir
    result_paths = sorted(root.glob("*/seed_*/results.json"))
    if not result_paths:
        print(f"No results.json under {root}", file=sys.stderr)
        return 1

    print(
        f"re-eval: {len(result_paths)} tasks; concurrent={args.max_concurrent}; "
        f"seed_offset={args.seed_offset}"
    )

    rc_total = 0
    t_start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.max_concurrent) as ex:
        futs = {ex.submit(_run_one, p, args): p for p in result_paths}
        done = 0
        for fut in as_completed(futs):
            p, rc, tail = fut.result()
            done += 1
            rel = p.relative_to(root.parent) if root.parent in p.parents else p
            print(f"[{done:3d}/{len(result_paths)}] {rel}  rc={rc}  {tail}", flush=True)
            if rc != 0:
                rc_total = rc

    print(f"re-eval done in {time.monotonic() - t_start:.1f}s; rc_total={rc_total}")
    return rc_total


if __name__ == "__main__":
    sys.exit(main())
