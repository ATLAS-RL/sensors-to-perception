"""Sequential/parallel campaign runner — iterates (method, seed) across a grid.

Example:
    uv run python scripts/run_campaign.py \
        --methods ga,random_search,bayesian_opt,cma_es,extrinsic_only,uniform,hand_tuned \
        --seeds 42,123,456 \
        --env craftax --budget 24 --training-episodes 25 --eval-episodes 20 \
        --max-steps 300 --output-dir tmp/phase1-sanity \
        --campaign-tag phase1-sanity --wandb \
        --max-concurrent 4

Resumable: per-task skip if results.json already present. `--max-concurrent > 1`
launches tasks via subprocess; each child is a `run_phase0_single.py` invocation.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple


def _task_cmd(method: str, seed: int, args) -> List[str]:
    cmd = [
        "uv",
        "run",
        "python",
        "scripts/run_phase0_single.py",
        "--method",
        method,
        "--seed",
        str(seed),
        "--env",
        args.env,
        "--space",
        args.space,
        "--budget",
        str(args.budget),
        "--training-episodes",
        str(args.training_episodes),
        "--eval-episodes",
        str(args.eval_episodes),
        "--max-steps",
        str(args.max_steps),
        "--device",
        args.device,
        "--output-dir",
        args.output_dir,
    ]
    if args.wandb:
        cmd.append("--wandb")
        cmd.extend(["--wandb-project", args.wandb_project])
        if args.campaign_tag:
            cmd.extend(["--wandb-tags", f"{args.campaign_tag},{method},seed-{seed}"])
    if args.force:
        cmd.append("--force")
    return cmd


def _run_one(method: str, seed: int, args) -> Tuple[str, int, int, str]:
    """Returns (method, seed, returncode, tail_of_output)."""
    out_file = Path(args.output_dir) / method / f"seed_{seed:04d}" / "results.json"
    if out_file.exists() and not args.force:
        return (method, seed, 0, "[skip] results.json exists")

    cmd = _task_cmd(method, seed, args)
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
    wall = time.monotonic() - t0
    tail = (proc.stdout.splitlines() + proc.stderr.splitlines())[-3:]
    return (method, seed, proc.returncode, f"wall={wall:.1f}s " + " | ".join(tail))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", required=True, help="Comma-separated method names")
    parser.add_argument("--seeds", required=True, help="Comma-separated seed integers")
    parser.add_argument("--env", choices=["mock", "craftax"], default="craftax")
    parser.add_argument(
        "--space",
        choices=["joint", "reward", "sensory"],
        default="joint",
        help="Design space dimensionality (18-D joint by default).",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=150,
        help="Evals per black-box optimizer at 18-D Phase 1 default.",
    )
    parser.add_argument("--training-episodes", type=int, default=100)
    parser.add_argument("--eval-episodes", type=int, default=80)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cuda"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=2,
        help="Concurrent tasks; default 2 on RTX 3090 (24 GB VRAM). "
        "Raise to 4 only after Phase 0 confirms VRAM headroom.",
    )
    parser.add_argument(
        "--campaign-tag", default="", help="Tag applied to every WandB run in the campaign."
    )
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="exp-5-reward-sensory-coevolution")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    tasks = [(m, s) for m in methods for s in seeds]

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    log_path = Path(args.output_dir) / "campaign.log"
    log = log_path.open("a")

    def say(msg):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    say(
        f"campaign: {len(tasks)} tasks ({len(methods)} methods × {len(seeds)} seeds); "
        f"concurrent={args.max_concurrent}; output={args.output_dir}"
    )

    rc_total = 0
    t_start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.max_concurrent) as ex:
        futures = {ex.submit(_run_one, m, s, args): (m, s) for m, s in tasks}
        done = 0
        for fut in as_completed(futures):
            method, seed, rc, tail = fut.result()
            done += 1
            say(f"[{done:3d}/{len(tasks)}] {method:15s} seed={seed:5d}  rc={rc}  {tail}")
            if rc != 0:
                rc_total = rc

    say(f"campaign done in {time.monotonic() - t_start:.1f}s; rc_total={rc_total}")
    log.close()
    return rc_total


if __name__ == "__main__":
    sys.exit(main())
