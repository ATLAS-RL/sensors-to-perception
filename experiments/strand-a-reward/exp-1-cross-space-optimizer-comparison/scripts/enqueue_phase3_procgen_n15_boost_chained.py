#!/usr/bin/env python3
"""Enqueue the 50-task Procgen-Coinrun n=15 boost campaign as TWO --depends-on chains.

The odysseus daemon's max_per_worker cap was observed to mis-fire on 2026-05-07,
admitting 5+ DDQN-with-replay tasks to worker-1 even with config max=2 (which
puts the worker into the 4-concurrent OOM regime documented in the May 5
campaign run.md). This script works around the bug by interleaving 50 tasks
across two parallel dependency chains, so the queue itself caps to exactly
2-concurrent regardless of what the daemon thinks max_per_worker is.

Chain layout:
    even indices (0, 2, 4, ..., 48) -> chain A; each depends on previous in A
    odd indices  (1, 3, 5, ..., 49) -> chain B; each depends on previous in B

Wall-clock: ~25 hours at 2-concurrent and ~1 hr/cell observed throughput.

Usage:
    python scripts/enqueue_phase3_procgen_n15_boost_chained.py
"""

from __future__ import annotations

import datetime as dt
import re
import subprocess
import sys
from pathlib import Path

PROJECT = "exp-1-cross-space-optimizer-comparison"
PRIORITY = 10
TRAINING_TIMESTEPS = 2_000_000
EVAL_EPISODES = 80
MAX_STEPS = 500
EPISODES_SAFETY_CAP = 100

TARGET_SEEDS = list(range(6, 16))  # 6..15 inclusive

SELECTIONS = [
    ("ga", 2026, "tmp/phase2/ga/seed_2026/results.json"),
    ("random_search", 2026, "tmp/phase2/random_search/seed_2026/results.json"),
    ("bayesian_opt", 42, "tmp/phase2/bayesian_opt/seed_0042/results.json"),
    ("cma_es", 99, "tmp/phase2/cma_es/seed_0099/results.json"),
    ("extrinsic_only", 99, "tmp/phase2/extrinsic_only/seed_0099/results.json"),
]

ENQUEUED_RE = re.compile(r"^Enqueued (\S+)\s+\(priority=")


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    if not (repo_root / "scripts" / "crossenv_single.py").exists():
        print(f"ERROR: not running from exp-1 root (cwd: {Path.cwd()})", file=sys.stderr)
        return 1

    now = dt.datetime.now()
    campaign_id = f"procgen-extended-n15-boost-{now.strftime('%Y%m%d_%H%M')}"
    run_dir = f"runs/{now.strftime('%Y-%m-%d_%H-%M')}_019-procgen-n15-boost-2m"

    pairs: list[tuple[str, int, str, int]] = []
    for method, source_seed, results_json in SELECTIONS:
        for seed in TARGET_SEEDS:
            pairs.append((method, source_seed, results_json, seed))
    assert len(pairs) == 50

    print(f"[chained] CAMPAIGN={campaign_id}")
    print(f"[chained] RUN_DIR={run_dir}")
    print(f"[chained] PRIORITY={PRIORITY}  TIMESTEPS={TRAINING_TIMESTEPS}")
    print(f"[chained] enqueueing {len(pairs)} tasks across 2 dep chains (A: even, B: odd)")
    print()

    chain_tail: dict[str, str | None] = {"A": None, "B": None}
    enqueued_ids: list[tuple[int, str, str]] = []

    for idx, (method, source_seed, results_json, seed) in enumerate(pairs):
        chain = "A" if idx % 2 == 0 else "B"
        cell_dir = f"{run_dir}/seeds/procgen_coinrun_{method}_seed_{seed:04d}"

        argv = [
            "odysseus",
            "enqueue",
            "--project",
            PROJECT,
            "--priority",
            str(PRIORITY),
            "--condition",
            f"phase3_procgen_2m_{method}_src{source_seed}_tgt{seed}",
            "--campaign",
            campaign_id,
            "--device",
            "cuda",
            "--exclude-worker",
            "ivantha-worker-0",
        ]
        if chain_tail[chain] is not None:
            argv += ["--depends-on", chain_tail[chain]]
        argv += [
            "--",
            "OMP_NUM_THREADS=2",
            "MKL_NUM_THREADS=2",
            "OPENBLAS_NUM_THREADS=2",
            "uv",
            "run",
            "--frozen",
            "--extra",
            "procgen",
            "python",
            "scripts/crossenv_single.py",
            "--results-json",
            results_json,
            "--target-env",
            "procgen_coinrun",
            "--seed",
            str(seed),
            "--training-timesteps",
            str(TRAINING_TIMESTEPS),
            "--training-episodes",
            str(EPISODES_SAFETY_CAP),
            "--eval-episodes",
            str(EVAL_EPISODES),
            "--max-steps",
            str(MAX_STEPS),
            "--device",
            "cuda",
            "--output-dir",
            cell_dir,
            "--output-name",
            "results.json",
        ]

        result = subprocess.run(argv, cwd=repo_root, capture_output=True, text=True)
        if result.returncode != 0:
            print(
                f"FAIL idx={idx} method={method} seed={seed}: rc={result.returncode}",
                file=sys.stderr,
            )
            print(result.stderr, file=sys.stderr)
            return 2

        m = ENQUEUED_RE.search(result.stdout)
        if not m:
            print(f"FAIL idx={idx} could not parse task id from: {result.stdout}", file=sys.stderr)
            return 3
        new_tid = m.group(1)
        chain_tail[chain] = new_tid
        enqueued_ids.append((idx, chain, new_tid))
        if idx % 10 == 0 or idx == len(pairs) - 1:
            print(f"  idx={idx:2d} chain={chain} tid={new_tid} method={method} seed={seed}")

    print()
    print(f"[chained] enqueued {len(enqueued_ids)} tasks (campaign {campaign_id})")
    print(f"[chained] chain A tail: {chain_tail['A']}")
    print(f"[chained] chain B tail: {chain_tail['B']}")
    print()
    print("monitor with:")
    print(f"  odysseus list --campaign {campaign_id}")
    print("  http://mac.local:8787")

    ids_path = Path(f"/tmp/{campaign_id}_ids.txt")
    ids_path.write_text(
        "\n".join(f"{idx}\t{chain}\t{tid}" for idx, chain, tid in enqueued_ids) + "\n"
    )
    print(f"  task ids written to {ids_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
