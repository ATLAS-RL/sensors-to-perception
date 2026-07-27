"""Generate Phase 3 reeval commands for the top-3 β values from Phase 2.

Emits a commands.txt under the phase 3 campaign directory, one line per
(β, base_seed, seed_offset) combination. Paired-offset pattern from exp-3.

Usage:
    uv run python scripts/gen_phase3_commands.py \\
        --phase2-campaign runs/2026-04-17_18-45_004-phase2-beta-sweep \\
        --phase3-campaign runs/YYYY-MM-DD_HH-MM_005-phase3-reeval \\
        --top-k 3
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--phase2-campaign", required=True, type=Path)
    p.add_argument("--phase3-campaign", required=True, type=Path)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--base-seeds", nargs="+", type=int, default=[42, 123, 456])
    p.add_argument("--offsets", nargs="+", type=int, default=[10000, 20000])
    p.add_argument("--total-timesteps", type=int, default=50000)
    return p.parse_args()


def main():
    args = parse_args()

    # Load Phase 2 results
    seeds_dir = args.phase2_campaign / "seeds"
    by_cond: Dict[str, List[Dict]] = defaultdict(list)
    for d in sorted(seeds_dir.iterdir()):
        rp = d / "results.json"
        if not rp.exists():
            continue
        data = json.loads(rp.read_text())
        by_cond[data["condition"]].append(data)

    # Rank conditions by mean eval_success_rate
    ranking = sorted(
        by_cond.items(),
        key=lambda kv: -np.mean([r["eval_success_rate"] for r in kv[1]]),
    )
    top = ranking[: args.top_k]

    print(f"Phase 2 ranking (top {args.top_k} by eval_success_rate):")
    for i, (name, runs) in enumerate(top, 1):
        vals = [r["eval_success_rate"] for r in runs]
        print(f"  #{i} {name}: {np.mean(vals):.3f} ± {np.std(vals, ddof=1):.3f} (n={len(vals)})")

    # Emit command file
    args.phase3_campaign.mkdir(parents=True, exist_ok=True)
    cmds_path = args.phase3_campaign / "commands.txt"
    with open(cmds_path, "w") as f:
        for cond_name, runs in top:
            beta = float(runs[0].get("mask_beta", 0))
            beta_arg = f"--mask-beta {beta:g}" if beta > 0 else "--mask-beta 0"
            for base_seed in args.base_seeds:
                for offset in args.offsets:
                    seed = base_seed + offset
                    name = f"{cond_name}_off{offset}"
                    cmd = (
                        f"ATLAS_CAMPAIGN_DIR={args.phase3_campaign} "
                        "/home/ivantha/.local/bin/uv run python scripts/run_one.py "
                        f"--phase phase3 --condition {name} "
                        f"--mask-policy learned {beta_arg} --seed {seed} "
                        f"--total-timesteps {args.total_timesteps} --device cuda "
                        f"--use-wandb false --checkpoint-interval 10000 "
                        f"--final-eval-episodes 30"
                    )
                    f.write(cmd + "\n")

    total = args.top_k * len(args.base_seeds) * len(args.offsets)
    print(f"\nWrote {total} commands to {cmds_path}")


if __name__ == "__main__":
    main()
