"""Generate the Phase-3 reeval commands file for dispatch.py.

Reads top-K from tmp/phase2/trials.jsonl (Phase 2 output), emits commands
for reevaluation at paired offset seeds (+10000, +20000).

Usage:
    python scripts/gen_phase3_commands.py > tmp/phase3/commands.txt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

TOP_K = 5
BASE_SEEDS = [42, 123, 456]
SEED_OFFSETS = [10000, 20000]
TOTAL_TIMESTEPS = 50000
DEVICE = "cuda"
TRIALS_LOG = Path("tmp/phase2/trials.jsonl")


def main() -> None:
    if not TRIALS_LOG.exists():
        print(f"ERROR: {TRIALS_LOG} not found. Run Phase 2 first.", file=sys.stderr)
        sys.exit(1)

    trials = []
    with open(TRIALS_LOG) as f:
        for line in f:
            trials.append(json.loads(line))
    top_k = sorted(trials, key=lambda t: t["fitness"], reverse=True)[:TOP_K]

    for rank, trial in enumerate(top_k):
        d = trial["decoded"]
        cond_name = f"top{rank+1:02d}"
        for offset in SEED_OFFSETS:
            for base_seed in BASE_SEEDS:
                seed = base_seed + offset
                cmd = (
                    f"uv run python scripts/run_one.py "
                    f"--phase phase3 "
                    f"--condition {cond_name}_offset{offset} "
                    f"--seed {seed} "
                    f"--gaze-policy learned --device {DEVICE} "
                    f"--total-timesteps {TOTAL_TIMESTEPS} "
                    f"--fovea-radius {d['fovea_radius']:.4f} "
                    f"--base-blur {d['base_blur']:.4f} "
                    f"--peripheral-blur {d['peripheral_blur']:.4f} "
                    f"--gaze-loss-weight {d['gaze_loss_weight']:.6f} "
                    f"--use-wandb true"
                )
                print(cmd)


if __name__ == "__main__":
    main()
