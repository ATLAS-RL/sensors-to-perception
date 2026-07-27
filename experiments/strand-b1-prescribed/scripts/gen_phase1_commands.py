"""Generate the Phase-1 commands file for odysseus dispatch.

Emits one line per (condition, seed) pair: 3 policies × 10 seeds = 30 commands.
Each line is a self-contained invocation of `scripts/run_one.py`.

Usage:
    python scripts/gen_phase1_commands.py > tmp/phase1/commands.txt
    odysseus dispatch --project exp-3-foveated-vision --workers ivantha-worker-1 \
        --max-per-worker 4 --commands-file tmp/phase1/commands.txt
"""

from __future__ import annotations

SEEDS = [42, 123, 456, 789, 1337, 2024, 3141, 4242, 5678, 9999]
CONDITIONS = ["fixed_center", "random", "learned"]
TOTAL_TIMESTEPS = 50000
DEVICE = "cuda"


def main() -> None:
    for cond in CONDITIONS:
        for seed in SEEDS:
            cmd = (
                f"uv run python scripts/run_one.py "
                f"--phase phase1 --condition {cond} --seed {seed} "
                f"--gaze-policy {cond} "
                f"--total-timesteps {TOTAL_TIMESTEPS} --device {DEVICE}"
            )
            print(cmd)


if __name__ == "__main__":
    main()
