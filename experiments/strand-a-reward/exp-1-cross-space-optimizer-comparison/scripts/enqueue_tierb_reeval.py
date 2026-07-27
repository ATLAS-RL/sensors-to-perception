"""Tier-B coverage-contest driver: map a flat 0-based index to one reeval cell.

`odysseus enqueue-seeds` hands each task a single integer (`{seed}`); this driver
turns that integer into a concrete (candidate, seed-offset) pair for the paired /
contiguous / ground-truth arms of the Tier-B "paired vs contiguous coverage"
campaign, then shells out to `scripts/reevaluate_single.py` (the same single-cell
retrainer used by every other reeval arm in this project).

Why a driver instead of calling `reevaluate_single.py` directly from the
`--cmd-template`: `enqueue-seeds` only varies one integer per task, but each
Tier-B task needs TWO coordinates -- which top-k candidate, and which offset
within that candidate's block. The (cell, arm, index) -> (candidate, offset)
mapping lives here so the enqueue command stays a clean one-integer sweep.

Layout per (cell, arm):

    reward  / contiguous   : 10 candidates x 3 offsets (+10003,+10004,+10005)  = 30
    reward  / groundtruth  : 10 candidates x 30 offsets (+30000..+30029)       = 300
    sensory / paired       : 10 candidates x 4 offsets (+10001,+10002,+20001,+20002) = 40
    sensory / contiguous   : 10 candidates x 5 offsets (+10001..+10005)        = 50
    sensory / groundtruth  : 10 candidates x 30 offsets (+30000..+30029)       = 300

The index is row-major over (candidate, offset): index // n_off selects the
candidate, index % n_off selects the offset. Ground-truth blocks include the
two candidates already complete on disk (reward 2345/1234); those tasks
short-circuit on the file-exists check below (contract 2) so the same flat
0..299 sweep is idempotent.

Output file per task is `<arm>_offset_<OFFSET>.json` (ground-truth keeps the
existing `groundtruth_seed_<OFFSET>.json` name so it pools with the closed
3-candidate anchor). Files are written by `reevaluate_single.py` into the
candidate's source seed dir, exactly like the existing reeval arms.

Contract compliance (see ../CLAUDE.md):
  1. Live progress: the inner reevaluate_single.py drives the evaluator, which
     logs to WandB during the run; this driver does not redirect its stdout.
  2. Resume: short-circuits before launching if the per-(candidate, offset)
     output JSON already exists. Re-running the same enqueue-seeds sweep, or
     adding a worker mid-campaign, re-touches nothing already on disk.
  3. Clean failure: a missing source results.json, an out-of-range index, or a
     non-zero exit from reevaluate_single.py all raise / propagate as a non-zero
     exit so odysseus's backoff can classify the failure.

Usage (normally invoked by odysseus via --cmd-template, one task per index):

    python scripts/enqueue_tierb_reeval.py --cell reward  --arm contiguous  --index 0
    python scripts/enqueue_tierb_reeval.py --cell sensory --arm groundtruth --index 287

    # enumerate the whole (cell, arm) plan without launching anything:
    python scripts/enqueue_tierb_reeval.py --cell reward --arm groundtruth --list
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REEVAL_SINGLE = PROJECT_ROOT / "scripts" / "reevaluate_single.py"

TRAINING_EPISODES = 100
EVAL_EPISODES = 80
MAX_STEPS = 500

# Top-10 reward-GA candidates by best_fitness (5-D reward-weight cell, Phase 1).
# Verified on disk under tmp/phase1-full/ga/seed_<NNNN>/results.json.
REWARD_CANDIDATES = [2345, 5678, 123, 6666, 8888, 4567, 9999, 1234, 3456, 789]
REWARD_RESULTS_DIR = PROJECT_ROOT / "tmp" / "phase1-full" / "ga"

# Top-10 sensory-GA candidates by best_fitness (13-D sensory-schedule cell,
# Phase 2). All 10 search seeds = the whole top-10. Verified on disk under
# tmp/phase2/ga/seed_<NNNN>/results.json (space=sensory_schedules).
SENSORY_CANDIDATES = [7, 99, 1618, 42, 1337, 314, 2026, 123, 456, 789]
SENSORY_RESULTS_DIR = PROJECT_ROOT / "tmp" / "phase2" / "ga"

# Offset blocks per arm. The output-name prefix disambiguates files within a
# candidate dir; ground-truth keeps the legacy "groundtruth_seed_" prefix so it
# pools with the closed 3-candidate anchor in the 30-seed campaign.
CONTIGUOUS_REWARD_OFFSETS = [10003, 10004, 10005]
CONTIGUOUS_SENSORY_OFFSETS = [10001, 10002, 10003, 10004, 10005]
PAIRED_SENSORY_OFFSETS = [10001, 10002, 20001, 20002]
GROUNDTRUTH_OFFSETS = list(range(30000, 30030))

OUTPUT_PREFIX = {
    "paired": "paired_offset_",
    "contiguous": "contiguous_offset_",
    "groundtruth": "groundtruth_seed_",
}


def _plan(cell: str, arm: str) -> tuple[list[int], Path, list[int]]:
    """Return (candidate_seeds, results_dir, offsets) for one (cell, arm)."""
    if cell == "reward":
        candidates, results_dir = REWARD_CANDIDATES, REWARD_RESULTS_DIR
        offsets = {
            "contiguous": CONTIGUOUS_REWARD_OFFSETS,
            "groundtruth": GROUNDTRUTH_OFFSETS,
        }.get(arm)
    elif cell == "sensory":
        candidates, results_dir = SENSORY_CANDIDATES, SENSORY_RESULTS_DIR
        offsets = {
            "paired": PAIRED_SENSORY_OFFSETS,
            "contiguous": CONTIGUOUS_SENSORY_OFFSETS,
            "groundtruth": GROUNDTRUTH_OFFSETS,
        }.get(arm)
    else:
        raise SystemExit(f"unknown --cell {cell!r} (expected reward|sensory)")
    if offsets is None:
        raise SystemExit(
            f"arm {arm!r} is not dispatchable for cell {cell!r}. "
            f"Dispatchable: reward={{contiguous,groundtruth}}, "
            f"sensory={{paired,contiguous,groundtruth}}. "
            f"(Reward 'paired' is reuse-only/0-new; fovea cells need the exp-3 driver.)"
        )
    return candidates, results_dir, offsets


def _resolve(cell: str, arm: str, index: int) -> tuple[int, int, Path, str]:
    """Map a flat 0-based index to (candidate_seed, offset, results_json, output_name)."""
    candidates, results_dir, offsets = _plan(cell, arm)
    total = len(candidates) * len(offsets)
    if not 0 <= index < total:
        raise SystemExit(
            f"--index {index} out of range for {cell}/{arm}: "
            f"valid 0..{total - 1} ({len(candidates)} candidates x {len(offsets)} offsets)"
        )
    cand_seed = candidates[index // len(offsets)]
    offset = offsets[index % len(offsets)]
    results_json = results_dir / f"seed_{cand_seed:04d}" / "results.json"
    output_name = f"{OUTPUT_PREFIX[arm]}{offset}.json"
    return cand_seed, offset, results_json, output_name


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", required=True, choices=("reward", "sensory"))
    parser.add_argument("--arm", required=True, choices=("paired", "contiguous", "groundtruth"))
    parser.add_argument(
        "--index",
        type=int,
        help="Flat 0-based task index (row-major over candidate, offset).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print the full index -> (candidate, offset, output) plan and exit.",
    )
    parser.add_argument("--training-episodes", type=int, default=TRAINING_EPISODES)
    parser.add_argument("--eval-episodes", type=int, default=EVAL_EPISODES)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument(
        "--device",
        default="cuda",
        help="Passed through to reevaluate_single.py (workers are CUDA).",
    )
    args = parser.parse_args()

    if args.list:
        candidates, results_dir, offsets = _plan(args.cell, args.arm)
        total = len(candidates) * len(offsets)
        print(f"# {args.cell}/{args.arm}: {total} tasks ({len(candidates)} x {len(offsets)})")
        for idx in range(total):
            cand_seed, offset, results_json, output_name = _resolve(args.cell, args.arm, idx)
            print(f"{idx:3d}  seed_{cand_seed:04d}  off=+{offset}  -> {output_name}")
        return 0

    if args.index is None:
        raise SystemExit("--index is required unless --list is given")

    cand_seed, offset, results_json, output_name = _resolve(args.cell, args.arm, args.index)

    if not results_json.exists():
        raise SystemExit(f"[error] missing source results.json: {results_json}")

    out_path = results_json.parent / output_name
    if out_path.exists():
        # Contract 2: deterministic per-cell output; skip if already on disk.
        print(f"[skip] {out_path} already exists (idx={args.index})")
        return 0

    cmd = [
        sys.executable,
        str(REEVAL_SINGLE),
        "--results-json",
        str(results_json),
        "--seed-offset",
        str(offset),
        "--output-name",
        output_name,
        "--training-episodes",
        str(args.training_episodes),
        "--eval-episodes",
        str(args.eval_episodes),
        "--max-steps",
        str(args.max_steps),
        "--device",
        args.device,
    ]
    print(
        f"[tierb] {args.cell}/{args.arm} idx={args.index} "
        f"seed_{cand_seed:04d} off=+{offset} -> {output_name}"
    )
    # Inherit stdout/stderr so reevaluate_single.py's WandB URL + progress stream
    # straight through to the odysseus task log (contract 1: no pipe capture).
    completed = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
    return completed.returncode


if __name__ == "__main__":
    sys.exit(main())
