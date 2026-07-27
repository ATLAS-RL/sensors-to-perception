"""Six-seed completion driver: backfill the 4 missing reeval reads per candidate.

Background. The paired-offset protocol re-trains each top-k candidate at six fresh
seeds, 3 per offset across two disjoint offsets (a = +10,000, b = +20,000). On disk
the GA cells already carry all six reads (reevaluation.json + reevaluation_b.json
for sub-seed 0 of each offset, plus paired_offset_{10001,10002,20001,20002}.json
for sub-seeds 1-2). Every NON-GA pixel-RL method carries only the two sub-seed-0
reads. This driver completes those cells to the full six-read protocol so the
catalogue is computed on the protocol-faithful basis the paper describes.

It is the all-method generalisation of `enqueue_tierb_reeval.py`: same flat-index
contract, same per-(candidate, offset) flat-JSON output, same file-exists skip,
same shell-out to `reevaluate_single.py`. The only difference is the plan spans
every (phase, method) pixel-RL cell rather than GA alone.

Plan (global, row-major over phase -> method -> candidate -> offset):

    phase1 (tmp/phase1-full, space=reward_weights): bayesian_opt, bohb, cma_es,
            extrinsic_only, hand_tuned, hyperband_tpe, random_search, uniform
    phase2 (tmp/phase2,      space=sensory_schedules): bayesian_opt, cma_es,
            extrinsic_only, hand_tuned, random_search, uniform

GA is excluded from both phases (already six-read complete). Each candidate gets
the four missing offsets +10001, +10002, +20001, +20002 (output paired_offset_<off>.json),
matching the GA cells' on-disk naming exactly so the regenerated bootstrap pools them.

Contract compliance (see ../CLAUDE.md):
  1. Live progress: inner reevaluate_single.py streams to stdout; not redirected.
  2. Resume: short-circuits if the per-(candidate, offset) output JSON exists.
     Re-running the sweep, or adding a worker mid-campaign, re-touches nothing.
  3. Clean failure: a missing source results.json, an out-of-range index, or a
     non-zero exit from reevaluate_single.py propagates as a non-zero exit so
     odysseus's backoff can classify it.

Usage (normally invoked by odysseus via --cmd-template, one task per index):

    python scripts/backfill_sixseed_reeval.py --index 0
    python scripts/backfill_sixseed_reeval.py --list      # print the full plan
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

# The four sub-seed-1/2 offsets that complete each candidate to the six-read
# protocol (sub-seed 0 of each offset is the existing reevaluation{,_b}.json).
OFFSETS = [10001, 10002, 20001, 20002]

# (phase label, tmp results root, methods). GA omitted: already six-read complete.
PHASE_PLAN = [
    (
        "phase1",
        PROJECT_ROOT / "tmp" / "phase1-full",
        [
            "bayesian_opt",
            "bohb",
            "cma_es",
            "extrinsic_only",
            "hand_tuned",
            "hyperband_tpe",
            "random_search",
            "uniform",
        ],
    ),
    (
        "phase2",
        PROJECT_ROOT / "tmp" / "phase2",
        ["bayesian_opt", "cma_es", "extrinsic_only", "hand_tuned", "random_search", "uniform"],
    ),
]


def _candidates(method_dir: Path) -> list[int]:
    """Sorted candidate seeds for a method dir (deterministic; only dirs with results.json)."""
    seeds = []
    for d in sorted(method_dir.glob("seed_*")):
        if (d / "results.json").exists():
            seeds.append(int(d.name.split("_")[1]))
    return seeds


def build_plan() -> list[tuple[str, str, Path, int, int]]:
    """Flat task list of (phase, method, results_json, cand_seed, offset), row-major."""
    plan: list[tuple[str, str, Path, int, int]] = []
    for phase, root, methods in PHASE_PLAN:
        for method in methods:
            method_dir = root / method
            for cand in _candidates(method_dir):
                results_json = method_dir / f"seed_{cand:04d}" / "results.json"
                for off in OFFSETS:
                    plan.append((phase, method, results_json, cand, off))
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, help="Flat 0-based task index into the global plan.")
    parser.add_argument("--list", action="store_true", help="Print the full plan and exit.")
    parser.add_argument("--training-episodes", type=int, default=TRAINING_EPISODES)
    parser.add_argument("--eval-episodes", type=int, default=EVAL_EPISODES)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--device", default="cuda", help="Passed to reevaluate_single.py.")
    args = parser.parse_args()

    plan = build_plan()

    if args.list:
        print(f"# six-seed backfill: {len(plan)} tasks")
        for idx, (phase, method, _rj, cand, off) in enumerate(plan):
            print(
                f"{idx:3d}  {phase:6s} {method:14s} seed_{cand:04d}  off=+{off}  "
                f"-> paired_offset_{off}.json"
            )
        return 0

    if args.index is None:
        raise SystemExit("--index is required unless --list is given")
    if not 0 <= args.index < len(plan):
        raise SystemExit(f"--index {args.index} out of range 0..{len(plan) - 1}")

    phase, method, results_json, cand, off = plan[args.index]
    output_name = f"paired_offset_{off}.json"

    if not results_json.exists():
        raise SystemExit(f"[error] missing source results.json: {results_json}")

    out_path = results_json.parent / output_name
    if out_path.exists():
        print(f"[skip] {out_path} already exists (idx={args.index})")
        return 0

    cmd = [
        sys.executable,
        str(REEVAL_SINGLE),
        "--results-json",
        str(results_json),
        "--seed-offset",
        str(off),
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
        f"[backfill] {phase}/{method} idx={args.index} seed_{cand:04d} "
        f"off=+{off} -> {output_name}"
    )
    completed = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
    return completed.returncode


if __name__ == "__main__":
    sys.exit(main())
