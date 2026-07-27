"""Map a flat odysseus seed-index -> (candidate, arm, offset) and run one reeval.

Pre-registered paired-vs-contiguous ablation (slice 01; preregistration.md). Each of
the 5 reward-GA-5D top candidates gets two equal-n six-seed arms:

  paired   : offsets {10000,10001,10002, 20000,20001,20002}  (3 per offset, 2 offsets)
  contig   : offsets {10000,10001,10002, 10003,10004,10005}  (single contiguous block)

The arms share the first three offsets so the contrast isolates the seeding *structure*.
Outputs land as abl_<arm>_<offset>.json in each candidate's genome dir, kept distinct
from the retracted tierb files (paired_offset_* / contiguous_offset_*). Idempotent:
skips if the output already exists (odysseus contract 2).
"""

import argparse
import subprocess
import sys
from pathlib import Path

CANDIDATES = ["2345", "5678", "0123", "6666", "8888"]  # reward-GA-5D top-5 by best_fitness
GENOME_TMPL = "tmp/phase1-full/ga/seed_{cand}/results.json"
PAIRED_OFFSETS = [10000, 10001, 10002, 20000, 20001, 20002]
CONTIG_OFFSETS = [10000, 10001, 10002, 10003, 10004, 10005]
ARMS = [("paired", PAIRED_OFFSETS), ("contig", CONTIG_OFFSETS)]

TASKS = [(c, arm, off) for c in CANDIDATES for (arm, offs) in ARMS for off in offs]


def task_for_index(i: int):
    return TASKS[i]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--training-episodes", type=int, default=100)
    ap.add_argument("--eval-episodes", type=int, default=80)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    cand, arm, off = task_for_index(a.index)
    genome = Path(GENOME_TMPL.format(cand=cand))
    out_name = f"abl_{arm}_{off}.json"
    out_path = genome.parent / out_name
    if out_path.exists():
        print(f"[skip] {out_path} exists", flush=True)
        return 0

    cmd = [
        sys.executable,
        "scripts/reevaluate_single.py",
        "--results-json",
        str(genome),
        "--seed-offset",
        str(off),
        "--output-name",
        out_name,
        "--training-episodes",
        str(a.training_episodes),
        "--eval-episodes",
        str(a.eval_episodes),
        "--max-steps",
        str(a.max_steps),
        "--device",
        a.device,
    ]
    print(
        f"[ablation] idx={a.index} cand={cand} arm={arm} offset={off} -> {out_path}",
        flush=True,
    )
    return subprocess.run(cmd, check=True).returncode


if __name__ == "__main__":
    raise SystemExit(main())
