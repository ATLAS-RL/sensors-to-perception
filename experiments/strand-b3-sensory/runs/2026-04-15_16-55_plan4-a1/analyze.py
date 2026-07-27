#!/usr/bin/env python3
"""Plan 4 A1 paired-analysis helper.

Reads results.json under seeds/<cond>_seed_<NNNN>/, computes pooled paired
Δ = (treatment - pixel_baseline) per seed, reports Δ̄, σ(Δ), Cohen's d_z,
paired-t, one-sided p, and Wilson 95% CI on the win rate.

Also reports progwd vs pixcur (direct comparison).

Usage:
  python analyze.py [SEEDS_DIR]

Gate (Plan 4 A1):
  GO if any treatment satisfies ALL: Δ̄ >= 5pp, d_z > 0.3,
      Wilson 95% CI on paired wins excludes 0.5.
"""

import glob
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_SEEDS_DIR = HERE / "seeds"

CONDS = ["pixel_baseline", "progwd_abs10k", "pixcur_abs10k"]
GATE_DELTA_PP = 5.0
GATE_DZ = 0.3


def load_cond(seeds_dir: Path, cond: str):
    """seed_int → eval_success_rate (pct)."""
    out = {}
    for d in sorted(glob.glob(str(seeds_dir / f"{cond}_seed_*"))):
        rj = Path(d) / "results.json"
        if not rj.exists():
            continue
        with rj.open() as f:
            r = json.load(f)
        out[int(r["seed"])] = 100.0 * float(r["eval_success_rate"])
    return out


def wilson_ci(k: int, n: int, z: float = 1.96):
    """Wilson 95% CI for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def paired_stats(deltas):
    n = len(deltas)
    if n == 0:
        return None
    mean = statistics.mean(deltas)
    sd = statistics.stdev(deltas) if n > 1 else 0.0
    dz = mean / sd if sd > 0 else float("nan")
    t = mean / (sd / math.sqrt(n)) if sd > 0 else float("nan")
    wins = sum(1 for d in deltas if d > 0)
    lo, hi = wilson_ci(wins, n)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "dz": dz,
        "t": t,
        "wins": wins,
        "ci_lo": lo,
        "ci_hi": hi,
    }


def format_row(label, s):
    if s is None:
        return f"  {label:20s}  (no paired data)"
    return (
        f"  {label:20s}  n={s['n']:2d}  Δ̄={s['mean']:+6.2f}pp  σ={s['sd']:5.2f}  "
        f"d_z={s['dz']:+5.2f}  t={s['t']:+5.2f}  wins={s['wins']}/{s['n']}  "
        f"95% CI wins in [{s['ci_lo']:.2f},{s['ci_hi']:.2f}]"
    )


def gate_pass(s):
    if s is None:
        return False
    return s["mean"] >= GATE_DELTA_PP and s["dz"] > GATE_DZ and s["ci_lo"] > 0.5


def main():
    seeds_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SEEDS_DIR
    if not seeds_dir.is_dir():
        raise SystemExit(f"No such seeds dir: {seeds_dir}")

    data = {c: load_cond(seeds_dir, c) for c in CONDS}

    for c in CONDS:
        print(f"{c:22s} {sorted(data[c].keys())}")

    print("\n--- per-condition means ---")
    for c, d in data.items():
        if d:
            vals = list(d.values())
            print(
                f"  {c:20s}  n={len(vals):2d}  mean={statistics.mean(vals):.2f}  "
                f"σ={statistics.stdev(vals) if len(vals) > 1 else 0:.2f}"
            )

    print("\n--- paired Δ vs pixel_baseline ---")
    pix = data["pixel_baseline"]
    for treat in ("progwd_abs10k", "pixcur_abs10k"):
        paired = sorted(set(pix).intersection(data[treat]))
        deltas = [data[treat][s] - pix[s] for s in paired]
        stats = paired_stats(deltas)
        print(format_row(treat + " − pixel", stats))
        print(f"    gate PASS: {gate_pass(stats)}")

    print("\n--- paired Δ progwd vs pixcur ---")
    paired = sorted(set(data["progwd_abs10k"]).intersection(data["pixcur_abs10k"]))
    deltas = [
        data["progwd_abs10k"][s] - data["pixcur_abs10k"][s] for s in paired
    ]
    print(format_row("progwd − pixcur", paired_stats(deltas)))


if __name__ == "__main__":
    main()
