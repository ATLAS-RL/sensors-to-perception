"""Coverage contest: paired vs contiguous reeval arms vs 30-seed ground truth.

For each top-k GA candidate in a cell, three reeval arms estimate the candidate's
winner's-curse-corrected fitness from a small number of fresh seeds:

  - paired      : offsets +10000/+20000 (+ the n=6 backfill +10001/+10002/+20001/
                  +20002 when present) -- two offset "anchors", sampled around.
  - contiguous  : a contiguous offset block +10000..+10005.
  - groundtruth : 30 fresh seeds +30000..+30029 (the reference truth).

Corrected fitness for a candidate is `orig_fitness - mean(gap)` over an arm's
seeds (equivalently `mean(reeval_fitness)`); we report it with a bootstrap 95%
CI. The ground-truth arm's 30-seed corrected fitness is the reference.

The contest, per arm (paired, contiguous), is:
  - coverage rate : fraction of candidates whose arm 95% CI contains the 30-seed
                    ground-truth corrected-fitness reference (calibration).
  - mean CI width : average width of the arm's 95% CI in percentage points
                    (precision / cost). A well-calibrated arm wins by covering at
                    the nominal rate with the *narrower* interval.

Reported per cell (reward, sensory) and pooled across cells.

Pure analysis: numpy + bootstrap, no training, no torch, no JAX.

Smoke path (default): runs against the closed reward-GA 3-candidate subset under
runs/2026-05-07_09-02_019-phase1-ga-groundtruth-30seed/, where paired (n>=2) and
groundtruth (n=30) exist for seeds 2345/1234/0456. The contiguous arm has no data
there yet, so it is reported as "no data" rather than failing -- exactly the
graceful-degradation the live Tier-B campaign needs while arms fill in.

Usage:
    python scripts/analyze_tierb_coverage.py                 # smoke: reward subset
    python scripts/analyze_tierb_coverage.py --cell reward   # full reward top-10
    python scripts/analyze_tierb_coverage.py --cell sensory  # full sensory top-10
    python scripts/analyze_tierb_coverage.py --cell both     # both + pooled
    python scripts/analyze_tierb_coverage.py --json out.json # also dump machine-readable
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REWARD_DIR = PROJECT_ROOT / "tmp" / "phase1-full" / "ga"
SENSORY_DIR = PROJECT_ROOT / "tmp" / "phase2" / "ga"

# Top-10 candidates per cell (best_fitness order; verified on disk).
REWARD_CANDIDATES = [2345, 5678, 123, 6666, 8888, 4567, 9999, 1234, 3456, 789]
SENSORY_CANDIDATES = [7, 99, 1618, 42, 1337, 314, 2026, 123, 456, 789]

# Closed-campaign smoke subset (these have full n=30 ground truth on disk).
SMOKE_REWARD_CANDIDATES = [2345, 1234, 456]

# Offset blocks. Output files written by reevaluate_single.py / the Tier-B driver.
PAIRED_FILES = ["reevaluation.json", "reevaluation_b.json"] + [
    f"paired_offset_{off}.json" for off in (10001, 10002, 20001, 20002)
]
CONTIGUOUS_OFFSETS = [10000, 10001, 10002, 10003, 10004, 10005]
GROUNDTRUTH_OFFSETS = list(range(30000, 30030))

N_BOOTSTRAP = 10_000
RNG_SEED = 20260531


def _load_record(path: Path) -> dict:
    raw = path.read_bytes().rstrip(b"\x00").decode("utf-8")
    return json.loads(raw)


def _bootstrap_mean_ci(
    values: np.ndarray, *, n_bootstrap: int, rng: np.random.Generator
) -> tuple[float, float, float]:
    n = len(values)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(values.mean())
    if n == 1:
        return mean, mean, mean
    indices = rng.integers(0, n, size=(n_bootstrap, n))
    samples = values[indices].mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return mean, float(lo), float(hi)


def _corrected_fitness(records: list[dict]) -> np.ndarray:
    """Per-seed corrected fitness = reeval_fitness (== orig_fitness - gap)."""
    return np.array([float(r["reeval_fitness"]) for r in records])


def _collect_arm(seed_dir: Path, arm: str) -> list[dict]:
    """Load the reeval records present on disk for one arm of one candidate."""
    if arm == "paired":
        names = PAIRED_FILES
    elif arm == "contiguous":
        names = [f"contiguous_offset_{off}.json" for off in CONTIGUOUS_OFFSETS]
        # +10000 is reused from reevaluation.json when no dedicated file exists.
        if not (seed_dir / "contiguous_offset_10000.json").exists():
            names = ["reevaluation.json"] + names[1:]
    elif arm == "groundtruth":
        names = [f"groundtruth_seed_{off}.json" for off in GROUNDTRUTH_OFFSETS]
    else:
        raise ValueError(f"unknown arm {arm!r}")
    return [_load_record(seed_dir / n) for n in names if (seed_dir / n).exists()]


def _arm_estimate(seed_dir: Path, arm: str, *, rng: np.random.Generator) -> dict:
    records = _collect_arm(seed_dir, arm)
    fit = _corrected_fitness(records)
    mean, lo, hi = _bootstrap_mean_ci(fit, n_bootstrap=N_BOOTSTRAP, rng=rng)
    return {
        "arm": arm,
        "n": len(fit),
        "mean": mean,
        "lo": lo,
        "hi": hi,
        "width": (hi - lo) if len(fit) >= 2 else float("nan"),
    }


def _covers(arm_est: dict, reference: float) -> bool | None:
    if arm_est["n"] < 2 or not np.isfinite(reference):
        return None
    return bool(arm_est["lo"] <= reference <= arm_est["hi"])


def _analyze_cell(cell: str, candidates: list[int], rng: np.random.Generator) -> dict:
    results_dir = REWARD_DIR if cell == "reward" else SENSORY_DIR
    per_candidate = []
    for cand_seed in candidates:
        seed_dir = results_dir / f"seed_{cand_seed:04d}"
        if not (seed_dir / "results.json").exists():
            print(f"[warn] {cell} seed {cand_seed:04d}: no results.json, skipped", file=sys.stderr)
            continue
        gt = _arm_estimate(seed_dir, "groundtruth", rng=rng)
        paired = _arm_estimate(seed_dir, "paired", rng=rng)
        contiguous = _arm_estimate(seed_dir, "contiguous", rng=rng)
        reference = gt["mean"]
        per_candidate.append(
            {
                "cell": cell,
                "seed": cand_seed,
                "groundtruth": gt,
                "paired": {**paired, "covers": _covers(paired, reference)},
                "contiguous": {**contiguous, "covers": _covers(contiguous, reference)},
                "reference": reference,
                "reference_n": gt["n"],
            }
        )
    return {"cell": cell, "per_candidate": per_candidate}


def _arm_summary(per_candidate: list[dict], arm: str) -> dict:
    covers = [c[arm]["covers"] for c in per_candidate if c[arm]["covers"] is not None]
    widths = [c[arm]["width"] for c in per_candidate if np.isfinite(c[arm]["width"])]
    n_eval = len(covers)
    coverage = (sum(covers) / n_eval) if n_eval else float("nan")
    mean_width = float(np.mean(widths)) if widths else float("nan")
    return {
        "arm": arm,
        "n_candidates_with_gt": n_eval,
        "n_covered": int(sum(covers)) if covers else 0,
        "coverage_rate": coverage,
        "mean_ci_width": mean_width,
    }


def _fmt_pct(x: float) -> str:
    return "  n/a " if not np.isfinite(x) else f"{x * 100:6.2f}"


def _fmt_rate(x: float) -> str:
    return " n/a " if not np.isfinite(x) else f"{x * 100:4.0f}%"


def _print_cell(cell_result: dict) -> None:
    cell = cell_result["cell"]
    rows = cell_result["per_candidate"]
    print(f"\n=== Cell: {cell} ({len(rows)} candidates) ===")
    header = (
        f"{'seed':>6} | {'gt(n)':>6} {'gt mean':>8} | "
        f"{'pd(n)':>5} {'paired CI (pp)':>22} {'cov':>4} | "
        f"{'ct(n)':>5} {'contig CI (pp)':>22} {'cov':>4}"
    )
    print(header)
    print("-" * len(header))
    for c in rows:
        gt, pd, ct = c["groundtruth"], c["paired"], c["contiguous"]

        def _ci(est: dict) -> str:
            if est["n"] < 2:
                return f"{'(n<2)':>22}"
            return f"[{_fmt_pct(est['lo'])},{_fmt_pct(est['hi'])}]"

        def _cov(est: dict) -> str:
            return "-" if est["covers"] is None else ("yes" if est["covers"] else "NO")

        print(
            f"{c['seed']:>6} | {gt['n']:>6} {_fmt_pct(gt['mean'])} | "
            f"{pd['n']:>5} {_ci(pd):>22} {_cov(pd):>4} | "
            f"{ct['n']:>5} {_ci(ct):>22} {_cov(ct):>4}"
        )

    for arm in ("paired", "contiguous"):
        s = _arm_summary(rows, arm)
        print(
            f"  [{cell}/{arm:>10}] coverage = {_fmt_rate(s['coverage_rate'])} "
            f"({s['n_covered']}/{s['n_candidates_with_gt']} candidates), "
            f"mean CI width = {_fmt_pct(s['mean_ci_width'])} pp"
        )


def _print_pooled(all_rows: list[dict]) -> None:
    print("\n=== Pooled across cells ===")
    for arm in ("paired", "contiguous"):
        s = _arm_summary(all_rows, arm)
        print(
            f"  [pooled/{arm:>10}] coverage = {_fmt_rate(s['coverage_rate'])} "
            f"({s['n_covered']}/{s['n_candidates_with_gt']} candidates), "
            f"mean CI width = {_fmt_pct(s['mean_ci_width'])} pp"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cell",
        choices=("reward", "sensory", "both", "smoke"),
        default="smoke",
        help="smoke (default): closed reward 3-candidate subset; or a full cell.",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Optional path to also write the machine-readable summary.",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(RNG_SEED)

    if args.cell == "smoke":
        plan = [("reward", SMOKE_REWARD_CANDIDATES)]
    elif args.cell == "reward":
        plan = [("reward", REWARD_CANDIDATES)]
    elif args.cell == "sensory":
        plan = [("sensory", SENSORY_CANDIDATES)]
    else:  # both
        plan = [("reward", REWARD_CANDIDATES), ("sensory", SENSORY_CANDIDATES)]

    cell_results = [_analyze_cell(cell, cands, rng) for cell, cands in plan]
    all_rows: list[dict] = []
    for cr in cell_results:
        _print_cell(cr)
        all_rows.extend(cr["per_candidate"])

    if len(cell_results) > 1:
        _print_pooled(all_rows)

    summary = {
        "mode": args.cell,
        "n_bootstrap": N_BOOTSTRAP,
        "rng_seed": RNG_SEED,
        "cells": [
            {
                "cell": cr["cell"],
                "n_candidates": len(cr["per_candidate"]),
                "paired": _arm_summary(cr["per_candidate"], "paired"),
                "contiguous": _arm_summary(cr["per_candidate"], "contiguous"),
                "per_candidate": cr["per_candidate"],
            }
            for cr in cell_results
        ],
        "pooled": {
            "paired": _arm_summary(all_rows, "paired"),
            "contiguous": _arm_summary(all_rows, "contiguous"),
        },
    }

    if args.json is not None:
        args.json.write_text(json.dumps(summary, indent=2, default=float))
        print(f"\n[wrote] {args.json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
