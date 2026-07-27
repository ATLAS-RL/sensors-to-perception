"""Aggregate per-seed rbv2_xgboost cell results into the catalogue CSV +
per-optimiser summary statistics (mirroring the YAHPO LCBench aggregation in
the existing 16-cell rows of main.tex Table 2).

Inputs:
    tmp/rbv2_xgboost/yahpo_rbv2_xgboost_<instance>_<optimiser>/seed_<NNNN>/
        results.json + reevaluation.json + reevaluation_b.json

Outputs:
    figures/exp6_wc_rbv2_xgboost_cells.csv
        instance,optimiser,n_seeds,gap_mean,gap_ci_lo,gap_ci_hi,best_mean,
        sigma_search,sigma_reeval

    Per-optimiser summary printed to stdout:
        optimiser,across_instance_mean_gap,per_instance_min,per_instance_max
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent.parent
DATA_ROOT = PAPER_DIR / "tmp" / "rbv2_xgboost"
OUT = PAPER_DIR / "figures" / "exp6_wc_rbv2_xgboost_cells.csv"

INSTANCES = ["16", "31", "1067"]
OPTIMISERS = ["bayesian_opt", "cma_es", "ga", "random_search"]


def bootstrap_ci(values: list[float], n_boot: int = 10_000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI on the mean. Mirrors analyze_phase1.bootstrap_ci."""
    import numpy as np
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = arr[rng.integers(0, len(arr), size=(n_boot, len(arr)))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def per_seed_mean_gap(method_dir: Path) -> tuple[list[float], list[float]]:
    """Return (mean_gaps, best_fitnesses) across all seed_* subdirs."""
    gaps: list[float] = []
    bests: list[float] = []
    for seed_dir in sorted(method_dir.glob("seed_*")):
        a_path = seed_dir / "reevaluation.json"
        b_path = seed_dir / "reevaluation_b.json"
        r_path = seed_dir / "results.json"
        if not (a_path.exists() and b_path.exists() and r_path.exists()):
            continue
        gap_a = float(json.loads(a_path.read_text())["gap"])
        gap_b = float(json.loads(b_path.read_text())["gap"])
        gaps.append((gap_a + gap_b) / 2)
        bests.append(float(json.loads(r_path.read_text())["best_fitness"]))
    return gaps, bests


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    print(f"=== rbv2_xgboost cell catalogue (instances={INSTANCES} optimisers={OPTIMISERS}) ===")
    for inst in INSTANCES:
        for opt in OPTIMISERS:
            cell_dir = DATA_ROOT / f"yahpo_rbv2_xgboost_{inst}_{opt}"
            if not cell_dir.exists():
                print(f"  MISSING {cell_dir.name}", file=sys.stderr)
                continue
            gaps, bests = per_seed_mean_gap(cell_dir)
            if not gaps:
                print(f"  EMPTY {cell_dir.name}", file=sys.stderr)
                continue
            n = len(gaps)
            gap_mean = sum(gaps) / n
            ci_lo, ci_hi = bootstrap_ci(gaps, n_boot=10_000, alpha=0.05)
            best_mean = sum(bests) / n
            rows.append({
                "instance": inst,
                "optimiser": opt,
                "n_seeds": n,
                "gap_mean": f"{gap_mean:+.4f}",
                "gap_ci_lo": f"{ci_lo:+.4f}",
                "gap_ci_hi": f"{ci_hi:+.4f}",
                "best_mean": f"{best_mean:.4f}",
                "sigma_search": "0.02",
                "sigma_reeval": "0.02",
            })
            ci_excludes_zero = ci_lo > 0 or ci_hi < 0
            mark = "*" if ci_excludes_zero else " "
            print(f"  {mark} inst={inst:>5s} opt={opt:14s} n={n:2d} "
                  f"gap={gap_mean:+.4f} 95%CI[{ci_lo:+.4f}, {ci_hi:+.4f}] "
                  f"best_mean={best_mean:.3f}")

    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} cells to {OUT}")

    print("\n=== per-optimiser summary across 3 instances ===")
    print(f"{'optimiser':16s} mean_gap  min       max       n_cells_CI_excl_0")
    for opt in OPTIMISERS:
        opt_rows = [r for r in rows if r["optimiser"] == opt]
        if not opt_rows:
            continue
        gaps = [float(r["gap_mean"]) for r in opt_rows]
        ci_excl = sum(
            1 for r in opt_rows
            if float(r["gap_ci_lo"]) > 0 or float(r["gap_ci_hi"]) < 0
        )
        across = sum(gaps) / len(gaps)
        print(f"  {opt:16s} {across:+.4f}  {min(gaps):+.4f}  {max(gaps):+.4f}  "
              f"{ci_excl}/{len(opt_rows)}")

    n_cells_ci_excl = sum(
        1 for r in rows if float(r["gap_ci_lo"]) > 0 or float(r["gap_ci_hi"]) < 0
    )
    print(f"\nOverall: {n_cells_ci_excl} of {len(rows)} cells have 95% CI excluding zero")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
