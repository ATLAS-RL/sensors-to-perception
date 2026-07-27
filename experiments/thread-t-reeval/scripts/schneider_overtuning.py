"""Schneider 2025 overtuning measure on YAHPO LCBench, head-to-head with paired-offset.

Schneider et al. 2025 define overtuning at trajectory step t as

    ott_t = max_{t' <= t} test(lambda*_{t'}) - test(lambda*_t)

(in accuracy form; equivalently, test_error(lambda*_t) - min_{t' <= t} test_error(...) in
the original error-form definition). lambda*_t is the incumbent (best-validation
candidate) at step t; ott_t measures how much test fitness has degraded relative
to the best test-performing incumbent observed so far in the trajectory.

Paired-offset's Delta_paired measures something different: how much the final
incumbent's search-phase fitness over-states its reeval fitness. Both are
selection-bias diagnostics; Schneider asks *when during the trajectory* the
incumbent diverges from the test-optimum, paired-offset asks *how much* the
post-search reported mean over-states the true mean.

This script computes both for the YAHPO LCBench instance 167190 cells (already
catalogued in figures/exp6_wc_gap_cis.csv at rows yahpo_lcbench_8d_*) and emits
a per-optimiser comparison CSV.

Reconstruction trick. The YAHPO LCBench surrogate is deterministic; train-run
variance is simulated by injecting seed-conditioned Gaussian noise (sigma=0.02)
on top of the surrogate output (run_yahpo_cell.py:64). The noise seed scheme
is `noise_seed = search_seed * 100_000 + trial_number` for search and
`+ offset + k` for reeval. To compute *test* fitness for any historical
incumbent, we recover the deterministic surrogate value by subtracting the
known search-phase noise sample, then add a fresh test-phase noise sample
drawn from a disjoint offset (default +30_000 to avoid collision with the
+10_000 / +20_000 reeval offsets).

Output: figures/exp6_wc_schneider_ott.csv with columns
    optimiser, n_seeds, mean_delta_paired_pp, mean_ott_T_pp,
    delta_ci_lo_pp, delta_ci_hi_pp, ott_ci_lo_pp, ott_ci_hi_pp
"""

from __future__ import annotations

import os
import csv
import json
import sys
from pathlib import Path

import numpy as np

# ATLAS_ROOT is the workspace dir holding the experiment sub-projects; if unset,
# infer it as the grandparent of this repo (scripts/ -> repo -> workspace), so the
# script runs from a checkout without extra configuration (mirrors
# holm_bonferroni_grid.py).
_env_root = os.environ.get("ATLAS_ROOT", "")
ATLAS = Path(_env_root) if _env_root else Path(__file__).resolve().parents[2]
EXP1 = ATLAS / "exp-1-cross-space-optimizer-comparison"
PHASE_ROOT = EXP1 / "tmp" / "phase1-full"
OUT = Path(__file__).resolve().parent.parent / "figures" / "exp6_wc_schneider_ott.csv"

INSTANCE = "167190"
OPTIMISERS = ["bayesian_opt", "ga", "cma_es", "random_search"]
OPTIMISER_LABEL = {
    "bayesian_opt": "BO-TPE",
    "ga": "GA",
    "cma_es": "CMA-ES",
    "random_search": "Random Search",
}
SIGMA = 0.02
TEST_OFFSET = 30_000


def reconstruct_test_fitness(
    search_fitness: float,
    search_seed: int,
    trial_index: int,
    sigma: float = SIGMA,
    test_offset: int = TEST_OFFSET,
) -> float:
    """Recover the surrogate value via the documented noise scheme, then resample noise.

    The recovered surrogate value is exact away from the [0, 1] clip boundary;
    near the boundary the recovery is approximate but the YAHPO LCBench
    val_accuracy values are typically in (0.4, 0.95) so the clip rarely activates.
    """
    search_noise_seed = search_seed * 100_000 + trial_index
    search_noise = np.random.default_rng(search_noise_seed).normal(0.0, sigma)
    raw = float(np.clip(search_fitness - search_noise, 0.0, 1.0))
    test_noise_seed = search_seed * 100_000 + test_offset + trial_index
    test_noise = np.random.default_rng(test_noise_seed).normal(0.0, sigma)
    return float(np.clip(raw + test_noise, 0.0, 1.0))


def cell_metrics(cell_dir: Path) -> tuple[float, float]:
    """Compute (Delta_paired, ott_T) for one (instance, optimiser, seed) cell.

    Delta_paired comes from the cached reeval JSONs (mean of the two offset means).
    ott_T is the trajectory's max test-fitness minus the final incumbent's test
    fitness.
    """
    results = json.loads((cell_dir / "results.json").read_text())
    reeval_a = json.loads((cell_dir / "reevaluation.json").read_text())
    reeval_b = json.loads((cell_dir / "reevaluation_b.json").read_text())

    search_seed = int(results["seed"])
    history = results["history"]
    best_fitness = float(results["best_fitness"])
    reeval_fitness = (float(reeval_a["reeval_fitness"]) + float(reeval_b["reeval_fitness"])) / 2.0
    delta_paired = best_fitness - reeval_fitness

    incumbent_test = []
    incumbent_val = -float("inf")
    incumbent_idx = -1
    for entry in history:
        i = int(entry["i"]) - 1  # zero-indexed trial number
        val = float(entry["fitness"])
        if val > incumbent_val:
            incumbent_val = val
            incumbent_idx = i
        # test fitness of the CURRENT incumbent (not the entry itself)
        incumbent_entry = history[incumbent_idx]
        test_fit = reconstruct_test_fitness(
            float(incumbent_entry["fitness"]),
            search_seed,
            int(incumbent_entry["i"]) - 1,
        )
        incumbent_test.append(test_fit)

    ott_T = max(incumbent_test) - incumbent_test[-1]
    return delta_paired, ott_T


def bootstrap_mean_ci(
    values: list[float], n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    n = len(arr)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = float(arr[idx].mean())
    mean = float(arr.mean())
    lo = float(np.percentile(boots, 100 * alpha / 2))
    hi = float(np.percentile(boots, 100 * (1 - alpha / 2)))
    return mean, lo, hi


def main() -> int:
    rows: list[dict] = []

    for optimiser in OPTIMISERS:
        opt_dir = PHASE_ROOT / f"yahpo_lcbench_{INSTANCE}_{optimiser}"
        if not opt_dir.exists():
            print(f"[skip] {opt_dir} does not exist")
            continue

        deltas: list[float] = []
        otts: list[float] = []
        for seed_dir in sorted(opt_dir.glob("seed_*")):
            if not (seed_dir / "results.json").exists():
                continue
            if not (seed_dir / "reevaluation.json").exists():
                continue
            if not (seed_dir / "reevaluation_b.json").exists():
                continue
            d, o = cell_metrics(seed_dir)
            deltas.append(d)
            otts.append(o)

        if not deltas:
            print(f"[skip] {optimiser}: no cells with full reeval")
            continue

        d_mean, d_lo, d_hi = bootstrap_mean_ci(deltas, seed=42)
        o_mean, o_lo, o_hi = bootstrap_mean_ci(otts, seed=42)

        # Convert to percentage points; YAHPO val_accuracy is on [0, 1].
        rows.append(
            {
                "optimiser": OPTIMISER_LABEL[optimiser],
                "n_seeds": len(deltas),
                "mean_delta_paired_pp": f"{100 * d_mean:+.2f}",
                "delta_ci_lo_pp": f"{100 * d_lo:+.2f}",
                "delta_ci_hi_pp": f"{100 * d_hi:+.2f}",
                "mean_ott_T_pp": f"{100 * o_mean:+.2f}",
                "ott_ci_lo_pp": f"{100 * o_lo:+.2f}",
                "ott_ci_hi_pp": f"{100 * o_hi:+.2f}",
            }
        )
        print(
            f"[ok] {OPTIMISER_LABEL[optimiser]:14s} n={len(deltas):2d} "
            f"Delta_paired={100*d_mean:+5.2f} pp [{100*d_lo:+5.2f}, {100*d_hi:+5.2f}]   "
            f"ott_T={100*o_mean:+5.2f} pp [{100*o_lo:+5.2f}, {100*o_hi:+5.2f}]"
        )

    if not rows:
        print(
            f"[fatal] no YAHPO LCBench {INSTANCE} cells with full reeval found under "
            f"{PHASE_ROOT}. Set ATLAS_ROOT to a workspace clone with the phase1-full "
            f"data. Refusing to overwrite the committed {OUT.name} with empty output.",
            file=sys.stderr,
        )
        return 1

    fieldnames = [
        "optimiser",
        "n_seeds",
        "mean_delta_paired_pp",
        "delta_ci_lo_pp",
        "delta_ci_hi_pp",
        "mean_ott_T_pp",
        "ott_ci_lo_pp",
        "ott_ci_hi_pp",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
