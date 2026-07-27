"""Per-method 95% bootstrap CIs on Crafter cross-substrate retrain.

Replaces the `mean ± std` reporting in `tab:crafter` with stratified
paired bootstrap intervals consistent with the rest of the paper.

Source: `exp-1/tmp/phase2/<method>/seed_NNNN/crossenv_crafter_seed_*.json`
where `<method>/seed_NNNN` identifies the top paired-reeval chromosome
per method that was retrained on Crafter at 5 fresh seeds (1-5).

Output: figures/exp6_wc_crafter_cis.csv with columns
    method, n_seeds, crafter_mean, ci_lo, ci_hi
"""

from __future__ import annotations

import os
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

ATLAS = Path(os.environ.get("ATLAS_ROOT", ""))
EXP1 = ATLAS / "exp-1-cross-space-optimizer-comparison"
OUT = Path(__file__).resolve().parent.parent / "figures" / "exp6_wc_crafter_cis.csv"

sys.path.insert(0, str(EXP1 / "scripts"))
from analyze_phase1 import bootstrap_ci  # noqa: E402

METHOD_LABEL = {
    "extrinsic_only": "Extrinsic Only",
    "random_search": "Random Search",
    "ga": "Genetic algorithm",
    "cma_es": "CMA-ES",
    "bayesian_opt": "BO-TPE",
}
ORDER = ["random_search", "extrinsic_only", "ga", "cma_es", "bayesian_opt"]


def per_method_crafter_fits(method: str) -> list[float]:
    pattern = str(EXP1 / "tmp" / "phase2" / method / "seed_*"
                   / "crossenv_crafter_seed_*.json")
    fits: list[float] = []
    for f in sorted(glob.glob(pattern)):
        d = json.loads(Path(f).read_text())
        fits.append(float(d["crossenv_fitness"]))
    return fits


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    rng = np.random.default_rng(0)
    for method in ORDER:
        fits = per_method_crafter_fits(method)
        if not fits:
            print(f"[skip] {method}", file=sys.stderr)
            continue
        mean = float(np.mean(fits))
        ci_lo, ci_hi = bootstrap_ci(fits, n_boot=10_000, alpha=0.05, rng=rng)
        rows.append({
            "method": METHOD_LABEL[method],
            "n_seeds": len(fits),
            "crafter_mean": f"{mean:.4f}",
            "ci_lo": f"{ci_lo:.4f}",
            "ci_hi": f"{ci_hi:.4f}",
        })
        print(f"[ok] {METHOD_LABEL[method]:18s} n={len(fits)} "
              f"crafter_mean={mean:.4f} 95% CI [{ci_lo:.4f}, {ci_hi:.4f}]")

    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "n_seeds",
                                           "crafter_mean", "ci_lo", "ci_hi"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
