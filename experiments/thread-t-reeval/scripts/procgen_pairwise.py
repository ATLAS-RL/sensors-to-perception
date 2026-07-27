"""Holm-corrected Welch pairwise tests on Procgen-Coinrun cross-substrate retrains.

Replaces the §5 "deferred formal pairwise testing" hedge with concrete p-values
on the 10 unordered method pairs. Reads the same per-seed JSONs that back
`tab:cross-substrate` (5 methods x 5 seeds = 25 retrains, 2M-environment-step
horizon campaign).

Output: figures/exp6_wc_procgen_pairwise.csv with columns
    method_a, method_b, mean_a, mean_b, mean_diff,
    hedges_g, raw_p, holm_p, n_a, n_b
"""

from __future__ import annotations

import os
import csv
import glob
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

# ATLAS_ROOT is the workspace dir holding the experiment sub-projects; if unset,
# infer it as the grandparent of this repo (scripts/ -> repo -> workspace), so the
# script runs from a checkout without extra configuration (mirrors
# holm_bonferroni_grid.py).
_env_root = os.environ.get("ATLAS_ROOT", "")
ATLAS = Path(_env_root) if _env_root else Path(__file__).resolve().parents[2]
EXP1 = ATLAS / "exp-1-cross-space-optimizer-comparison"
CAMPAIGNS = [
    "2026-05-05_20-15_018-procgen-extended-2m-horizon",  # n=5 base (seeds 1-5)
    "2026-05-07_19-17_019-procgen-n15-boost-2m",         # n=10 boost (seeds 6-15)
]
OUT = Path(__file__).resolve().parent.parent / "figures" / "exp6_wc_procgen_pairwise.csv"

METHOD_LABEL = {
    "extrinsic_only": "Extrinsic Only",
    "random_search": "Random Search",
    "ga": "GA",
    "cma_es": "CMA-ES",
    "bayesian_opt": "BO-TPE",
}
METHODS = ["random_search", "extrinsic_only", "ga", "cma_es", "bayesian_opt"]


def load_fits(method: str) -> list[float]:
    fits: list[float] = []
    for campaign in CAMPAIGNS:
        pattern = str(EXP1 / "runs" / campaign / "seeds"
                      / f"procgen_coinrun_{method}_seed_*" / "results.json")
        for f in sorted(glob.glob(pattern)):
            d = json.loads(Path(f).read_text())
            fits.append(float(d["crossenv_fitness"]))
    return fits


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    """Hedges' g with small-sample bias correction."""
    n_a, n_b = len(a), len(b)
    var_a = float(np.var(a, ddof=1)) if n_a > 1 else 0.0
    var_b = float(np.var(b, ddof=1)) if n_b > 1 else 0.0
    pooled = ((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2)
    if pooled <= 0.0:
        return float("nan")
    s_pooled = pooled ** 0.5
    d = (float(np.mean(a)) - float(np.mean(b))) / s_pooled
    df = n_a + n_b - 2
    correction = 1.0 - 3.0 / (4.0 * df - 1.0)
    return d * correction


def holm_correct(raw_p: list[float]) -> list[float]:
    """Holm-Bonferroni step-down correction with monotonicity."""
    m = len(raw_p)
    order = sorted(range(m), key=lambda i: raw_p[i])
    holm = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        adj = raw_p[i] * (m - rank)
        running_max = max(running_max, adj)
        holm[i] = min(1.0, running_max)
    return holm


def main() -> int:
    fits_by_method = {m: np.asarray(load_fits(m), dtype=float) for m in METHODS}
    for m, vals in fits_by_method.items():
        if len(vals) == 0:
            print(
                f"[fatal] {m}: no per-seed fitness values found under {EXP1}. "
                f"Set ATLAS_ROOT to a workspace clone with the Procgen campaigns. "
                f"Refusing to overwrite the committed {OUT.name} with empty output.",
                file=sys.stderr,
            )
            return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)

    pairs = list(combinations(METHODS, 2))
    raw_p: list[float] = []
    rows_partial: list[dict] = []
    for a, b in pairs:
        va, vb = fits_by_method[a], fits_by_method[b]
        t_stat, p = stats.ttest_ind(va, vb, equal_var=False)
        g = hedges_g(va, vb)
        rows_partial.append({
            "method_a": METHOD_LABEL[a],
            "method_b": METHOD_LABEL[b],
            "n_a": len(va),
            "n_b": len(vb),
            "mean_a": float(np.mean(va)),
            "mean_b": float(np.mean(vb)),
            "mean_diff": float(np.mean(va) - np.mean(vb)),
            "hedges_g": g,
            "raw_p": float(p),
        })
        raw_p.append(float(p))

    holm = holm_correct(raw_p)
    for row, h in zip(rows_partial, holm):
        row["holm_p"] = h

    rows_partial.sort(key=lambda r: r["raw_p"])

    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "method_a", "method_b", "n_a", "n_b",
            "mean_a", "mean_b", "mean_diff",
            "hedges_g", "raw_p", "holm_p",
        ])
        w.writeheader()
        for row in rows_partial:
            w.writerow({
                "method_a": row["method_a"],
                "method_b": row["method_b"],
                "n_a": row["n_a"],
                "n_b": row["n_b"],
                "mean_a": f"{row['mean_a']:.4f}",
                "mean_b": f"{row['mean_b']:.4f}",
                "mean_diff": f"{row['mean_diff']:+.4f}",
                "hedges_g": f"{row['hedges_g']:+.3f}",
                "raw_p": f"{row['raw_p']:.4f}",
                "holm_p": f"{row['holm_p']:.4f}",
            })

    print(f"  {'A':18s} {'B':18s} {'mean_a':>8s} {'mean_b':>8s} "
          f"{'diff':>8s} {'g':>7s} {'raw_p':>8s} {'holm_p':>8s}")
    cleared = 0
    for row in rows_partial:
        marker = " *" if row["holm_p"] < 0.05 else "  "
        if row["holm_p"] < 0.05:
            cleared += 1
        print(f"  {row['method_a']:18s} {row['method_b']:18s} "
              f"{row['mean_a']:8.4f} {row['mean_b']:8.4f} "
              f"{row['mean_diff']:+8.4f} {row['hedges_g']:+7.3f} "
              f"{row['raw_p']:8.4f} {row['holm_p']:8.4f}{marker}")
    print(f"\n{cleared} of {len(rows_partial)} pairs clear Holm at alpha = 0.05")
    print(f"Wrote {len(rows_partial)} rows to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
