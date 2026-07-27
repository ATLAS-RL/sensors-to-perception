"""Bootstrap 95% CIs for c_family and c_{family, paradigm} slope-through-origin.

Companion to predictive_model.py. The point estimates are written by
predictive_model.py to figures/exp6_wc_predictive_fit.csv (M_unit per-family)
and figures/exp6_wc_predictive_fit_2coef.csv (M_2coef per (family, paradigm)).
This script attaches percentile bootstrap CIs to each coefficient by
resampling the cells in each bucket WITH REPLACEMENT 10,000 times, refitting
the slope-through-origin on each resample, and reporting [2.5, 97.5] percentile
intervals.

Singleton buckets (BOHB pixel-RL, Grid pixel-RL, CMA-ES pixel-RL for M_unit
fall through; for M_2coef these and others count) produce degenerate bootstraps
where every resample of size 1 returns the original point. We mark these with
n_cells=1 and report [c, c]; the prose treats them as point estimates.

Output: figures/exp6_wc_c_family_bootstrap_cis.csv with columns
    model, family, paradigm, n_cells, c_point, c_ci_lo, c_ci_hi
where `paradigm` is empty for M_unit rows.

Reuses load_data() and the slope-through-origin estimator from
predictive_model.py.
"""

from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT_SEED = 20260529


def stable_seed(*parts) -> int:
    """Deterministic per-bucket seed.

    Python's built-in hash() of a tuple of strings is salted per process
    (PYTHONHASHSEED), so it produced non-reproducible bootstrap CIs across
    runs. We derive a fixed 32-bit seed from a SHA-256 of the bucket key
    combined with a pinned root seed instead, matching the fixed-seed
    discipline used by synthetic_validation.py.
    """
    key = "|".join([str(ROOT_SEED), *map(str, parts)])
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")

PAPER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PAPER / "scripts"))

from predictive_model import load_data  # noqa: E402

OUT = PAPER / "figures" / "exp6_wc_c_family_bootstrap_cis.csv"

N_BOOT = 10_000
ALPHA = 0.05


def slope_through_origin(rows: list[dict]) -> float:
    """Least-squares slope of gap on (sigma_reeval * sqrt(2 log B)), no intercept."""
    x = np.array([r["sigma_reeval"] * np.sqrt(2 * np.log(r["B"])) for r in rows])
    y = np.array([r["gap"] for r in rows])
    return float((x * y).sum() / (x * x).sum())


def bootstrap_slope_ci(
    rows: list[dict], n_boot: int = N_BOOT, alpha: float = ALPHA, seed: int = 0
) -> tuple[float, float, float]:
    """Bootstrap percentile CI for slope_through_origin on a bucket of cells.

    Returns (c_point, c_ci_lo, c_ci_hi). For n_cells == 1 the CI collapses to
    (c, c, c); the caller flags this with n_cells.
    """
    n = len(rows)
    c_point = slope_through_origin(rows)
    if n <= 1:
        return c_point, c_point, c_point
    rng = np.random.default_rng(seed)
    x = np.array([r["sigma_reeval"] * np.sqrt(2 * np.log(r["B"])) for r in rows])
    y = np.array([r["gap"] for r in rows])
    idx = rng.integers(0, n, size=(n_boot, n))
    xb, yb = x[idx], y[idx]
    num = (xb * yb).sum(axis=1)
    den = (xb * xb).sum(axis=1)
    slopes = num / den
    lo = float(np.percentile(slopes, 100 * alpha / 2))
    hi = float(np.percentile(slopes, 100 * (1 - alpha / 2)))
    return c_point, lo, hi


def main() -> int:
    cells = load_data()
    print(f"n = {len(cells)} catalogue cells loaded")
    print(f"bootstrap n_boot={N_BOOT}, alpha={ALPHA}\n")

    rows: list[dict] = []

    # M_unit: per-family
    families = sorted({c["family"] for c in cells})
    print("M_unit (per-family slope CIs):")
    for fam in families:
        bucket = [c for c in cells if c["family"] == fam]
        c_pt, lo, hi = bootstrap_slope_ci(bucket, seed=stable_seed("M_unit", fam))
        rows.append({
            "model": "M_unit",
            "family": fam,
            "paradigm": "",
            "n_cells": len(bucket),
            "c_point": f"{c_pt:.3f}",
            "c_ci_lo": f"{lo:.3f}",
            "c_ci_hi": f"{hi:.3f}",
        })
        flag = " (singleton)" if len(bucket) == 1 else ""
        print(f"  c_{fam:8s} = {c_pt:.3f}  [{lo:.3f}, {hi:.3f}]  n={len(bucket)}{flag}")

    print()
    # M_2coef: per-(family, paradigm)
    keys = sorted({(c["family"], c["paradigm"]) for c in cells})
    print("M_2coef (per-(family, paradigm) slope CIs):")
    for fam, par in keys:
        bucket = [c for c in cells if c["family"] == fam and c["paradigm"] == par]
        c_pt, lo, hi = bootstrap_slope_ci(bucket, seed=stable_seed("M_2coef", fam, par))
        rows.append({
            "model": "M_2coef",
            "family": fam,
            "paradigm": par,
            "n_cells": len(bucket),
            "c_point": f"{c_pt:.3f}",
            "c_ci_lo": f"{lo:.3f}",
            "c_ci_hi": f"{hi:.3f}",
        })
        flag = " (singleton)" if len(bucket) == 1 else ""
        print(f"  c_{fam:8s} {par:11s} = {c_pt:.3f}  [{lo:.3f}, {hi:.3f}]  n={len(bucket)}{flag}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["model", "family", "paradigm", "n_cells",
                        "c_point", "c_ci_lo", "c_ci_hi"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} bootstrap-CI rows to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
