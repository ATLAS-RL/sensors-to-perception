"""Holm-corrected Welch pairwise tests on Crafter and MinAtar/Breakout cross-substrate retrains.

Mirrors `procgen_pairwise.py` but for the two substrates whose n=5 baselines were
boosted to n=15 in the 2026-05-09 boost campaign. Crafter retrains live in the
legacy `tmp/phase2/<method>/seed_<src>/crossenv_crafter_seed_<NNNN>.json` layout
(both n=5 baseline seeds 1-5 and n=10 boost seeds 6-15 land in the same path
naming because `crossenv_single.py` writes next to the input JSON when no
`--output-dir` is given). MinAtar retrains live under the existing Phase 3
campaign at `runs/<phase3-campaign>/seeds/minatar_breakout_<method>_seed_<NNNN>/results.json`.

Outputs:
  figures/exp6_wc_crafter_pairwise.csv
  figures/exp6_wc_minatar_pairwise.csv

Each CSV has the same schema as exp6_wc_procgen_pairwise.csv.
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
PHASE3_CAMPAIGN = "2026-05-03_16-23_016-phase3-cross-substrate-minatar-procgen"
OUT_DIR = Path(__file__).resolve().parent.parent / "figures"

METHOD_LABEL = {
    "extrinsic_only": "Extrinsic Only",
    "random_search": "Random Search",
    "ga": "GA",
    "cma_es": "CMA-ES",
    "bayesian_opt": "BO-TPE",
}
METHODS = ["random_search", "extrinsic_only", "ga", "cma_es", "bayesian_opt"]


def load_crafter_fits(method: str) -> list[float]:
    pattern = str(EXP1 / "tmp" / "phase2" / method / "seed_*"
                   / "crossenv_crafter_seed_*.json")
    fits: list[float] = []
    for f in sorted(glob.glob(pattern)):
        d = json.loads(Path(f).read_text())
        fits.append(float(d["crossenv_fitness"]))
    return fits


def load_minatar_fits(method: str) -> list[float]:
    pattern = str(EXP1 / "runs" / PHASE3_CAMPAIGN / "seeds"
                   / f"minatar_breakout_{method}_seed_*" / "results.json")
    fits: list[float] = []
    for f in sorted(glob.glob(pattern)):
        d = json.loads(Path(f).read_text())
        fits.append(float(d["crossenv_fitness"]))
    return fits


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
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
    m = len(raw_p)
    order = sorted(range(m), key=lambda i: raw_p[i])
    holm = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        adj = raw_p[i] * (m - rank)
        running_max = max(running_max, adj)
        holm[i] = min(1.0, running_max)
    return holm


def run_pairwise(substrate_name: str, fits_by_method: dict[str, np.ndarray], out_path: Path) -> bool:
    """Compute and write the pairwise grid for one substrate.

    Returns True if a CSV was written, False if there were no testable pairs (in
    which case the committed CSV is left untouched).
    """
    pairs = list(combinations(METHODS, 2))
    raw_p: list[float] = []
    rows_partial: list[dict] = []
    for a, b in pairs:
        va, vb = fits_by_method[a], fits_by_method[b]
        if len(va) < 2 or len(vb) < 2:
            print(f"[skip] {substrate_name} {a}-vs-{b}: insufficient samples (n_a={len(va)}, n_b={len(vb)})")
            continue
        _, p = stats.ttest_ind(va, vb, equal_var=False)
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

    if not rows_partial:
        print(
            f"[fatal] {substrate_name}: no testable method pairs (no per-seed "
            f"fitness found under {EXP1}). Set ATLAS_ROOT to a workspace clone. "
            f"Refusing to overwrite the committed {out_path.name} with empty output.",
            file=sys.stderr,
        )
        return False

    holm = holm_correct(raw_p)
    for row, h in zip(rows_partial, holm):
        row["holm_p"] = h
    rows_partial.sort(key=lambda r: r["raw_p"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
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

    print(f"\n=== {substrate_name} ===")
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
    print(f"  {cleared} of {len(rows_partial)} pairs clear Holm at alpha = 0.05")
    print(f"  Wrote {len(rows_partial)} rows to {out_path}")
    return True


def main() -> int:
    crafter_fits = {m: np.asarray(load_crafter_fits(m), dtype=float) for m in METHODS}
    minatar_fits = {m: np.asarray(load_minatar_fits(m), dtype=float) for m in METHODS}

    print("Per-method sample counts:")
    print(f"  {'method':18s}  {'crafter':>8s}  {'minatar':>8s}")
    for m in METHODS:
        print(f"  {METHOD_LABEL[m]:18s}  {len(crafter_fits[m]):>8d}  {len(minatar_fits[m]):>8d}")

    wrote_crafter = run_pairwise("Crafter", crafter_fits, OUT_DIR / "exp6_wc_crafter_pairwise.csv")
    wrote_minatar = run_pairwise(
        "MinAtar/Breakout", minatar_fits, OUT_DIR / "exp6_wc_minatar_pairwise.csv"
    )
    if not (wrote_crafter and wrote_minatar):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
