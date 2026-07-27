"""Paired analysis for the 2026-07-12 fixedcentre-recentre campaign (audit F3).

Two pre-declared contrasts (see run.md), both paired by seed over the 15
pre-registered seeds:

  1. headline:   corrected fixed_centre (this campaign) vs prescribed_t9 (2026-06-20)
  2. bug effect: corrected fixed_centre vs old tile-32 fixed_centre (2026-06-20)

Usage: .venv/bin/python runs/2026-07-12_11-45_fixedcentre-recentre/analyze_recentre.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from scipy import stats as sps

from atlas_commons.stats import bootstrap_ci, cohens_d_hedges, paired_wilcoxon

OLD = REPO_ROOT / "runs" / "2026-06-20_01-40_slice02-crafter-crossenv" / "seeds"
NEW = REPO_ROOT / "runs" / "2026-07-12_11-45_fixedcentre-recentre" / "seeds"
SEEDS = [42, 123, 456, 789, 1337, 2026, 7, 99, 314, 1618, 2718, 161, 8128, 5040, 496]


def load(seeds_dir: Path, arm: str) -> dict[int, float]:
    out: dict[int, float] = {}
    for rp in sorted(seeds_dir.glob(f"{arm}_seed_*/results.json")):
        with rp.open() as f:
            d = json.load(f)
        out[int(d["seed"])] = float(d["eval_success_rate"])
    return out


def contrast(name: str, a: dict[int, float], b: dict[int, float]) -> dict:
    """Paired stats for (a - b) over the pre-registered seed list."""
    seeds = [s for s in SEEDS if s in a and s in b]
    av = np.array([a[s] for s in seeds])
    bv = np.array([b[s] for s in seeds])
    diff = av - bv
    lo, hi = bootstrap_ci(diff)  # BCa 95% CI on the paired-diff mean
    _, w_p = paired_wilcoxon(av, bv)
    _, t_p = sps.ttest_rel(av, bv)
    wins = int((diff > 0).sum())
    losses = int((diff < 0).sum())
    ties = int((diff == 0).sum())
    sign_p = float(sps.binomtest(wins, wins + losses, 0.5).pvalue) if wins + losses else 1.0
    return {
        "contrast": name,
        "n": len(seeds),
        "mean_a": float(av.mean()),
        "sd_a": float(av.std(ddof=1)),
        "mean_b": float(bv.mean()),
        "sd_b": float(bv.std(ddof=1)),
        "paired_diff": float(diff.mean()),
        "bca_ci": [float(lo), float(hi)],
        "hedges_g": float(cohens_d_hedges(av, bv)),
        "wilcoxon_p": float(w_p),
        "paired_t_p": float(t_p),
        "wins_a": wins,
        "ties": ties,
        "sign_test_p": sign_p,
    }


def main() -> None:
    presc = load(OLD, "prescribed_t9")
    fc_old = load(OLD, "fixed_centre")
    fc_new = load(NEW, "fixed_centre")
    print(f"loaded: prescribed n={len(presc)}, fixed_old n={len(fc_old)}, fixed_new n={len(fc_new)}")
    results = [
        contrast("prescribed_t9 - fixed_centre_corrected (headline)", presc, fc_new),
        contrast("fixed_centre_corrected - fixed_centre_tile32 (bug effect)", fc_new, fc_old),
    ]
    out = Path(__file__).parent / "analysis.json"
    with out.open("w") as f:
        json.dump(results, f, indent=2)
    for r in results:
        print(json.dumps(r, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
