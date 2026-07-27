"""Per-method bootstrap 95% CIs on pre-correction and post-correction fitness.

Output: figures/exp6_wc_post_fitness_cis.csv with columns
    phase,method,n_seeds,
    pre_mean,pre_ci_lo,pre_ci_hi,
    post_mean,post_ci_lo,post_ci_hi

Used by Figure 1 Panel A whiskers (pre/post slope chart endpoints) on the
5-D reward space. Wraps `bootstrap_ci()` from
`exp-1-cross-space-optimizer-comparison/scripts/analyze_phase1.py:58` for
the same 10k-resample paired-bootstrap stratification used by gap CIs.

For each method on Phase 1 / Phase 2:
  - Pre-correction fitness: per-seed `best_fitness` from results.json.
  - Post-correction fitness: per-seed mean of reeval fitness across the two
    offsets when both exist, else the single available offset.

The arrays are paired by candidate (seed) but not jointly bootstrapped here,
the gap-CI script already covers paired Δ inference; this script supports the
independent endpoint CIs the figure wants.
"""

from __future__ import annotations

import os
import csv
import json
import sys
from pathlib import Path

ATLAS = Path(os.environ.get("ATLAS_ROOT", ""))
EXP1 = ATLAS / "exp-1-cross-space-optimizer-comparison"

sys.path.insert(0, str(EXP1 / "scripts"))

from analyze_phase1 import METHODS_ORDER, bootstrap_ci  # noqa: E402

# Phase1 also contains hyperband_tpe and bohb (added 2026-05-04 for AutoML 2026
# archival expansion). analyze_phase1.py is left unchanged so the original
# 7-method Phase 1 analysis stays reproducible; we extend the order locally instead.
PHASE1_METHODS = list(METHODS_ORDER) + ["hyperband_tpe", "bohb"]

YAHPO_INSTANCES = ["167190", "167181", "126025", "168329"]
YAHPO_OPTIMISERS = ["bayesian_opt", "cma_es", "ga", "random_search"]
YAHPO_CELLS = [f"yahpo_lcbench_{inst}_{opt}"
               for inst in YAHPO_INSTANCES for opt in YAHPO_OPTIMISERS]

PHASES = {
    "phase1_reward_5d": (EXP1 / "tmp" / "phase1-full", PHASE1_METHODS),
    "phase2_sensory_13d": (EXP1 / "tmp" / "phase2", list(METHODS_ORDER)),
    "yahpo_lcbench_8d": (EXP1 / "tmp" / "phase1-full", YAHPO_CELLS),
}

OUT = Path(__file__).resolve().parent.parent / "figures" / "exp6_wc_post_fitness_cis.csv"


def per_seed_pre_post(method_dir: Path) -> tuple[list[float], list[float]]:
    """Return (pre_array, post_array) per seed.

    pre = `best_fitness` from results.json.
    post = mean reeval fitness over all protocol reeval reads (the two
    sub-seed-0 offset reads plus the ``paired_offset_*`` sub-seed-1/2 reads).
    """
    pre: list[float] = []
    post: list[float] = []
    for seed_dir in sorted(method_dir.glob("seed_*")):
        rj = seed_dir / "results.json"
        if not rj.exists():
            continue
        d = json.loads(rj.read_text())
        if d.get("best_fitness") is None:
            continue
        read_paths = [seed_dir / "reevaluation.json", seed_dir / "reevaluation_b.json"]
        read_paths += sorted(seed_dir.glob("paired_offset_*.json"))
        reeval_reads = [float(json.loads(p.read_text())["reeval_fitness"])
                        for p in read_paths if p.exists()]
        if not reeval_reads:
            continue
        pre.append(float(d["best_fitness"]))
        post.append(sum(reeval_reads) / len(reeval_reads))
    return pre, post


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for phase_label, (root, methods) in PHASES.items():
        if not root.exists():
            print(f"[skip] {phase_label}: {root} not found", file=sys.stderr)
            continue
        for method in methods:
            method_dir = root / method
            if not method_dir.exists():
                continue
            pre, post = per_seed_pre_post(method_dir)
            if not pre or not post:
                continue
            n = len(pre)
            pre_mean = sum(pre) / n
            post_mean = sum(post) / n
            pre_lo, pre_hi = bootstrap_ci(pre, n_boot=10_000, alpha=0.05)
            post_lo, post_hi = bootstrap_ci(post, n_boot=10_000, alpha=0.05)
            rows.append({
                "phase": phase_label,
                "method": method,
                "n_seeds": n,
                "pre_mean": f"{pre_mean:.4f}",
                "pre_ci_lo": f"{pre_lo:.4f}",
                "pre_ci_hi": f"{pre_hi:.4f}",
                "post_mean": f"{post_mean:.4f}",
                "post_ci_lo": f"{post_lo:.4f}",
                "post_ci_hi": f"{post_hi:.4f}",
            })
            print(f"[ok] {phase_label:20s} {method:18s} n={n:2d} "
                  f"pre={pre_mean:.4f} [{pre_lo:.4f},{pre_hi:.4f}]  "
                  f"post={post_mean:.4f} [{post_lo:.4f},{post_hi:.4f}]")

    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "phase", "method", "n_seeds",
            "pre_mean", "pre_ci_lo", "pre_ci_hi",
            "post_mean", "post_ci_lo", "post_ci_hi",
        ])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
