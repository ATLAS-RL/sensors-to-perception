"""Compute per-(phase, method) bootstrap 95% CIs on winner's-curse gaps.

Output: figures/exp6_wc_gap_cis.csv with columns
    phase,method,n_seeds,gap_mean,gap_ci_lo,gap_ci_hi

Used by §2.3 (statistical battery), Figure 1 Panel A whiskers, and Table 1 ±CI column
of the AutoML 2026 main draft. Wraps `bootstrap_ci()` from
`exp-1-cross-space-optimizer-comparison/scripts/analyze_phase1.py:58` (production-tested
on per-method fitness arrays; here applied to per-method gap arrays).

Two cell families are computed:
  - Phase 1 / Phase 2 cells (n=10 candidates per cell): exp-1 5-D reward-weights and
    13-D sensory-schedules. Per-candidate mean_gap = (gap_a + gap_b)/2 when both
    offset passes exist, else the single available pass.
  - Smaller-sample catalogue cells (n=5 or n=3 candidates): exp-3 fovea, exp-6
    CFS-net-mask, exp-6 CFS-input-band, exp-4 learned-mask. Per-candidate gap is
    pre-computed in the source JSONs.

The `n_seeds` column counts candidates contributing to the bootstrap (not training
seeds). For cells with n < 10 the CI width reflects sample-size limits, not protocol
noise, flagged in the §3 catalogue caption.
"""

from __future__ import annotations

import os
import csv
import json
import sys
from pathlib import Path

ATLAS = Path(os.environ.get("ATLAS_ROOT", ""))
EXP1 = ATLAS / "exp-1-cross-space-optimizer-comparison"
EXP3 = ATLAS / "exp-3-foveated-vision"
EXP4 = ATLAS / "exp-4-emergent-foveation"
EXP6 = ATLAS / "exp-6-cortical-frequency-scaffolding"

sys.path.insert(0, str(EXP1 / "scripts"))

from analyze_phase1 import bootstrap_ci, METHODS_ORDER  # noqa: E402

# hyperband_tpe and bohb are phase1-only; analyze_phase1.py is left unchanged.
PHASE1_METHODS = list(METHODS_ORDER) + ["hyperband_tpe", "bohb"]

YAHPO_INSTANCES = ["167190", "167181", "126025", "168329"]
YAHPO_OPTIMISERS = ["bayesian_opt", "cma_es", "ga", "random_search"]
YAHPO_CELLS = [f"yahpo_lcbench_{inst}_{opt}"
               for inst in YAHPO_INSTANCES for opt in YAHPO_OPTIMISERS]

REAL_XGBOOST_INSTANCES = ["31", "1067", "1464"]
REAL_XGBOOST_OPTIMISERS = ["bayesian_opt", "cma_es", "ga", "random_search"]
REAL_XGBOOST_CELLS = [f"yahpo_rbv2_xgboost_real_{inst}_{opt}"
                      for inst in REAL_XGBOOST_INSTANCES
                      for opt in REAL_XGBOOST_OPTIMISERS]
PAPER_TMP = Path(__file__).resolve().parent.parent / "tmp"

PHASES = {
    "phase1_reward_5d": (EXP1 / "tmp" / "phase1-full", PHASE1_METHODS),
    "phase2_sensory_13d": (EXP1 / "tmp" / "phase2", list(METHODS_ORDER)),
    "yahpo_lcbench_8d": (EXP1 / "tmp" / "phase1-full", YAHPO_CELLS),
    "real_xgboost_anchor": (PAPER_TMP / "real_xgboost", REAL_XGBOOST_CELLS),
}

OUT = Path(__file__).resolve().parent.parent / "figures" / "exp6_wc_gap_cis.csv"

FOVEA_REEVAL = EXP3 / "runs" / "2026-04-17_12-30_004-phase3-reeval" / "reeval_results.json"
CFS_NET_REEVAL = EXP6 / "runs" / "2026-04-19_01-30_001-phase3-reeval-top5" / "reeval.json"
CFS_INPUT_REEVAL = EXP6 / "runs" / "2026-04-19_04-38_001-phase3-reeval-top5" / "reeval.json"
LEARNED_MASK_PHASE2_MEANS = {"learned_b0": 0.467, "learned_b1e-05": 0.453, "learned_b1e-06": 0.420}
LEARNED_MASK_REEVAL_MEANS = {"learned_b0": 0.533, "learned_b1e-05": 0.400, "learned_b1e-06": 0.300}


def per_seed_mean_gaps(method_dir: Path) -> list[float]:
    """For one method, the per-candidate mean gap over all protocol reeval reads.

    The paired-offset protocol re-trains each candidate at six fresh seeds, three
    per offset across two offsets (a = +10,000, b = +20,000). On disk the sub-seed-0
    reads of each offset are ``reevaluation.json`` (a) and ``reevaluation_b.json`` (b);
    the sub-seed-1/2 reads are ``paired_offset_{10001,10002,20001,20002}.json``. We
    average every read present for the candidate, so pixel-RL cells land on the full
    six-read mean and YAHPO surrogate cells (two files, each already a three-sub-seed
    mean) land on the equivalent six-seed mean. Only ``paired_offset_*`` is globbed,
    never ``contiguous_offset_*`` / ``groundtruth_seed_*`` (Tier-B control reads that
    coexist in the GA dirs).
    """
    mean_gaps: list[float] = []
    for seed_dir in sorted(method_dir.glob("seed_*")):
        read_paths = [seed_dir / "reevaluation.json", seed_dir / "reevaluation_b.json"]
        read_paths += sorted(seed_dir.glob("paired_offset_*.json"))
        gaps = [float(json.loads(p.read_text())["gap"]) for p in read_paths if p.exists()]
        if gaps:
            mean_gaps.append(sum(gaps) / len(gaps))
    return mean_gaps


def fovea_per_candidate_gaps() -> list[float]:
    """exp-3 4-D fovea / BO-TPE: 5 candidates, `winners_curse_gap` pre-computed."""
    return [t["winners_curse_gap"] for t in json.loads(FOVEA_REEVAL.read_text())]


def cfs_per_candidate_gaps(reeval_path: Path) -> list[float]:
    """exp-6 4-D CFS / BO-TPE: 5 candidates, `gap` pre-computed."""
    return [t["gap"] for t in json.loads(reeval_path.read_text())]


def learned_mask_per_candidate_gaps() -> list[float]:
    """exp-4 1-D learned-mask β / grid: 3 β values; gaps from run.md tabulation
    (`runs/2026-04-17_20-10_005-phase3-reeval/run.md` rank table)."""
    return [LEARNED_MASK_PHASE2_MEANS[k] - LEARNED_MASK_REEVAL_MEANS[k]
            for k in LEARNED_MASK_PHASE2_MEANS]


SMALLER_CELLS: list[tuple[str, str, callable]] = [
    ("fovea_4d",         "bayesian_opt", fovea_per_candidate_gaps),
    ("cfs_net_4d",       "bayesian_opt", lambda: cfs_per_candidate_gaps(CFS_NET_REEVAL)),
    ("cfs_input_4d",     "bayesian_opt", lambda: cfs_per_candidate_gaps(CFS_INPUT_REEVAL)),
    ("learned_mask_1d",  "grid",         learned_mask_per_candidate_gaps),
]


def emit(rows: list[dict], phase_label: str, method: str, gaps: list[float]) -> None:
    n = len(gaps)
    gap_mean = sum(gaps) / n
    ci_lo, ci_hi = bootstrap_ci(gaps, n_boot=10_000, alpha=0.05)
    rows.append({
        "phase": phase_label,
        "method": method,
        "n_seeds": n,
        "gap_mean": f"{gap_mean:+.4f}",
        "gap_ci_lo": f"{ci_lo:+.4f}",
        "gap_ci_hi": f"{ci_hi:+.4f}",
    })
    print(f"[ok] {phase_label:20s} {method:18s} n={n:2d} "
          f"gap={gap_mean:+.4f} 95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}]")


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
            mean_gaps = per_seed_mean_gaps(method_dir)
            if not mean_gaps:
                continue
            emit(rows, phase_label, method, mean_gaps)

    for phase_label, method, loader in SMALLER_CELLS:
        try:
            gaps = loader()
        except FileNotFoundError as e:
            print(f"[skip] {phase_label}: {e}", file=sys.stderr)
            continue
        if not gaps:
            continue
        emit(rows, phase_label, method, gaps)

    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["phase", "method", "n_seeds",
                                                "gap_mean", "gap_ci_lo", "gap_ci_hi"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
