"""IQM cross-check at matched compute against paired-offset reevaluation.

For each Phase 1 / Phase 2 (cell × method) we already have
optimisation-phase per-seed fitness arrays (n=10 per method) and
paired-offset reeval reads (1 per offset per seed). We treat:

  IQM-corrected fitness = inter-quartile mean of the per-seed reeval
                          fitnesses (offset_a and offset_b reads pooled
                          per method, then IQM aggregates the middle
                          50%).

  Paired-offset corrected fitness = mean optimisation-phase fitness
                          minus mean per-method gap (the protocol's own
                          correction).

The two are computed at *matched compute*: both consume the same 14
reeval training runs per method (10 seeds × 1 offset_a + 10 seeds × 1
offset_b = 20 reads, but the IQM literature uses the per-seed pooled
mean which collapses to 10 reads).

Output: figures/exp6_wc_iqm_vs_paired.csv with columns
    phase, method, iqm_corrected, paired_corrected, iqm_minus_paired, iqm_rank, paired_rank

The `iqm_minus_paired` column makes the magnitude of disagreement legible,
rank agreement (the original headline) only tells you the two aggregations
order methods identically, not whether their fitness estimates are close.

Used by §5 Related Protocols. The interesting question is whether
IQM and paired-offset agree on the corrected leader; if they disagree
on a cell, that cell is a useful pressure-test for both methods.
"""

from __future__ import annotations

import os
import csv
import json
import sys
from pathlib import Path

import numpy as np
from rliable import metrics

# ATLAS_ROOT is the workspace dir holding the experiment sub-projects; if unset,
# infer it as the grandparent of this repo (scripts/ -> repo -> workspace), so the
# script runs from a checkout without extra configuration (mirrors
# holm_bonferroni_grid.py).
_env_root = os.environ.get("ATLAS_ROOT", "")
ATLAS = Path(_env_root) if _env_root else Path(__file__).resolve().parents[2]
EXP1 = ATLAS / "exp-1-cross-space-optimizer-comparison"
OUT = Path(__file__).resolve().parent.parent / "figures" / "exp6_wc_iqm_vs_paired.csv"

METHODS_ORDER = ["ga", "random_search", "bayesian_opt", "cma_es",
                 "extrinsic_only", "uniform", "hand_tuned"]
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
METHOD_LABEL = {
    "ga": "GA",
    "random_search": "Random Search",
    "bayesian_opt": "BO-TPE",
    "cma_es": "CMA-ES",
    "extrinsic_only": "Extrinsic Only",
    "uniform": "Uniform",
    "hand_tuned": "Hand-tuned",
    "hyperband_tpe": "Hyperband-TPE",
    "bohb": "BOHB",
}
YAHPO_OPT_LABEL = {
    "bayesian_opt": "BO-TPE",
    "cma_es": "CMA-ES",
    "ga": "GA",
    "random_search": "Random Search",
}
for _inst in YAHPO_INSTANCES:
    for _opt in YAHPO_OPTIMISERS:
        METHOD_LABEL[f"yahpo_lcbench_{_inst}_{_opt}"] = (
            f"YAHPO {_inst} × {YAHPO_OPT_LABEL[_opt]}"
        )


def per_method_arrays(method_dir: Path) -> tuple[list[float], list[float]]:
    """Return (search_phase_fitnesses, paired_reeval_means) per seed."""
    search: list[float] = []
    paired_means: list[float] = []
    for sd in sorted(method_dir.glob("seed_*")):
        rj = sd / "results.json"
        if not rj.exists():
            continue
        d = json.loads(rj.read_text())
        if d.get("best_fitness") is None:
            continue
        search.append(float(d["best_fitness"]))
        read_paths = [sd / "reevaluation.json", sd / "reevaluation_b.json"]
        read_paths += sorted(sd.glob("paired_offset_*.json"))
        reads = [float(json.loads(p.read_text())["reeval_fitness"])
                 for p in read_paths if p.exists()]
        if reads:
            paired_means.append(sum(reads) / len(reads))
    return search, paired_means


def main() -> int:
    rows: list[dict] = []
    for phase_label, (root, methods) in PHASES.items():
        per_method_iqm: dict[str, float] = {}
        per_method_paired: dict[str, float] = {}
        for method in methods:
            mdir = root / method
            if not mdir.exists():
                continue
            search, paired = per_method_arrays(mdir)
            if not search:
                continue
            search_arr = np.asarray(search).reshape(1, -1)
            iqm_search = float(metrics.aggregate_iqm(search_arr))
            mean_gap = (sum(search) / len(search)) - (sum(paired) / len(paired)) \
                if paired else float("nan")
            paired_corrected = (sum(search) / len(search)) - mean_gap

            paired_arr = np.asarray(paired).reshape(1, -1) if paired else None
            iqm_corrected = float(metrics.aggregate_iqm(paired_arr)) if paired_arr is not None \
                else float("nan")

            per_method_iqm[method] = iqm_corrected
            per_method_paired[method] = paired_corrected
            print(f"[{phase_label}] {method:18s} "
                  f"IQM-search={iqm_search:.4f} IQM-reeval={iqm_corrected:.4f} "
                  f"paired-corrected={paired_corrected:.4f}")

        if not per_method_iqm:
            continue
        iqm_rank = sorted(per_method_iqm.keys(), key=lambda m: -per_method_iqm[m])
        paired_rank = sorted(per_method_paired.keys(),
                              key=lambda m: -per_method_paired[m])
        for method in methods:
            if method not in per_method_iqm:
                continue
            iqm_val = per_method_iqm[method]
            paired_val = per_method_paired[method]
            rows.append({
                "phase": phase_label,
                "method": METHOD_LABEL[method],
                "iqm_corrected": f"{iqm_val:.4f}",
                "paired_corrected": f"{paired_val:.4f}",
                "iqm_minus_paired": f"{iqm_val - paired_val:+.4f}",
                "iqm_rank": str(iqm_rank.index(method) + 1),
                "paired_rank": str(paired_rank.index(method) + 1),
            })

        print(f"\n  IQM-corrected leader:    {METHOD_LABEL[iqm_rank[0]]}")
        print(f"  Paired-corrected leader: {METHOD_LABEL[paired_rank[0]]}")
        agreed = sum(1 for m in per_method_iqm
                     if iqm_rank.index(m) == paired_rank.index(m))
        print(f"  Rank agreement (positions identical): "
              f"{agreed}/{len(per_method_iqm)}\n", file=sys.stderr)

    if not rows:
        print(
            f"[fatal] no per-method reeval data found under {EXP1} for any phase. "
            f"Set ATLAS_ROOT to a workspace clone with the phase1-full / phase2 data. "
            f"Refusing to overwrite the committed {OUT.name} with empty output.",
            file=sys.stderr,
        )
        return 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["phase", "method",
                                           "iqm_corrected", "paired_corrected",
                                           "iqm_minus_paired",
                                           "iqm_rank", "paired_rank"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
