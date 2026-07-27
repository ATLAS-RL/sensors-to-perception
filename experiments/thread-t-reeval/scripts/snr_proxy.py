"""Per-cell signal-to-noise ratio proxy for the §4 empirical regularity.

For each catalogued (design space × optimiser) cell, compute:

    sigma_search = std of optimisation-phase fitnesses across candidates
                   that entered the bootstrap gap CI
    sigma_reeval = mean across candidates of within-candidate reeval std
    SNR          = sigma_search / sigma_reeval

The §4 hypothesis is that, within a dimensionality band, gap magnitude
tracks SNR. Higher SNR means the optimiser saw a clearer signal during
search and produced a more reliable top-k ranking. Cells with similar
dimensionality but very different SNR are the test cases (fovea vs
CFS×2 in our catalogue).

Output: figures/exp6_wc_snr.csv with columns
    cell, n_candidates, sigma_search, sigma_reeval, snr

Cell labels join against figures/exp6_wc_gap_cis.csv on (phase, method) keys.
"""

from __future__ import annotations

import os
import csv
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean, stdev

ATLAS = Path(os.environ.get("ATLAS_ROOT", ""))
EXP1 = ATLAS / "exp-1-cross-space-optimizer-comparison"
EXP3 = ATLAS / "exp-3-foveated-vision"
EXP4 = ATLAS / "exp-4-emergent-foveation"
EXP6 = ATLAS / "exp-6-cortical-frequency-scaffolding"
OUT = Path(__file__).resolve().parent.parent / "figures" / "exp6_wc_snr.csv"


def read_fit(rj: Path) -> float | None:
    if not rj.exists():
        return None
    d = json.loads(rj.read_text())
    for key in ("eval_success_rate", "best_fitness", "fitness", "success_rate"):
        if key in d and d[key] is not None:
            return float(d[key])
    return None


def phase_cell(method_dir: Path) -> tuple[float, float, int]:
    """sigma_search across the 10 search-selected best_fitness; sigma_reeval
    averaged across (method, seed) candidates.

    Within each (method, seed) the within-candidate reeval std is the sample
    stdev over all protocol reeval reads (the two sub-seed-0 offset reads plus
    the ``paired_offset_*`` sub-seed-1/2 reads, up to six). For exactly two
    reads this reduces to the |a - b| / sqrt(2) range estimator.
    """
    search_fits: list[float] = []
    pair_stds: list[float] = []
    for sd in sorted(method_dir.glob("seed_*")):
        rj = sd / "results.json"
        if not rj.exists():
            continue
        d = json.loads(rj.read_text())
        if "best_fitness" not in d or d["best_fitness"] is None:
            continue
        search_fits.append(float(d["best_fitness"]))
        read_paths = [sd / "reevaluation.json", sd / "reevaluation_b.json"]
        read_paths += sorted(sd.glob("paired_offset_*.json"))
        reads = [float(json.loads(p.read_text())["reeval_fitness"]) for p in read_paths if p.exists()]
        if len(reads) >= 2:
            pair_stds.append(stdev(reads))
    if len(search_fits) < 2 or not pair_stds:
        return (float("nan"), float("nan"), len(search_fits))
    return (stdev(search_fits), mean(pair_stds), len(search_fits))


def fovea_cell() -> tuple[float, float, int]:
    p = EXP3 / "runs" / "2026-04-17_12-30_004-phase3-reeval" / "reeval_results.json"
    data = json.loads(p.read_text())
    search_fits = [float(c["phase2_mean"]) for c in data]
    reeval_stds: list[float] = []
    for c in data:
        all_seeds = list(c["reeval_10k_seeds"]) + list(c["reeval_20k_seeds"])
        if len(all_seeds) >= 2:
            reeval_stds.append(stdev(all_seeds))
    return (stdev(search_fits) if len(search_fits) > 1 else float("nan"),
            mean(reeval_stds) if reeval_stds else float("nan"),
            len(search_fits))


def cfs_cell(run_dir: Path) -> tuple[float, float, int]:
    p = run_dir / "reeval.json"
    data = json.loads(p.read_text())
    search_fits = [float(c["phase2_fitness"]) for c in data]
    reeval_stds: list[float] = []
    for c in data:
        arr = c.get("reeval_fitnesses", [])
        if len(arr) >= 2:
            reeval_stds.append(stdev(arr))
    return (stdev(search_fits) if len(search_fits) > 1 else float("nan"),
            mean(reeval_stds) if reeval_stds else float("nan"),
            len(search_fits))


def learned_mask_cell() -> tuple[float, float, int]:
    """Recovered from per-seed run dirs to get within-candidate reeval std."""
    seeds_root = EXP4 / "runs" / "2026-04-17_20-10_005-phase3-reeval" / "seeds"
    by_cand: dict[str, list[float]] = {}
    for sd in sorted(seeds_root.glob("learned_*_off*_seed_*")):
        m = re.match(r"(learned_b[^_]+)_off\d+_seed_\d+", sd.name)
        if not m:
            continue
        cand = m.group(1)
        fit = read_fit(sd / "results.json")
        if fit is not None:
            by_cand.setdefault(cand, []).append(fit)
    search_fits = [mean(v) for v in by_cand.values() if v]
    reeval_stds = [stdev(v) for v in by_cand.values() if len(v) >= 2]
    return (stdev(search_fits) if len(search_fits) > 1 else float("nan"),
            mean(reeval_stds) if reeval_stds else float("nan"),
            len(search_fits))


def emit(rows, cell, ss, sr, n):
    snr = ss / sr if (sr and not math.isnan(sr) and sr > 0) else float("nan")
    rows.append({
        "cell": cell, "n_candidates": n,
        "sigma_search": f"{ss:.4f}",
        "sigma_reeval": f"{sr:.4f}",
        "snr": f"{snr:.2f}",
    })
    print(f"[ok] {cell:35s} n={n:2d} "
          f"sigma_search={ss:.4f} sigma_reeval={sr:.4f} snr={snr:.2f}")


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    ss, sr, n = phase_cell(EXP1 / "tmp" / "phase1-full" / "ga")
    emit(rows, "Reward weights × GA (5-D)", ss, sr, n)

    ss, sr, n = phase_cell(EXP1 / "tmp" / "phase1-full" / "hyperband_tpe")
    emit(rows, "Reward weights × Hyperband-TPE (5-D)", ss, sr, n)

    ss, sr, n = phase_cell(EXP1 / "tmp" / "phase1-full" / "bayesian_opt")
    emit(rows, "Reward weights × BO-TPE (5-D)", ss, sr, n)

    ss, sr, n = phase_cell(EXP1 / "tmp" / "phase1-full" / "cma_es")
    emit(rows, "Reward weights × CMA-ES (5-D)", ss, sr, n)

    ss, sr, n = phase_cell(EXP1 / "tmp" / "phase1-full" / "bohb")
    emit(rows, "Reward weights × BOHB (5-D)", ss, sr, n)

    ss, sr, n = phase_cell(EXP1 / "tmp" / "phase2" / "ga")
    emit(rows, "Sensory schedules × GA (13-D)", ss, sr, n)

    ss, sr, n = fovea_cell()
    emit(rows, "Fovea hyperparameters × BO-TPE (4-D)", ss, sr, n)

    ss, sr, n = cfs_cell(EXP6 / "runs" / "2026-04-19_01-30_001-phase3-reeval-top5")
    emit(rows, "CFS network-mask × BO-TPE (4-D)", ss, sr, n)

    ss, sr, n = cfs_cell(EXP6 / "runs" / "2026-04-19_04-38_001-phase3-reeval-top5")
    emit(rows, "CFS input-band × BO-TPE (4-D)", ss, sr, n)

    ss, sr, n = learned_mask_cell()
    emit(rows, "Learned-mask β × grid (1-D)", ss, sr, n)

    yahpo_instances = ["167190", "167181", "126025", "168329"]
    yahpo_optimisers = [
        ("bayesian_opt", "BO-TPE"),
        ("cma_es", "CMA-ES"),
        ("ga", "GA"),
        ("random_search", "Random Search"),
    ]
    for inst in yahpo_instances:
        for opt_key, opt_label in yahpo_optimisers:
            cell_dir = EXP1 / "tmp" / "phase1-full" / f"yahpo_lcbench_{inst}_{opt_key}"
            ss, sr, n = phase_cell(cell_dir)
            emit(rows, f"YAHPO LCBench {inst} × {opt_label} (8-D)", ss, sr, n)

    # Real-retrain XGBoost anchor panel (Phase 5B + Phase 2 expansion). Same phase_cell()
    # extraction; just a different cell-dir root (paper-local tmp/real_xgboost/).
    paper_tmp = Path(__file__).resolve().parent.parent / "tmp"
    real_xgboost_instances = ["31", "1067", "1464"]
    for inst in real_xgboost_instances:
        for opt_key, opt_label in yahpo_optimisers:
            cell_dir = paper_tmp / "real_xgboost" / f"yahpo_rbv2_xgboost_real_{inst}_{opt_key}"
            ss, sr, n = phase_cell(cell_dir)
            emit(rows, f"rbv2_xgboost real {inst} × {opt_label} (17-D)", ss, sr, n)

    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cell", "n_candidates",
                                           "sigma_search", "sigma_reeval", "snr"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
