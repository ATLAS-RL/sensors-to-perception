#!/usr/bin/env python3
"""Emit the four exp-6 (CFS) figure CSVs consumed by the thesis pgfplots stack.

Outputs four CSVs into `<atlas-rl>/thesis/figures/data/`:

  exp6_mean_effect.csv                  Phase-1 six-condition success means + 95% bootstrap CI.
  exp6_floor_lifting.csv (+ _legend)    Per-seed scatter of treatment delta vs pixel_baseline.
  exp6_wc_catalogue.csv                 Cross-design winner's-curse gap catalogue.
  exp6_ablation_growth_vs_capacity.csv  Phase-6 growth vs static capacity ablation.

Each CSV is paired with a standalone in `thesis/figures/tikz/<name>.tex` that
reads the CSV via `\\addplot table` and renders the figure under pgfplots, so
the thesis build has no matplotlib dependency. Re-run this script after a new
phase reruns to refresh the data; the standalones are untouched.

Run from anywhere:
    .venv/bin/python scripts/build_thesis_csvs.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent  # exp-6/scripts/
EXP6 = HERE.parent  # exp-6/
RUNS = EXP6 / "runs"
REPO_ROOT = EXP6.parent  # atlas-rl/
DATA_DIR = REPO_ROOT / "thesis" / "figures" / "data"

# Canonical thesis-internal data tap. exp6.analysis is the single source of
# truth for the bootstrap_ci / pearson_r / load_seeds primitives; we re-use
# them so the CSV numbers exactly match the campaign analysis stack.
from exp6.analysis import (
    bootstrap_ci,
    load_seeds,
    pearson_r,
    seed_success_table,
)


def _write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"[csv] {path.relative_to(REPO_ROOT)}")


PHASE1 = RUNS / "2026-04-18_15-40_001-phase1-main"
PHASE6 = RUNS / "2026-04-19_05-17_001-phase6-cfs-net-static-r2.5"
P3A = RUNS / "2026-04-19_01-30_001-phase3-reeval-top5" / "reeval.json"
P3B = RUNS / "2026-04-19_04-38_001-phase3-reeval-top5" / "reeval.json"


def figure_mean_effect() -> None:
    by_cond = load_seeds(PHASE1)
    rows = []
    for cond, seeds in by_cond.items():
        vals = [r.get("eval_success_rate", 0.0) for r in seeds.values()]
        if not vals:
            continue
        mean, lo, hi = bootstrap_ci(vals)
        rows.append((cond, mean, lo, hi, len(vals)))
    rows.sort(key=lambda r: -r[1])

    _write_csv(
        DATA_DIR / "exp6_mean_effect.csv",
        ("condition", "mean", "ci_lo", "ci_hi", "n"),
        ((c, f"{m:.6f}", f"{lo:.6f}", f"{hi:.6f}", n) for c, m, lo, hi, n in rows),
    )


def figure_floor_lifting() -> None:
    by_cond = load_seeds(PHASE1)
    succ = seed_success_table(by_cond)
    base = succ.get("pixel_baseline", {})
    if not base:
        raise RuntimeError("pixel_baseline missing in Phase 1 data")

    order = ["cfs_net", "cfs_input", "cfs_coupled", "blur_baseline", "cbs_baseline"]

    scatter_rows = []
    legend_rows = []
    for cond in order:
        if cond not in succ:
            continue
        matched = sorted(set(succ[cond]) & set(base))
        if len(matched) < 4:
            continue
        xs = np.array([base[s] for s in matched])
        ys = np.array([succ[cond][s] - base[s] for s in matched])
        # Legend reports the UNCOUPLED r(baseline, treatment); r(baseline, delta)
        # is a coupling artifact (audit F2, null expectation ~ -0.71) and is no
        # longer displayed. The scatter itself still plots delta vs baseline.
        treat = np.array([succ[cond][s] for s in matched])
        r, _ = pearson_r(xs.tolist(), treat.tolist())
        legend_rows.append((cond, f"{r:+.4f}"))
        for s, x, y in zip(matched, xs, ys):
            scatter_rows.append((cond, int(s), f"{x:.6f}", f"{y:.6f}"))

    _write_csv(
        DATA_DIR / "exp6_floor_lifting.csv",
        ("condition", "seed", "pixel_baseline_succ", "delta"),
        scatter_rows,
    )
    _write_csv(
        DATA_DIR / "exp6_floor_lifting_legend.csv",
        ("condition", "r"),
        legend_rows,
    )


def _mean_gap(reeval_path: Path) -> float:
    rows = json.loads(reeval_path.read_text())
    return sum(r["gap"] for r in rows) / len(rows)


def figure_wc_catalogue() -> None:
    p3a_gap = _mean_gap(P3A)
    p3b_gap = _mean_gap(P3B)
    # Most entries are external anchors (other strands) with hard-coded gaps;
    # the two exp-6 entries pull live values from the Phase-3 reeval files.
    entries = [
        ("exp-1 rewards $\\times$ GA (5-D)", 0.0390),
        ("exp-1 rewards $\\times$ BO (5-D)", 0.0170),
        ("exp-1 rewards $\\times$ CMA-ES (5-D)", 0.0155),
        ("exp-1 rewards $\\times$ RS (5-D)", 0.0130),
        ("exp-3 fovea $\\times$ BO (4-D)", 0.0200),
        ("exp-4 mask $\\times$ $\\beta$-grid (1-D)", 0.0450),
        ("exp-6 cfs\\_net $\\times$ BO (4-D)", p3a_gap),
        ("exp-6 cfs\\_input $\\times$ BO (4-D)", p3b_gap),
    ]
    entries.sort(key=lambda e: e[1])

    _write_csv(
        DATA_DIR / "exp6_wc_catalogue.csv",
        ("label", "gap"),
        ((lab, f"{g:.6f}") for lab, g in entries),
    )


def _seed_indexed(campaign_dir: Path) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {}
    for d in (campaign_dir / "seeds").iterdir():
        rp = d / "results.json"
        if not rp.exists():
            continue
        r = json.loads(rp.read_text())
        cond = r.get("condition") or d.name.split("_seed_")[0]
        seed = int(r.get("seed") or d.name.rsplit("_", 1)[1])
        out.setdefault(cond, {})[seed] = float(r.get("eval_success_rate", 0.0))
    return out


def figure_ablation_growth_vs_capacity() -> None:
    p1 = load_seeds(PHASE1)
    p1_succ = seed_success_table(p1)
    p6_succ = _seed_indexed(PHASE6)

    base = p1_succ["pixel_baseline"]

    def _r(cond_seeds: dict[int, float]) -> float:
        # Uncoupled r(baseline, treatment); the pre-2026-07-12 version computed
        # r(baseline, delta), a coupling artifact (audit F2).
        matched = sorted(set(cond_seeds) & set(base))
        xs = [base[s] for s in matched]
        ys = [cond_seeds[s] for s in matched]
        return pearson_r(xs, ys)[0] if len(xs) >= 4 else float("nan")

    rows = [
        ("pixel_baseline", list(base.values()), float("nan")),
        ("cfs_net_static (r=2.5)", list(p6_succ["cfs_net"].values()), _r(p6_succ["cfs_net"])),
        ("cfs_net (growth)", list(p1_succ["cfs_net"].values()), _r(p1_succ["cfs_net"])),
    ]

    csv_rows = []
    for label, vals, r_val in rows:
        m, lo, hi = bootstrap_ci(vals)
        r_str = "nan" if (isinstance(r_val, float) and np.isnan(r_val)) else f"{r_val:.6f}"
        csv_rows.append((label, f"{m:.6f}", f"{lo:.6f}", f"{hi:.6f}", r_str))
    _write_csv(
        DATA_DIR / "exp6_ablation_growth_vs_capacity.csv",
        ("condition", "mean", "ci_lo", "ci_hi", "pearson_r"),
        csv_rows,
    )


def main() -> int:
    figure_mean_effect()
    figure_floor_lifting()
    figure_wc_catalogue()
    figure_ablation_growth_vs_capacity()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
