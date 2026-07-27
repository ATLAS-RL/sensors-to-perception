#!/usr/bin/env python3
"""Phase 4: build the publication-quality 3-panel figure.

Panels:
    A — per-condition success rate with 95% bootstrap CI.
    B — floor-lifting scatter: per-seed Δ vs pixel_baseline.
    C — 4-design-space winner's-curse gap catalogue
        (exp-1 reward weights × GA/CMA/BO/RS, exp-3 fovea × BO,
         exp-4 learned mask × grid, exp-6 CFS × BO).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from exp6.analysis import (
    bootstrap_ci,
    load_seeds,
    seed_success_table,
)

PROJECT_PALETTE = {
    "pixel_baseline": "#64748b",
    "blur_baseline": "#eab308",
    "cbs_baseline": "#f43f5e",
    "cfs_input": "#06b6d4",
    "cfs_net": "#8b5cf6",
    "cfs_coupled": "#228833",
}


def _panel_a_bars(ax, by_cond: Dict[str, Dict[int, dict]]) -> None:
    rows = []
    for cond, seeds in by_cond.items():
        vals = [r.get("eval_success_rate", 0.0) for r in seeds.values()]
        if not vals:
            continue
        mean, lo, hi = bootstrap_ci(vals)
        rows.append((cond, mean, lo, hi, len(vals)))
    rows.sort(key=lambda r: -r[1])
    names = [r[0] for r in rows]
    means = [r[1] for r in rows]
    errs = [[r[1] - r[2] for r in rows], [r[3] - r[1] for r in rows]]
    colors = [PROJECT_PALETTE.get(n, "#334155") for n in names]
    ax.bar(range(len(rows)), means, color=colors, yerr=errs, capsize=5, edgecolor="black")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("eval success rate")
    ax.set_title("A — Phase 1 mean effect (95% bootstrap CI)")
    ax.set_ylim(0, 1.0)


def _panel_b_floor_lifting(ax, succ: Dict[str, Dict[int, float]]) -> None:
    baseline = "pixel_baseline"
    if baseline not in succ:
        return
    base = succ[baseline]
    for cond, seeds in succ.items():
        if cond == baseline:
            continue
        matched = sorted(set(seeds) & set(base))
        if len(matched) < 4:
            continue
        xs = np.array([base[s] for s in matched])
        ys = np.array([seeds[s] - base[s] for s in matched])
        ax.scatter(
            xs,
            ys,
            s=30,
            alpha=0.7,
            edgecolor="black",
            color=PROJECT_PALETTE.get(cond, "#334155"),
            label=cond,
        )
    ax.axhline(0, color="k", ls="--", lw=0.5)
    ax.set_xlabel("pixel_baseline success rate (matched seed)")
    ax.set_ylabel("Δ vs baseline")
    ax.set_title("B — Floor-lifting per seed")
    ax.legend(loc="best", fontsize=8)


def _panel_c_wc(ax, wc_catalogue: List[Dict]) -> None:
    wc_catalogue = sorted(wc_catalogue, key=lambda r: r["gap"])
    labels = [r["label"] for r in wc_catalogue]
    gaps = [r["gap"] for r in wc_catalogue]
    ax.barh(range(len(wc_catalogue)), gaps, color=[r.get("color", "#334155") for r in wc_catalogue])
    ax.set_yticks(range(len(wc_catalogue)))
    ax.set_yticklabels(labels)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("winner's-curse gap (Δ fitness)")
    ax.set_title("C — WC gap across design spaces")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1-dir", required=True)
    ap.add_argument(
        "--wc-catalogue-json",
        default=None,
        help="Optional JSON list of {label, gap, color} dicts from exp-1/3/4/6 reevals.",
    )
    ap.add_argument("--out", default=None, help="PNG output path")
    args = ap.parse_args()

    p1 = Path(args.phase1_dir)
    by_cond = load_seeds(p1)
    if not by_cond:
        print(f"[error] no Phase 1 data under {p1}", file=sys.stderr)
        return 2
    succ = seed_success_table(by_cond)

    wc_cat: List[Dict] = []
    if args.wc_catalogue_json:
        with open(args.wc_catalogue_json) as f:
            wc_cat = json.load(f)

    fig, axs = plt.subplots(1, 3, figsize=(18, 5.5))
    _panel_a_bars(axs[0], by_cond)
    _panel_b_floor_lifting(axs[1], succ)
    if wc_cat:
        _panel_c_wc(axs[2], wc_cat)
    else:
        axs[2].text(0.5, 0.5, "WC catalogue not provided", ha="center", va="center")
        axs[2].set_title("C — WC gap (pending)")
        axs[2].set_axis_off()

    fig.tight_layout()
    out = Path(args.out or (p1 / "figure_phase4.png"))
    fig.savefig(out, dpi=200)
    print(f"[ok] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
