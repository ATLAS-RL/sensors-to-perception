"""Cross-space comparison figure — Phase 1 (reward-weight) × Phase 2 (sensory-schedule).

Reads per-(method, seed) `results.json` + `reevaluation{,_b}.json` from both
phase directories, computes paired reeval = mean(A, B), and plots:

1. Raw-fitness ranking per space (side-by-side bars)
2. Reeval-fitness ranking per space (side-by-side bars)
3. Winner's-curse gap per method, both spaces overlaid

Saves PNG + PDF to the provided --out dir.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
from atlas_commons import (
    THESIS_COLORS,
    apply_thesis_style,
    save_figure,
    wide,
)

apply_thesis_style()


# --- thesis pgfplots CSV emit -------------------------------------------------
# Mirrors the helper in exp-6/scripts/build_thesis_csvs.py.
# The standalone TikZ figure at thesis/figures/tikz/exp1_phase2_cross_space.tex
# consumes the CSV written here.
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
THESIS_DATA_DIR = REPO_ROOT.parent / "thesis" / "figures" / "data"


def _write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"[csv] {path}")


METHOD_DISPLAY = {
    "extrinsic_only": "Extrinsic Only",
    "uniform": "Uniform",
    "hand_tuned": "Hand-tuned",
    "random_search": "Random Search",
    "bayesian_opt": "Bayesian Opt",
    "cma_es": "CMA-ES",
    "ga": "GA",
}
METHOD_ORDER = [
    "ga",
    "cma_es",
    "bayesian_opt",
    "random_search",
    "extrinsic_only",
    "uniform",
    "hand_tuned",
]
COLORS = {
    "reward_weights": THESIS_COLORS["blue"],
    "sensory_schedules": THESIS_COLORS["orange"],
}


def load_phase(results_dir: Path) -> dict[str, dict[str, list[float]]]:
    """Return {method: {'orig': [...], 'reeval': [...]}} averaged over A/B."""
    out: dict[str, dict[str, list[float]]] = {}
    for seed_dir in sorted(results_dir.glob("*/seed_*")):
        method = seed_dir.parent.name
        rpath = seed_dir / "results.json"
        if not rpath.exists():
            continue
        orig = json.load(open(rpath))["best_fitness"]

        reeval_vals = []
        for name in ("reevaluation.json", "reevaluation_b.json"):
            p = seed_dir / name
            if p.exists():
                reeval_vals.append(json.load(open(p))["reeval_fitness"])
        if not reeval_vals:
            continue
        reeval = float(np.mean(reeval_vals))

        bucket = out.setdefault(method, {"orig": [], "reeval": []})
        bucket["orig"].append(orig)
        bucket["reeval"].append(reeval)
    return out


def _mean_std(xs):
    xs = np.asarray(xs, dtype=float)
    return xs.mean(), xs.std(ddof=1) if len(xs) > 1 else 0.0


def build_figure(phase1: dict, phase2: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    methods = [m for m in METHOD_ORDER if m in phase1 and m in phase2]
    labels = [METHOD_DISPLAY[m] for m in methods]
    x = np.arange(len(methods))
    width = 0.38

    # 2x2 mosaic — landscape figure (use atlas_commons.wide()) since 4 panels
    # don't fit at \textwidth. Will downscale ~70% in the thesis.
    fig, axes = plt.subplot_mosaic(
        [["raw", "reeval"], ["gap", "legend"]],
        figsize=wide(0.75),
    )

    phase_labels = (
        "Phase 1: reward-weight (5-D)",
        "Phase 2: sensory-schedule (13-D)",
    )

    # --- Panel A: raw fitness
    ax = axes["raw"]
    p1_m = [np.mean(phase1[m]["orig"]) for m in methods]
    p1_s = [np.std(phase1[m]["orig"], ddof=1) for m in methods]
    p2_m = [np.mean(phase2[m]["orig"]) for m in methods]
    p2_s = [np.std(phase2[m]["orig"], ddof=1) for m in methods]
    bar_p1 = ax.bar(
        x - width / 2,
        p1_m,
        width,
        yerr=p1_s,
        capsize=2.5,
        color=COLORS["reward_weights"],
        label=phase_labels[0],
    )
    bar_p2 = ax.bar(
        x + width / 2,
        p2_m,
        width,
        yerr=p2_s,
        capsize=2.5,
        color=COLORS["sensory_schedules"],
        label=phase_labels[1],
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Mean fitness")
    ax.set_title("Raw best-fitness\n(before winner's-curse correction)")

    # --- Panel B: reeval fitness
    ax = axes["reeval"]
    p1_m = [np.mean(phase1[m]["reeval"]) for m in methods]
    p1_s = [np.std(phase1[m]["reeval"], ddof=1) for m in methods]
    p2_m = [np.mean(phase2[m]["reeval"]) for m in methods]
    p2_s = [np.std(phase2[m]["reeval"], ddof=1) for m in methods]
    ax.bar(x - width / 2, p1_m, width, yerr=p1_s, capsize=2.5, color=COLORS["reward_weights"])
    ax.bar(x + width / 2, p2_m, width, yerr=p2_s, capsize=2.5, color=COLORS["sensory_schedules"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Mean reeval fitness")
    ax.set_title("Reeval fitness\n(after winner's-curse correction)")

    # --- Panel C: winner's-curse gap
    ax = axes["gap"]
    gap_p1 = [np.mean(phase1[m]["orig"]) - np.mean(phase1[m]["reeval"]) for m in methods]
    gap_p2 = [np.mean(phase2[m]["orig"]) - np.mean(phase2[m]["reeval"]) for m in methods]
    ax.bar(x - width / 2, gap_p1, width, color=COLORS["reward_weights"])
    ax.bar(x + width / 2, gap_p2, width, color=COLORS["sensory_schedules"])
    ax.axhline(0, color=THESIS_COLORS["grey"], lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Mean winner's-curse gap")
    ax.set_title("Winner's-curse gap per method\n(positive = search overfit)")

    # --- Legend cell
    ax = axes["legend"]
    ax.axis("off")
    ax.legend(handles=[bar_p1, bar_p2], loc="center", frameon=False)

    fig.tight_layout()
    pdf = save_figure(fig, out_dir / "cross_space")
    print(f"Wrote {pdf}")
    print(f"Wrote {pdf.with_suffix('.png')}")

    # Emit pgfplots CSV consumed by
    # thesis/figures/tikz/exp1_phase2_cross_space.tex.
    # One row per method, holding raw and reeval mean/std for both phases plus
    # the per-phase winner's-curse gap (mean(orig) - mean(reeval)).
    rows_out = []
    for m in methods:
        p1_orig = np.asarray(phase1[m]["orig"], dtype=float)
        p1_re = np.asarray(phase1[m]["reeval"], dtype=float)
        p2_orig = np.asarray(phase2[m]["orig"], dtype=float)
        p2_re = np.asarray(phase2[m]["reeval"], dtype=float)
        rows_out.append(
            (
                m,
                METHOD_DISPLAY[m],
                f"{p1_orig.mean():.6f}",
                f"{p1_orig.std(ddof=1):.6f}" if p1_orig.size > 1 else "0.000000",
                f"{p2_orig.mean():.6f}",
                f"{p2_orig.std(ddof=1):.6f}" if p2_orig.size > 1 else "0.000000",
                f"{p1_re.mean():.6f}",
                f"{p1_re.std(ddof=1):.6f}" if p1_re.size > 1 else "0.000000",
                f"{p2_re.mean():.6f}",
                f"{p2_re.std(ddof=1):.6f}" if p2_re.size > 1 else "0.000000",
                f"{p1_orig.mean() - p1_re.mean():.6f}",
                f"{p2_orig.mean() - p2_re.mean():.6f}",
            )
        )
    _write_csv(
        THESIS_DATA_DIR / "exp1_phase2_cross_space.csv",
        (
            "method",
            "label",
            "p1_raw_mean",
            "p1_raw_std",
            "p2_raw_mean",
            "p2_raw_std",
            "p1_reeval_mean",
            "p1_reeval_std",
            "p2_reeval_mean",
            "p2_reeval_std",
            "p1_gap",
            "p2_gap",
        ),
        rows_out,
    )

    # --- Ranking text
    rank_md = out_dir / "cross_space_rankings.md"
    lines = ["# Cross-space ranking comparison", ""]
    for label, data in (
        ("Phase 1 (reward-weight, 5-D)", phase1),
        ("Phase 2 (sensory-schedule, 13-D)", phase2),
    ):
        lines.append(f"## {label}")
        lines.append("")
        lines.append("| Rank | Method | Raw mean | Reeval mean | Gap |")
        lines.append("|-----:|--------|---------:|------------:|----:|")
        rows = []
        for m, vals in data.items():
            rows.append((m, np.mean(vals["orig"]), np.mean(vals["reeval"])))
        rows.sort(key=lambda r: -r[2])  # rank by reeval
        for i, (m, o, r) in enumerate(rows, 1):
            lines.append(f"| {i} | {METHOD_DISPLAY.get(m, m)} | {o:.4f} | {r:.4f} | {o - r:+.4f} |")
        lines.append("")
    rank_md.write_text("\n".join(lines))
    print(f"Wrote {rank_md}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase1", type=Path, default=Path("tmp/phase1-full"))
    parser.add_argument("--phase2", type=Path, default=Path("tmp/phase2"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs/2026-04-19_10-32_015-phase2-schedules-n10-worker0/analysis"),
    )
    args = parser.parse_args()

    phase1 = load_phase(args.phase1)
    phase2 = load_phase(args.phase2)
    print(f"phase1 methods: {sorted(phase1)}")
    print(f"phase2 methods: {sorted(phase2)}")
    build_figure(phase1, phase2, args.out)


if __name__ == "__main__":
    main()
