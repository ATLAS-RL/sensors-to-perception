"""Phase 2 analysis: BO anytime curve + top-K table.

Reads tmp/phase2/trials.jsonl and produces:
  - anytime_curve.png
  - top_k.json
  - analysis.md

Also writes a CSV (`thesis/figures/data/exp3_anytime.csv`) consumed by the
thesis pgfplots standalone `thesis/figures/tikz/exp3_anytime.tex`. The
matplotlib output is preserved untouched; the CSV emit is purely additive.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Iterable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from atlas_commons import THESIS_COLORS, apply_thesis_style, custom, save_figure

apply_thesis_style()

PHASE2 = Path("tmp/phase2")
TRIALS_LOG = PHASE2 / "trials.jsonl"
OUT = PHASE2 / "analysis"
OUT.mkdir(parents=True, exist_ok=True)

# Thesis CSV target — sibling to figures/tikz/exp3_anytime.tex.
# Resolves to <repo_root>/../thesis/figures/data/exp3_anytime.csv.
THESIS_DATA_DIR = Path(__file__).resolve().parents[2] / "thesis" / "figures" / "data"


def _write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"[csv] wrote {path}")


def main() -> None:
    if not TRIALS_LOG.exists():
        print(f"No Phase 2 trials log at {TRIALS_LOG}")
        return

    trials = []
    with open(TRIALS_LOG) as f:
        for line in f:
            trials.append(json.loads(line))

    print(f"Loaded {len(trials)} Phase-2 trials")

    # Anytime curve: best-so-far fitness vs trial idx.
    best_so_far = []
    best = -np.inf
    for t in trials:
        best = max(best, t["fitness"])
        best_so_far.append(best)

    # Source canvas = on-page size for bare \includegraphics{...}:
    # 0.75 × \textwidth ≈ 3.101 in, 0.62 aspect.
    fig, ax = plt.subplots(figsize=custom(3.101, 0.62))
    ax.plot(
        range(1, len(best_so_far) + 1),
        best_so_far,
        "-o",
        color=THESIS_COLORS["blue"],
        linewidth=1.4,
        markersize=4,
    )
    ax.set_xlabel("BO trial")
    ax.set_ylabel("Best-so-far fitness")
    ax.set_title(f"Phase 2: BO-TPE anytime curve (n_trials={len(trials)})")
    fig.tight_layout()
    save_figure(fig, OUT / "anytime_curve")
    print(f"- saved {OUT / 'anytime_curve.pdf'}")

    # Emit thesis CSV (consumed by figures/tikz/exp3_anytime.tex).
    _write_csv(
        THESIS_DATA_DIR / "exp3_anytime.csv",
        ("trial", "best_so_far", "trial_fitness"),
        (
            (i + 1, f"{best_so_far[i]:.6f}", f"{trials[i]['fitness']:.6f}")
            for i in range(len(best_so_far))
        ),
    )

    # Top-K
    topk = sorted(trials, key=lambda t: t["fitness"], reverse=True)[:10]
    with open(OUT / "top_k.json", "w") as f:
        json.dump(topk, f, indent=2)

    print("\nTop-10 configs by fitness:")
    print(
        "| rank | fitness | mean_success | fovea_radius | base_blur | peripheral_blur | gaze_loss_weight |"
    )
    print("|---|---|---|---|---|---|---|")
    for i, t in enumerate(topk):
        d = t["decoded"]
        print(
            f"| {i+1} | {t['fitness']:.4f} | {t['mean_success']:.3f} | "
            f"{d['fovea_radius']:.2f} | {d['base_blur']:.3f} | "
            f"{d['peripheral_blur']:.2f} | {d['gaze_loss_weight']:.5f} |"
        )


if __name__ == "__main__":
    main()
