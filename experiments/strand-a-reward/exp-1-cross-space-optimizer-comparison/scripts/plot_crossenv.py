"""Cross-env figure.

Reads Crafter cross-env JSON files plus paired re-eval fitness for the
source Craftax chromosome, and plots side-by-side bars per method.
"""

from __future__ import annotations

import csv
import glob
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
from atlas_commons import (
    THESIS_COLORS,
    apply_thesis_style,
    column,
    save_figure,
)

apply_thesis_style()


# --- thesis pgfplots CSV emit -------------------------------------------------
# Mirrors the helper in exp-6/scripts/build_thesis_csvs.py.
# The standalone TikZ figure at thesis/figures/tikz/exp1_crossenv.tex consumes
# the CSV written here. No CLI flag — emit unconditionally next to the existing
# matplotlib save.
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
    "random_search": "Random Search",
    "ga": "GA",
    "cma_es": "CMA-ES",
    "bayesian_opt": "Bayesian Opt",
}
ORDER = ["extrinsic_only", "random_search", "ga", "cma_es", "bayesian_opt"]

OUT_DIR = Path("runs/2026-04-19_10-32_015-phase2-schedules-n10-worker0/analysis")


def paired_score(seed_dir: Path) -> float:
    a = json.load(open(seed_dir / "reevaluation.json"))["reeval_fitness"]
    b = json.load(open(seed_dir / "reevaluation_b.json"))["reeval_fitness"]
    return 0.5 * (a + b)


def main() -> None:
    crafter = defaultdict(list)
    source_paths: dict[str, Path] = {}
    for f in sorted(glob.glob("tmp/phase2/*/seed_*/crossenv_crafter_*.json")):
        r = json.load(open(f))
        crafter[r["method"]].append(r["crossenv_fitness"])
        source_paths[r["method"]] = Path(f).parent

    methods = [m for m in ORDER if m in crafter]
    labels = [METHOD_DISPLAY[m] for m in methods]
    x = np.arange(len(methods))
    width = 0.38

    craftax_means = [paired_score(source_paths[m]) for m in methods]
    craftax_stds = [0.0] * len(methods)
    crafter_means = [np.mean(crafter[m]) for m in methods]
    crafter_stds = [np.std(crafter[m], ddof=1) for m in methods]

    fig, ax = plt.subplots(figsize=column(0.62))
    ax.bar(
        x - width / 2,
        craftax_means,
        width,
        yerr=craftax_stds,
        capsize=2.5,
        color=THESIS_COLORS["blue"],
        label="Craftax-Classic (paired reeval, source seed)",
    )
    ax.bar(
        x + width / 2,
        crafter_means,
        width,
        yerr=crafter_stds,
        capsize=2.5,
        color=THESIS_COLORS["green"],
        label="Crafter (5 fresh seeds)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Mean fitness")
    ax.set_title(
        "Cross-env generalization: Phase 2 top chromosomes re-trained on Crafter\n"
        "(Extrinsic Only and Random Search transfer cleanly; BO degrades most)"
    )
    ax.legend(loc="lower left")
    ax.set_ylim(bottom=min(min(craftax_means), min(crafter_means)) - 0.05)

    fig.tight_layout()
    pdf = save_figure(fig, OUT_DIR / "crossenv")
    print(f"Wrote {pdf}")
    print(f"Wrote {pdf.with_suffix('.png')}")

    # Emit pgfplots CSV consumed by thesis/figures/tikz/exp1_crossenv.tex.
    # One row per method (in plot order), with the source-Craftax paired-reeval
    # and Crafter mean (+ std) side-by-side.
    _write_csv(
        THESIS_DATA_DIR / "exp1_crossenv.csv",
        ("method", "label", "craftax_mean", "craftax_std", "crafter_mean", "crafter_std"),
        (
            (m, METHOD_DISPLAY[m], f"{cm:.6f}", f"{cs:.6f}", f"{xm:.6f}", f"{xs:.6f}")
            for m, cm, cs, xm, xs in zip(
                methods, craftax_means, craftax_stds, crafter_means, crafter_stds
            )
        ),
    )


if __name__ == "__main__":
    main()
