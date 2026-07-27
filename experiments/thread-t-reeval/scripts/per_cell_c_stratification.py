"""Per-cell selection-pressure coefficient stratification.

The single-c-per-family fit in predictive_model.py averages c_family across all
cells in a family. This script recovers the per-cell c by inverting the unit
prediction:

    c_cell = gap_pp / (100 * sigma_reeval * sqrt(2 log B))

Per-cell c values surface where the family-level fit under-fits or over-fits
specific (optimiser, substrate) pairs. The most prominent signal is BO-TPE,
where pixel-RL cells (Fovea, CFS) sit at c ~ 0.2 while YAHPO LCBench cells
sit at c ~ 0.7-0.9, a 3x split that the single-c fit averages away.

Inputs:
    figures/exp6_wc_predicted_vs_observed.csv  (existing)

Outputs:
    figures/exp6_wc_c_per_cell.csv             (new: per-cell c values)
    figures/exp6_wc_c_per_cell_summary.csv     (new: per-(family, paradigm))
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent
INPUT_CSV = PAPER / "figures" / "exp6_wc_predicted_vs_observed.csv"
OUT_PER_CELL = PAPER / "figures" / "exp6_wc_c_per_cell.csv"
OUT_SUMMARY = PAPER / "figures" / "exp6_wc_c_per_cell_summary.csv"


def classify_paradigm(label: str) -> str:
    """Return 'pixel-RL', 'tabular-HPO' (surrogate), or 'tabular-real' for a catalogue cell label."""
    label_lower = label.lower()
    if "real" in label_lower and ("yahpo" in label_lower or "rbv2" in label_lower):
        return "tabular-real"
    if "yahpo" in label_lower or "lcbench" in label_lower or "rbv2" in label_lower:
        return "tabular-HPO"
    return "pixel-RL"


def compute_per_cell_c() -> list[dict]:
    """Compute per-cell c for every row of the predicted_vs_observed CSV."""
    rows = []
    with INPUT_CSV.open() as f:
        reader = csv.DictReader(f)
        for r in reader:
            label = r["label"]
            family = r["family"]
            B = int(r["B"])
            sigma = float(r["sigma_reeval"])
            gap_pp = float(r["gap_pp"])
            paradigm = classify_paradigm(label)
            unit_pp = 100.0 * sigma * math.sqrt(2.0 * math.log(B))
            c_cell = gap_pp / unit_pp if unit_pp > 0 else float("nan")
            rows.append(
                {
                    "label": label,
                    "family": family,
                    "paradigm": paradigm,
                    "B": B,
                    "sigma_reeval": f"{sigma:.4f}",
                    "gap_pp": f"{gap_pp:+.2f}",
                    "unit_pp": f"{unit_pp:.3f}",
                    "c_cell": f"{c_cell:.3f}",
                }
            )
    return rows


def summarise_by_family_paradigm(rows: list[dict]) -> list[dict]:
    """Group per-cell c by (family, paradigm); report mean, min, max, n."""
    groups: dict[tuple[str, str], list[float]] = {}
    for r in rows:
        key = (r["family"], r["paradigm"])
        groups.setdefault(key, []).append(float(r["c_cell"]))

    summary = []
    for (family, paradigm), values in sorted(groups.items()):
        n = len(values)
        mean = sum(values) / n
        summary.append(
            {
                "family": family,
                "paradigm": paradigm,
                "n_cells": n,
                "c_mean": f"{mean:.3f}",
                "c_min": f"{min(values):.3f}",
                "c_max": f"{max(values):.3f}",
                "c_range": f"{max(values) - min(values):.3f}",
            }
        )
    return summary


def write_csv(rows: list[dict], out_path: Path) -> None:
    if not rows:
        return
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    per_cell = compute_per_cell_c()
    summary = summarise_by_family_paradigm(per_cell)

    write_csv(per_cell, OUT_PER_CELL)
    write_csv(summary, OUT_SUMMARY)

    print(f"per-cell rows: {len(per_cell)} -> {OUT_PER_CELL.relative_to(PAPER)}")
    print(f"summary rows:  {len(summary)} -> {OUT_SUMMARY.relative_to(PAPER)}")
    print()
    print("Stratification summary (family x paradigm):")
    for row in summary:
        print(
            f"  {row['family']:8s} {row['paradigm']:12s} "
            f"n={row['n_cells']} c_mean={row['c_mean']} "
            f"[{row['c_min']}, {row['c_max']}] range={row['c_range']}"
        )


if __name__ == "__main__":
    main()
