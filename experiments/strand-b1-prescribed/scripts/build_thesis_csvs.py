"""Emit CSVs that the thesis pgfplots standalones consume.

Outputs land under ``thesis/figures/data/`` (sibling repo). Re-run after a
new Phase~3 reeval to refresh figure data without touching the .tex source.

CSVs produced:
  exp3_phase3_comparison_seeds.csv   long format, one row per seed
  exp3_phase3_comparison_boxes.csv   one row per condition (5-num summary)

Backs ``thesis/figures/tikz/exp3_phase3_comparison.tex`` (Fig 5.3).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
THESIS_DATA_DIR = REPO_ROOT.parent / "thesis" / "figures" / "data"

# Display order in the figure (left → right).
ORDER = [
    "p1_fixed_center",
    "p1_random",
    "p1_learned",
    "trial_048",
    "trial_018",
    "trial_010",
    "trial_009",
    "trial_036",
]
# Trials that participated in Phase 3 (top-5 from BO-TPE rank order).
TOP5_TRIALS = (48, 18, 10, 9, 36)


def _write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"[csv] {path}")


def _load_seed_values(glob_pattern: str) -> list[float]:
    out = []
    for p in sorted((REPO_ROOT / "tmp").glob(glob_pattern)):
        try:
            d = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        v = d.get("eval_success_rate")
        if v is not None:
            out.append(float(v))
    return out


def collect() -> dict[str, dict[str, list[float]]]:
    """Return {condition: {"p1"|"p2"|"p3": [success_rate, ...]}}."""
    data: dict[str, dict[str, list[float]]] = {c: {"p1": [], "p2": [], "p3": []} for c in ORDER}

    # Phase 1 — 10 seeds per gaze-policy condition.
    for cond, p1_dir in (
        ("p1_fixed_center", "fixed_center"),
        ("p1_random", "random"),
        ("p1_learned", "learned"),
    ):
        data[cond]["p1"] = _load_seed_values(f"phase1/{p1_dir}/seed_*/results.json")

    # Phase 2 (3 seeds per trial) + Phase 3 (3 + 3 = 6 reeval seeds per trial).
    rank_for_trial = {t: r for r, t in enumerate(TOP5_TRIALS, start=1)}
    for trial in TOP5_TRIALS:
        cond = f"trial_{trial:03d}"
        data[cond]["p2"] = _load_seed_values(f"phase2/trial_{trial:03d}/seed_*/results.json")
        rank = rank_for_trial[trial]
        for offset in (10000, 20000):
            data[cond]["p3"] += _load_seed_values(
                f"phase3/top{rank:02d}_offset{offset}/seed_*/results.json"
            )

    return data


def figure_phase3_comparison() -> None:
    data = collect()

    # 1) Long-format raw seeds (so pgfplots can scatter individual points).
    seed_rows: list[tuple] = []
    for cond_idx, cond in enumerate(ORDER):
        for source in ("p1", "p2", "p3"):
            for v in data[cond][source]:
                seed_rows.append((cond, source, f"{v:.4f}"))
                # The pgfplots scatter overlay reads a numeric x-position
                # (cond_idx) directly via `table[x=cond_idx, ...]`; emitting
                # it pre-computed avoids any \edef/string-equality dance in
                # the standalone.
    _write_csv(
        THESIS_DATA_DIR / "exp3_phase3_comparison_seeds.csv",
        ("condition", "source", "success_rate"),
        seed_rows,
    )

    # 1b) Same long-format seeds with a numeric `cond_idx` column appended,
    #     so the standalone can filter by `source is={p1|p2|p3}` and use the
    #     numeric column directly as the x-coordinate.
    idx_rows: list[tuple] = []
    for cond_idx, cond in enumerate(ORDER):
        for source in ("p1", "p2", "p3"):
            for v in data[cond][source]:
                idx_rows.append((cond_idx, cond, source, f"{v:.4f}"))
    _write_csv(
        THESIS_DATA_DIR / "exp3_phase3_comparison_seeds_idx.csv",
        ("cond_idx", "condition", "source", "success_rate"),
        idx_rows,
    )

    # 2) Per-condition 5-number summary for boxplot prepared. The "box" pools
    #    P1 seeds for the gaze-policy conditions, and P2 ∪ P3 for the trial
    #    conditions (matching the original matplotlib figure's "9-seed
    #    combined distribution" semantics; see Phase 3 run.md).
    box_rows: list[tuple] = []
    for cond in ORDER:
        if cond.startswith("p1_"):
            xs = np.asarray(data[cond]["p1"], dtype=float)
        else:
            xs = np.asarray(data[cond]["p2"] + data[cond]["p3"], dtype=float)
        if xs.size == 0:
            continue
        q1, med, q3 = np.percentile(xs, [25, 50, 75])
        iqr = q3 - q1
        lo_fence = q1 - 1.5 * iqr
        hi_fence = q3 + 1.5 * iqr
        # Whiskers = farthest non-outlier; outliers reported separately.
        inliers = xs[(xs >= lo_fence) & (xs <= hi_fence)]
        whisker_lo = inliers.min() if inliers.size else xs.min()
        whisker_hi = inliers.max() if inliers.size else xs.max()
        outliers = sorted(float(v) for v in xs if v < lo_fence or v > hi_fence)
        box_rows.append(
            (
                cond,
                xs.size,
                f"{whisker_lo:.4f}",
                f"{q1:.4f}",
                f"{med:.4f}",
                f"{q3:.4f}",
                f"{whisker_hi:.4f}",
                ";".join(f"{v:.4f}" for v in outliers),
            )
        )
    _write_csv(
        THESIS_DATA_DIR / "exp3_phase3_comparison_boxes.csv",
        ("condition", "n", "whisker_lo", "q1", "median", "q3", "whisker_hi", "outliers"),
        box_rows,
    )

    # 3) Reference lines: the two horizontal annotations from the original.
    p1_fixed_mean = float(np.mean(data["p1_fixed_center"]["p1"]))
    trial9_p3_mean = float(np.mean(data["trial_009"]["p3"]))
    _write_csv(
        THESIS_DATA_DIR / "exp3_phase3_comparison_refs.csv",
        ("label", "value"),
        (
            ("p1_fixed_center_mean", f"{p1_fixed_mean:.4f}"),
            ("trial9_p3_mean", f"{trial9_p3_mean:.4f}"),
        ),
    )


def main() -> None:
    THESIS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    figure_phase3_comparison()


if __name__ == "__main__":
    main()
