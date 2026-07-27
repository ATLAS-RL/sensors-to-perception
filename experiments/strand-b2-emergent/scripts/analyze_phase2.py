"""Analyze Phase 2 β-sweep results (exp-4).

Produces:
  - Per-β summary table (markdown)
  - β-vs-success line plot with 95% bootstrap CIs
  - β-vs-mask-dynamism (unique_top1_tiles) line plot
  - β-vs-mask-entropy line plot
  - Comparison table vs Phase 1 pixel_baseline and against condition baselines

Usage:
    uv run python scripts/analyze_phase2.py \\
        --phase2-campaign runs/2026-04-17_18-45_004-phase2-beta-sweep \\
        [--phase1-campaign runs/2026-04-17_17-25_003-phase1-mask-comparison]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np

# Thesis CSV destination for pgfplots/TikZ standalones. Resolved relative to
# this script: <repo_root>/exp-4-.../scripts/ → <repo_root>/../thesis/figures/data/
_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent  # atlas-rl/
_THESIS_DATA_DIR = _REPO_ROOT / "thesis" / "figures" / "data"


def _write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    """Write a pgfplots-friendly CSV (comma-separated, header row).

    Modeled on the helper at the top of
    `exp-6/scripts/build_thesis_csvs.py`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"[csv] wrote {path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--phase2-campaign", required=True, type=Path)
    p.add_argument("--phase1-campaign", type=Path, default=None)
    p.add_argument("--out-md", type=Path, default=None)
    p.add_argument(
        "--out-fig",
        type=Path,
        default=None,
        help="Optional output path for the β-sweep figure (.png)",
    )
    return p.parse_args()


def load_campaign(path: Path) -> Dict[str, List[Dict]]:
    out: Dict[str, List[Dict]] = defaultdict(list)
    seeds = path / "seeds"
    if not seeds.exists():
        return out
    for d in sorted(seeds.iterdir()):
        rp = d / "results.json"
        if not rp.exists():
            continue
        data = json.loads(rp.read_text())
        out[data["condition"]].append(data)
    return dict(out)


def bootstrap_ci(values: List[float], n_boot: int = 10000, ci: float = 0.95):
    if len(values) < 2:
        m = float(np.mean(values)) if values else 0.0
        return m, m
    rng = np.random.default_rng(42)
    arr = np.array(values, dtype=float)
    boot = np.array([rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)])
    alpha = (1 - ci) / 2
    return float(np.percentile(boot, 100 * alpha)), float(np.percentile(boot, 100 * (1 - alpha)))


def condition_to_beta(name: str) -> float:
    """Parse 'learned_b<value>' -> float."""
    if "_b" not in name:
        return float("nan")
    tail = name.split("_b", 1)[1]
    try:
        return float(tail)
    except ValueError:
        return float("nan")


def main():
    args = parse_args()
    p2 = load_campaign(args.phase2_campaign)
    p1 = load_campaign(args.phase1_campaign) if args.phase1_campaign else {}

    rows = []
    for cond, runs in p2.items():
        beta = condition_to_beta(cond)
        succ = [r["eval_success_rate"] for r in runs]
        rew = [r["eval_avg_reward"] for r in runs]
        ent = [r.get("final_mask_stats", {}).get("entropy", 0.0) for r in runs]
        top1 = [r.get("final_mask_stats", {}).get("top1_mass", 0.0) for r in runs]
        radr = [r.get("final_mask_stats", {}).get("radial_r", 0.0) for r in runs]
        unique_t = [sum(1 for v in r.get("top1_tile_visits", []) if v > 0) for r in runs]
        lo, hi = bootstrap_ci(succ)
        rows.append(
            {
                "beta": beta,
                "name": cond,
                "n": len(runs),
                "succ_mean": float(np.mean(succ)),
                "succ_std": float(np.std(succ, ddof=1)) if len(succ) > 1 else 0.0,
                "ci_lo": lo,
                "ci_hi": hi,
                "rew_mean": float(np.mean(rew)),
                "ent_mean": float(np.mean(ent)),
                "top1_mean": float(np.mean(top1)),
                "radr_mean": float(np.mean(radr)),
                "unique_mean": float(np.mean(unique_t)) if unique_t else 0.0,
            }
        )
    rows.sort(key=lambda r: (0.0 if math.isnan(r["beta"]) else r["beta"]))

    # Pixel baseline from Phase 1 if available
    pixel_row = None
    if "pixel_baseline" in p1:
        vals = [r["eval_success_rate"] for r in p1["pixel_baseline"]]
        lo, hi = bootstrap_ci(vals)
        pixel_row = {
            "n": len(vals),
            "succ_mean": float(np.mean(vals)),
            "ci_lo": lo,
            "ci_hi": hi,
        }

    # --- Thesis CSV (always-on; consumed by figures/tikz/exp4_phase2_beta_sweep.tex) ---
    # One row per learned-β condition, plus a final reference row for pixel_baseline
    # (β = NaN; downstream pgfplots reads it from the columns prefixed `pixel_*`).
    csv_path = _THESIS_DATA_DIR / "exp4_phase2_beta_sweep.csv"
    csv_header = [
        "beta",
        "beta_plot",
        "n",
        "succ_mean",
        "succ_lo",
        "succ_hi",
        "unique_mean",
        "ent_mean",
        "pixel_mean",
        "pixel_lo",
        "pixel_hi",
    ]
    csv_rows = []
    p_mean = pixel_row["succ_mean"] if pixel_row is not None else ""
    p_lo = pixel_row["ci_lo"] if pixel_row is not None else ""
    p_hi = pixel_row["ci_hi"] if pixel_row is not None else ""
    # `beta_plot` is a log-safe x coordinate: beta=0 → 1e-7 (matches the source
    # script's `betas_plot = max(b, 1e-7)` shim). Emitted as a fixed-point
    # decimal so pgfplots' parser does not confuse the exponent with an arrow
    # tip when the column is read via x expr.
    for r in rows:
        if math.isnan(r["beta"]):
            continue
        bplot = max(r["beta"], 1e-7)
        csv_rows.append(
            [
                f"{r['beta']:.10f}",
                f"{bplot:.10f}",
                r["n"],
                f"{r['succ_mean']:.6f}",
                f"{r['ci_lo']:.6f}",
                f"{r['ci_hi']:.6f}",
                f"{r['unique_mean']:.6f}",
                f"{r['ent_mean']:.6f}",
                (f"{p_mean:.6f}" if isinstance(p_mean, float) else ""),
                (f"{p_lo:.6f}" if isinstance(p_lo, float) else ""),
                (f"{p_hi:.6f}" if isinstance(p_hi, float) else ""),
            ]
        )
    _write_csv(csv_path, csv_header, csv_rows)

    # Markdown
    lines = []
    lines.append("## Phase 2 β-sweep results (exp-4)")
    lines.append("")
    lines.append(
        "| β | n | eval_success (mean ± 95% CI) | std | reward | mask_ent | top1_mass | radial_r | unique_top1 |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        ci = f"{r['succ_mean']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]"
        beta_str = f"{r['beta']:g}" if not math.isnan(r["beta"]) else r["name"]
        lines.append(
            f"| {beta_str} | {r['n']} | {ci} | {r['succ_std']:.3f} | {r['rew_mean']:.2f} | "
            f"{r['ent_mean']:.2f} | {r['top1_mean']:.2f} | {r['radr_mean']:+.2f} | {r['unique_mean']:.1f} |"
        )

    if pixel_row is not None:
        lines.append(
            f"| **pixel (ref, Phase 1)** | {pixel_row['n']} | "
            f"**{pixel_row['succ_mean']:.3f} [{pixel_row['ci_lo']:.3f}, {pixel_row['ci_hi']:.3f}]** | — | — | — | — | — | — |"
        )
        lines.append("")
        lines.append(
            f"**Gap to pixel baseline:** largest β-value's gap is "
            f"{pixel_row['succ_mean'] - min(r['succ_mean'] for r in rows):+.3f} "
            f"(pixel − worst β), "
            f"smallest gap is {pixel_row['succ_mean'] - max(r['succ_mean'] for r in rows):+.3f} "
            f"(pixel − best β)."
        )

    summary = "\n".join(lines)
    print(summary)
    if args.out_md:
        Path(args.out_md).write_text(summary + "\n")
        print(f"\n[saved to {args.out_md}]")

    # Figure
    if args.out_fig:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from atlas_commons import (
            CONFIDENCE_ALPHA,
            THESIS_COLORS,
            apply_thesis_style,
            custom,
            save_figure,
        )

        apply_thesis_style()

        betas = [r["beta"] for r in rows]
        betas_plot = [max(b, 1e-7) for b in betas]  # log-safe
        means = [r["succ_mean"] for r in rows]
        lo = [r["ci_lo"] for r in rows]
        hi = [r["ci_hi"] for r in rows]
        unique = [r["unique_mean"] for r in rows]
        ent = [r["ent_mean"] for r in rows]

        # 3-row stack with shared log-β x-axis; tall single-column figure.
        # Source canvas = on-page size for bare \includegraphics{...}:
        # 0.95 × \textwidth ≈ 3.927 in wide, 1.45 aspect preserved.
        fig, (ax1, ax2, ax3) = plt.subplots(
            3,
            1,
            figsize=custom(3.927, 1.45),
            sharex=True,
        )
        ax1.set_xscale("log")
        ax1.errorbar(
            betas_plot,
            means,
            yerr=[np.subtract(means, lo), np.subtract(hi, means)],
            marker="o",
            color=THESIS_COLORS["blue"],
            label="learned mask",
        )
        if pixel_row is not None:
            ax1.axhline(
                pixel_row["succ_mean"],
                color=THESIS_COLORS["grey"],
                linestyle="--",
                label=f"pixel baseline ({pixel_row['succ_mean']:.2f})",
            )
            ax1.fill_between(
                betas_plot,
                [pixel_row["ci_lo"]] * len(betas_plot),
                [pixel_row["ci_hi"]] * len(betas_plot),
                color=THESIS_COLORS["grey"],
                alpha=CONFIDENCE_ALPHA,
            )
        ax1.set_ylabel("eval success rate")
        ax1.set_title("β vs task success")
        ax1.legend()

        ax2.plot(betas_plot, unique, marker="o", color=THESIS_COLORS["green"])
        ax2.axhline(1, color=THESIS_COLORS["grey"], linestyle=":", alpha=0.5)
        ax2.axhline(81, color=THESIS_COLORS["grey"], linestyle=":", alpha=0.5)
        ax2.set_ylabel("# unique top-1 tiles across training")
        ax2.set_title("β vs mask dynamism")

        ax3.plot(betas_plot, ent, marker="o", color=THESIS_COLORS["red"])
        ax3.axhline(
            np.log(81),
            color=THESIS_COLORS["grey"],
            linestyle=":",
            alpha=0.5,
            label="uniform log(81)",
        )
        ax3.set_xlabel("entropy-penalty β")
        ax3.set_ylabel("final mask entropy")
        ax3.set_title("β vs mask peakedness")
        ax3.legend()

        plt.tight_layout()
        save_figure(fig, Path(args.out_fig).with_suffix(""))
        print(f"[saved figure to {args.out_fig}]")


if __name__ == "__main__":
    main()
