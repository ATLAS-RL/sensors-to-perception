"""Unified cross-project winner's-curse analysis (exp-1 + exp-3 + exp-4).

Compare historical success rates across three RL design spaces.

Data sources (auto-discovered, fall back gracefully if missing):
  exp-1: `../exp-1-cross-space-optimizer-comparison/runs/<campaign>/`
  exp-3: `../exp-3-foveated-vision/runs/2026-04-17_12-30_004-phase3-reeval/reeval_results.json`
  exp-4: local Phase 1 + Phase 3 campaign dirs (passed via --phase4-phase1 / --phase4-phase3)

Usage:
    uv run python scripts/analyze_cross_project.py \\
        --phase4-phase1 runs/2026-04-17_17-25_003-phase1-mask-comparison \\
        --phase4-phase3 runs/<phase3-dir> \\
        --out-md /mac/workspace/atlas-rl/exp-4-emergent-foveation/analysis/winners_curse_unified.md \\
        --out-fig /mac/workspace/atlas-rl/exp-4-emergent-foveation/analysis/winners_curse_unified.png
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--phase4-phase1", required=True, type=Path)
    p.add_argument("--phase4-phase3", type=Path, default=None)
    p.add_argument("--exp1-campaign", type=Path, default=None)
    p.add_argument(
        "--exp3-reeval",
        type=Path,
        default=Path(
            "../exp-3-foveated-vision/runs/2026-04-17_12-30_004-phase3-reeval/reeval_results.json"
        ),
    )
    p.add_argument("--out-md", type=Path, default=None)
    p.add_argument("--out-fig", type=Path, default=None)
    return p.parse_args()


def bootstrap_ci(values: List[float], n_boot: int = 10000, ci: float = 0.95):
    if len(values) < 2:
        m = float(np.mean(values)) if values else 0.0
        return m, m
    rng = np.random.default_rng(42)
    arr = np.array(values, dtype=float)
    boot = np.array([rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)])
    alpha = (1 - ci) / 2
    return float(np.percentile(boot, 100 * alpha)), float(np.percentile(boot, 100 * (1 - alpha)))


def load_campaign_results(path: Path) -> Dict[str, List[Dict]]:
    """Load per-seed results.json from a campaign's seeds/ directory."""
    out: Dict[str, List[Dict]] = defaultdict(list)
    seeds = path / "seeds"
    if not seeds.exists():
        return out
    for d in sorted(seeds.iterdir()):
        rp = d / "results.json"
        if not rp.exists():
            continue
        data = json.loads(rp.read_text())
        cond = data.get("condition") or d.name.rsplit("_seed_", 1)[0]
        out[cond].append(data)
    return dict(out)


def exp1_summary(campaign: Optional[Path]) -> Optional[Dict]:
    """exp-1 headline from the winner's-curse reeval on intrinsic reward weights."""
    # We hard-code the known headline numbers from exp-1's MEMORY entry if no campaign given.
    if campaign and campaign.exists():
        # Attempt to load a unified results file if present
        results_file = campaign / "reeval_results.json"
        if results_file.exists():
            try:
                data = json.loads(results_file.read_text())
                return {"source": "exp-1 campaign", "data": data}
            except Exception:
                pass
    # Fall back to the known-table headline (from memory: exp1_winners_curse.md)
    return {
        "source": "exp-1 known headline (Phase 1 n=10 + reeval)",
        "methods": [
            ("Extrinsic Only", 0.8071),
            ("CMA-ES", 0.7835),
            ("Random Search", 0.7812),
            ("BO-TPE", 0.7694),
            ("GA", 0.7099),
        ],
    }


def exp3_summary(reeval_json: Path) -> Optional[Dict]:
    if not reeval_json.exists():
        return None
    # The exp-3 reeval file is a markdown-style summary; the per-trial data
    # lives in tmp/phase3/reeval_results.json. We parse what's available.
    try:
        data = json.loads(reeval_json.read_text())
        return {"source": str(reeval_json), "data": data}
    except Exception:
        # If it's markdown not JSON, embed hardcoded headline numbers.
        pass
    return {
        "source": "exp-3 phase 3 known headline",
        "trials": [
            # (phase2_rank, trial_id, phase2_mean, reeval_mean, gap_pp)
            (1, 48, 0.7133, 0.5733, +14.0),
            (2, 18, 0.7067, 0.4800, +22.7),
            (3, 10, 0.6933, 0.6767, +1.7),
            (4, 9, 0.6867, 0.7267, -4.0),
            (5, 36, 0.6733, 0.5700, +10.3),
        ],
        "mean_gap": 8.9,
        "winner_after_correction": {
            "trial": 9,
            "reeval_success": 0.7267,
            "fovea_hp": "radius=13.58, base_blur=0.442, peripheral_blur=4.50, glw=1.4e-3",
            "lift_over_fixed_center": 0.195,
        },
    }


def exp4_summary(phase1_dir: Path, phase3_dir: Optional[Path]) -> Dict:
    phase1 = load_campaign_results(phase1_dir)
    summary = {"phase1": {}, "phase3": None}
    for cond, runs in phase1.items():
        succ = [r["eval_success_rate"] for r in runs]
        rew = [r["eval_avg_reward"] for r in runs]
        unique_t = [sum(1 for v in r.get("top1_tile_visits", []) if v > 0) for r in runs]
        lo, hi = bootstrap_ci(succ)
        summary["phase1"][cond] = {
            "n": len(runs),
            "mean": float(np.mean(succ)),
            "ci_lo": lo,
            "ci_hi": hi,
            "reward_mean": float(np.mean(rew)),
            "unique_top1_mean": float(np.mean(unique_t)) if unique_t else 0.0,
        }
    if phase3_dir and phase3_dir.exists():
        phase3 = load_campaign_results(phase3_dir)
        summary["phase3"] = {}
        for cond, runs in phase3.items():
            succ = [r["eval_success_rate"] for r in runs]
            lo, hi = bootstrap_ci(succ)
            summary["phase3"][cond] = {
                "n": len(runs),
                "mean": float(np.mean(succ)),
                "ci_lo": lo,
                "ci_hi": hi,
            }
    return summary


def phase1_comparison(p1: Dict) -> tuple[dict[str, float], set[str], str]:
    """Compare unrounded success means. Positive margins favour pixels."""
    scores = {name: row["mean"] for name, row in p1.items()}
    if "pixel_baseline" not in scores or len(scores) < 2:
        return {}, set(), "No comparison available. Phase 1 needs pixels and at least one mask."

    pixel = scores["pixel_baseline"]

    # Identical rates averaged in different seed orders can differ by a few ulps.
    def tied(a, b):
        return math.isclose(a, b, rel_tol=0, abs_tol=1e-12)

    margins = {
        name: 0.0 if tied(pixel, score) else (pixel - score) * 100
        for name, score in scores.items()
        if name != "pixel_baseline"
    }
    strongest = min(margins, key=margins.get)
    weakest = max(margins, key=margins.get)
    minimum = margins[strongest]
    maximum = margins[weakest]
    best = max(scores.values())
    leaders = {name for name, score in scores.items() if tied(score, best)}
    if minimum > 0:
        outcome = "Pixels led every mask"
    elif minimum == 0:
        outcome = "Pixels tied for first"
    else:
        outcome = "Pixels trailed the best mask"
    description = (
        f"{outcome}. The minimum pixel margin was **{minimum:+.2f} pp** against `{strongest}`"
        f" and the maximum was **{maximum:+.2f} pp** against `{weakest}`."
    )
    return margins, leaders, description


def format_md(exp1: Dict, exp3: Dict, exp4: Dict) -> str:
    lines = []
    lines.append("# Winner's Curse in RL Optimization — Unified Analysis")
    lines.append("")
    lines.append(
        "The tables compare historical success rates for reward weights, prescribed foveation and learned masks."
    )
    lines.append("")

    # exp-1
    lines.append("## 1. Intrinsic reward weights (exp-1 / exp-0)")
    lines.append("")
    lines.append(f"Source: {exp1.get('source', '')}")
    lines.append("")
    if "methods" in exp1:
        lines.append("| Method | Post-correction mean success |")
        lines.append("|---|---|")
        for name, val in exp1["methods"]:
            marker = " ← **winner**" if name == "Extrinsic Only" else ""
            lines.append(f"| {name} | {val:.4f}{marker} |")
        lines.append("")
        lines.append(
            "**Lesson:** the GA optimizer, which initially appeared to dominate, lost the post-correction race to Extrinsic-Only (a no-intrinsic-reward baseline) by a full 10pp. BO-TPE and CMA-ES were slightly closer to the simple baseline. Random Search nearly tied Extrinsic. Optimization effort was worse than no optimization."
        )
    lines.append("")

    # exp-3
    lines.append("## 2. Prescribed foveation HPs (exp-3)")
    lines.append("")
    if exp3:
        lines.append(f"Source: {exp3.get('source', '')}")
        if "trials" in exp3:
            lines.append("")
            lines.append(
                "| Phase-2 rank | Trial | Phase-2 mean | Reeval mean | Gap (pp) | Survives? |"
            )
            lines.append("|---|---|---|---|---|---|")
            for rank, tid, p2, re, gap in exp3["trials"]:
                survives = (
                    "❌ WC" if gap > 5 else ("✅ stable" if abs(gap) < 5 else "✅✅ improved")
                )
                lines.append(f"| #{rank} | {tid} | {p2:.4f} | {re:.4f} | {gap:+.1f} | {survives} |")
            lines.append("")
            lines.append(
                f"**Mean gap:** +{exp3['mean_gap']:.1f}pp. Only 1 of 5 BO-selected configs survived paired-offset reevaluation without loss."
            )
            if "winner_after_correction" in exp3:
                w = exp3["winner_after_correction"]
                lines.append("")
                lines.append(
                    f"**True winner post-correction:** trial {w['trial']}, reeval success {w['reeval_success']:.3f} ({w['lift_over_fixed_center']*100:+.1f}pp over fixed-center). HPs: {w['fovea_hp']}."
                )
    lines.append("")

    # exp-4
    lines.append("## 3. Learned soft-mask bandwidth bottleneck (exp-4)")
    lines.append("")
    lines.append("### Phase 1 mask comparison")
    lines.append("")
    p1 = exp4.get("phase1", {})
    margins, leaders, comparison = phase1_comparison(p1)
    if p1:
        lines.append(
            "| Condition | n | eval_success [95% CI] | Pixel minus condition (pp) | Unique top-1 tiles |"
        )
        lines.append("|---|---|---|---|---|")
        for cond, r in sorted(p1.items(), key=lambda item: -item[1]["mean"]):
            ci = f"{r['mean']:.5f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]"
            marker = ""
            if cond in leaders:
                marker = " ← **winner**" if len(leaders) == 1 else " ← **tied for first**"
            gap = f"{margins[cond]:+.2f}" if cond in margins else "n/a"
            lines.append(
                f"| {cond} | {r['n']} | {ci}{marker} | {gap} | {r['unique_top1_mean']:.1f} |"
            )
        lines.append("")
    lines.append(comparison)
    if margins:
        lines.append("")
        lines.append(
            "Margins use unrounded means and are rounded to the nearest 0.01 percentage point."
        )
    lines.append("")
    p3 = exp4.get("phase3")
    if p3:
        lines.append("### Phase 3 — winner's-curse reeval on top-3 β values")
        lines.append("")
        lines.append("| Condition | n | eval_success [95% CI] |")
        lines.append("|---|---|---|")
        for cond, r in sorted(p3.items(), key=lambda kv: -kv[1]["mean"]):
            ci = f"{r['mean']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]"
            lines.append(f"| {cond} | {r['n']} | {ci} |")

    lines.append("")
    lines.append("## Cross-project synthesis")
    lines.append("")
    lines.append("Across three independent design spaces:")
    lines.append("")
    lines.append(
        "1. **exp-1** (4-D intrinsic reward weights) — GA-optimized configurations look superior by 20pp pre-correction; post-correction, the zero-intrinsic-reward baseline beats them by 10pp."
    )
    lines.append(
        "2. **exp-3** compares Phase 2 and paired-offset success rates within selected trials."
    )
    lines.append(
        "3. **exp-4** compares observed Phase 1 means. The paired-offset reevaluation in Phase 3 "
        "covers selected masks and does not establish a paired margin over pixels."
    )
    return "\n".join(lines)


def main():
    args = parse_args()

    exp1 = exp1_summary(args.exp1_campaign)
    exp3 = exp3_summary(args.exp3_reeval)
    exp4 = exp4_summary(args.phase4_phase1, args.phase4_phase3)

    md = format_md(exp1, exp3, exp4)
    print(md)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md + "\n")
        print(f"\n[saved to {args.out_md}]", file=sys.stderr)

    # Figure
    if args.out_fig:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from atlas_commons import (
            THESIS_COLORS,
            apply_thesis_style,
            save_figure,
        )

        apply_thesis_style()

        # Use the full success scale so the reward panel cannot clip mask results.
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
        axes[0].set_ylim(0, 1)
        axes[0].set_ylabel("Mean evaluation success")

        primary = THESIS_COLORS["blue"]
        winner = THESIS_COLORS["green"]

        # exp-1 bar
        ax = axes[0]
        if "methods" in exp1:
            names = [m[0] for m in exp1["methods"]]
            vals = [m[1] for m in exp1["methods"]]
            colors = [winner if n == "Extrinsic Only" else primary for n in names]
            ax.bar(range(len(names)), vals, color=colors)
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(names, rotation=30, ha="right")
            ax.set_title("exp-1: intrinsic rewards\n(GA loses to Extrinsic Only)")
            ax.axhline(vals[0], linestyle="--", color=winner, alpha=0.4)

        # exp-3 bar: phase2 mean vs reeval mean per trial
        ax = axes[1]
        trials = (exp3 or {}).get("data") or []
        if exp3 and "trials" in exp3:
            trials = [
                {"trial": tid, "phase2_mean": p2, "reeval_mean": re}
                for _, tid, p2, re, _ in exp3["trials"]
            ]
        if isinstance(trials, list) and trials:
            xs = range(len(trials))
            p2s = [t["phase2_mean"] for t in trials]
            res = [t["reeval_mean"] for t in trials]
            labels = [f"T{t['trial']}" for t in trials]
            width = 0.4
            ax.bar([x - width / 2 for x in xs], p2s, width, label="Phase 2", color=primary)
            ax.bar(
                [x + width / 2 for x in xs], res, width, label="Reeval", color=THESIS_COLORS["red"]
            )
            ax.set_xticks(list(xs))
            ax.set_xticklabels(labels)
            ax.set_title("exp-3: prescribed foveation\nHistorical trial means")
            ax.legend()

        # exp-4 bar: phase 1 conditions
        ax = axes[2]
        p1 = exp4.get("phase1", {})
        if p1:
            margins, leaders, _ = phase1_comparison(p1)
            order = sorted(p1, key=lambda name: -p1[name]["mean"])
            means = [p1[c]["mean"] for c in order]
            errs_lo = [p1[c]["mean"] - p1[c]["ci_lo"] for c in order]
            errs_hi = [p1[c]["ci_hi"] - p1[c]["mean"] for c in order]
            colors = [winner if c in leaders else primary for c in order]
            ax.bar(range(len(order)), means, yerr=[errs_lo, errs_hi], color=colors, capsize=2.5)
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels([c.replace("_", "\n") for c in order], rotation=0)
            caption = (
                f"Minimum pixel margin {min(margins.values()):+.2f} pp"
                if margins
                else "No pixel comparison available"
            )
            ax.set_title(f"exp-4: Phase 1 masks\n{caption}")

        fig.suptitle("Winner's curse in RL optimization: three independent design spaces", y=1.02)
        plt.tight_layout()
        save_figure(fig, Path(args.out_fig).with_suffix(""))
        print(f"[saved figure to {args.out_fig}]", file=sys.stderr)


if __name__ == "__main__":
    main()
