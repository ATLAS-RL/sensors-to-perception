"""Describe Phase 1 search histories separately from Phase 3 one-axis substitutions.

The default output directory is tmp/phase3-audit. The search summaries
(anova.json, h4_conditional.json and fig3_interaction) describe clustered rows.
Only factorial_summary.json uses bootstrap intervals, within substitution cells.
Use --factorial-only to omit the search histories.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from exp5.analysis.interaction_analysis import (
    conditional_reward_contrast,
    summarize_x_halves,
    two_way_anova,
)


def _hedges_g(a: List[float], b: List[float]) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    pooled = math.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if pooled == 0:
        return 0.0
    d = (a.mean() - b.mean()) / pooled
    j = 1 - 3 / (4 * (na + nb) - 9)
    return float(d * j)


def _bootstrap_ci(
    vals: List[float], n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> Tuple[float, float]:
    if len(vals) < 2:
        m = float(np.mean(vals)) if vals else float("nan")
        return m, m
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=float)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return (
        float(np.percentile(means, 100 * alpha / 2)),
        float(np.percentile(means, 100 * (1 - alpha / 2))),
    )


# ---------------------------------------------------------------------------
# Factorial summary
# ---------------------------------------------------------------------------


# Executed Phase 3 protocol (run 004), distinct from the launcher's planned budget.
PHASE3_BUDGET = {"training_episodes": 50, "eval_episodes": 80, "max_steps": 500}
PHASE3_SEEDS = (42, 123, 456, 789, 1337)


def _load_factorial(
    phase3_dir: Path, budget: dict = PHASE3_BUDGET, seeds: tuple = PHASE3_SEEDS
) -> Dict[str, Dict]:
    """Keep off-protocol records visible but outside the per-label sample."""
    out: Dict[str, Dict] = {}
    for rj in sorted(phase3_dir.glob("*/seed_*/results.json")):
        d = json.loads(rj.read_text())
        label = d["label"]
        entry = out.setdefault(
            label,
            {
                "config_idx": d.get("source_config_idx"),
                "source_method": d.get("source_method"),
                "variant_axis": d.get("variant_axis"),
                "variant_name": d.get("variant_name"),
                "fitnesses": [],
                "seeds": [],
                "expected_budget": budget,
                "excluded": [],
            },
        )
        seed = int(d["seed"])
        actual = {key: d.get("args", {}).get(key) for key in budget}
        completed = d.get("best_fitness_result", {}).get("episodes_completed")
        if actual != budget or completed != budget["eval_episodes"] or seed not in seeds:
            entry["excluded"].append(
                {
                    "path": str(rj.relative_to(phase3_dir)),
                    "seed": seed,
                    "budget": actual,
                    "episodes_completed": completed,
                    "fitness": d["best_fitness"],
                }
            )
            continue
        if seed in entry["seeds"]:
            raise ValueError(f"Duplicate factorial result for {label} seed {seed}")
        entry["fitnesses"].append(float(d["best_fitness"]))
        entry["seeds"].append(seed)
    for entry in out.values():
        entry["missing_seeds"] = sorted(set(seeds) - set(entry["seeds"]))
        entry["complete"] = not entry["missing_seeds"]
    return out


def _factorial_summary(factorial: Dict[str, Dict]) -> Dict[str, Dict]:
    # Group by config_idx so we can compute per-config variant effects.
    by_config: Dict[int, List[Tuple[str, Dict]]] = defaultdict(list)
    for label, e in factorial.items():
        by_config[e["config_idx"]].append((label, e))

    summary: Dict[str, Dict] = {}
    for entries in by_config.values():
        # Find "self" baseline per axis if present.
        self_by_axis: Dict[str, List[float]] = {}
        for _lab, e in entries:
            if e["variant_name"] == "self" and e["complete"]:
                self_by_axis[e["variant_axis"]] = e["fitnesses"]
        for label, e in entries:
            vals = e["fitnesses"]
            self_vals = self_by_axis.get(e["variant_axis"])
            g_vs_self = None
            if e["complete"] and self_vals and e["variant_name"] != "self":
                g_vs_self = _hedges_g(vals, self_vals)
            ci_lo, ci_hi = _bootstrap_ci(vals) if len(vals) > 1 else (None, None)
            summary[label] = {
                **e,
                "n": len(vals),
                "mean": float(np.mean(vals)) if vals else None,
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "hedges_g_vs_self": g_vs_self,
            }
    return summary


# ---------------------------------------------------------------------------
# ANOVA on Phase 1 evals
# ---------------------------------------------------------------------------


def _collect_phase1_evals(phase1_dir: Path) -> Tuple[np.ndarray, np.ndarray, int]:
    """Count each contributing method and seed history once."""
    trajectories = set()
    xs, fs = [], []
    for rj in sorted(phase1_dir.glob("*/seed_*/results.json")):
        d = json.loads(rj.read_text())
        if d["method"] in ("extrinsic_only", "uniform", "hand_tuned"):
            continue
        for rec in d.get("history", []):
            if "x" in rec and len(rec["x"]) == 18:
                trajectories.add((d["method"], d["seed"]))
                xs.append(rec["x"])
                fs.append(rec["fitness"])
    return np.asarray(fs, dtype=float), np.asarray(xs, dtype=float), len(trajectories)


def _anova_on_phase1(fitnesses: np.ndarray, xs: np.ndarray) -> dict:
    reward, richness = summarize_x_halves(xs)
    # Keep the corrected richness grid at the top level for existing readers.
    return {
        **two_way_anova(fitnesses, reward, richness).as_dict(),
        "sensory_axis": "post_hoc_corrected_richness",
        "registered_axis": two_way_anova(fitnesses, reward, xs[:, 5:].mean(axis=1)).as_dict(),
        "estimand": "Row-weighted reduction in residual SS from additive to occupied-cell means",
        "denominator": "Centred total fitness SS across evaluations",
        "scope": "Descriptive only. Adaptive rows cluster within optimiser trajectories.",
    }


def _interaction_report(result: dict) -> List[str]:
    if not result:
        return ["No Phase 1 evaluations.", ""]
    lines = [
        "C-H3 remains unresolved.",
        f"{result['estimand']}. {result['denominator']} = {result['ss_total']:.8f}.",
        "Counts run from low to high quartiles, with reward in rows and sensory score in columns.",
        "",
    ]

    def share(value):
        return f"{value:.8f}" if value is not None else "undefined (constant fitness)"

    for name, grid in [
        ("Registered mean of 13 sensory genes", result["registered_axis"]),
        ("Post hoc corrected richness", result),
    ]:
        lines += [
            f"#### {name}",
            "",
            f"- Cell counts {grid['cell_counts']}",
            f"- Additive and occupied-cell ranks {grid['rank_additive']} and {grid['rank_cell']} "
            f"({grid['df_interaction']} additional degrees of freedom).",
            f"- Previous marginal subtraction SS = {grid['legacy_ss_interaction']:.8f}, "
            f"η² = {share(grid['legacy_eta_sq_interaction'])}.",
            f"- Nested SS = {grid['rss_additive']:.8f} − {grid['ss_residual']:.8f} "
            f"= {grid['ss_interaction']:.8f}, η² = {share(grid['eta_sq_interaction'])}.",
            "",
        ]
    return lines


def _search_summaries(
    fitnesses: np.ndarray, xs: np.ndarray, n_trajectories: int
) -> tuple[dict, dict]:
    scope = {
        "analysis": "descriptive",
        "phase": 1,
        "row": "candidate evaluation",
        "n_obs": len(fitnesses),
        "experimental_unit": "optimizer trajectory",
        "n_trajectories": n_trajectories,
    }
    if not len(fitnesses):
        return scope, scope

    anova = {**scope, **_anova_on_phase1(fitnesses, xs)}
    conditional = {**scope, **_h4_conditional(fitnesses, xs)}
    return anova, conditional


def _h4_conditional(fitnesses: np.ndarray, xs: np.ndarray) -> dict:
    weights, corrected = summarize_x_halves(xs)
    axes = {"registered_naive": xs[:, 5:18].mean(axis=1), "post_hoc_corrected": corrected}
    out = {}
    for axis, scores in axes.items():
        out[axis] = {}
        for grouping in ("global", "within_regime"):
            row = {
                regime: conditional_reward_contrast(fitnesses, weights, scores, regime, grouping)
                for regime in ("full", "impoverished")
            }
            full, imp = row["full"]["g"], row["impoverished"]["g"]
            available = full is not None and imp is not None
            row["signed_gap"] = imp - full if available else None
            row["magnitude_gap"] = abs(imp) - abs(full) if available else None
            out[axis][grouping] = row
    return {
        "analysis": "descriptive",
        "contrast": "Q4 minus Q1 fitness by mean reward weight",
        "gap_order": "impoverished minus full",
        "axes": out,
    }


def _h4_report(results: dict) -> list[str]:
    def display(value):
        return f"{value:+.3f}" if value is not None else "unestimated"

    lines = [
        "### C-H4 · Conditional magnitude",
        "",
        "Descriptive Phase 1 rows clustered within optimiser runs. C-H4 remains unresolved.",
        "Full and impoverished denote the upper and lower sensory halves.",
        "The original analysis used global cutoffs. The thesis specifies within-regime cutoffs.",
        "Hedges’ g compares fitness in Q4 minus Q1 of mean reward weight.",
        "Both gaps subtract full from impoverished, using g and |g| respectively.",
        "",
        "| Sensory axis | Cutoffs | Full Q1/Q2/Q3/Q4 | g | Impoverished Q1/Q2/Q3/Q4 | g | Signed gap | Magnitude gap |",
        "|---|---|---|---:|---|---:|---:|---:|",
    ]
    for axis, groupings in results["axes"].items():
        for grouping, row in groupings.items():
            cells = [axis.replace("_", " "), grouping.replace("_", " ")]
            for regime in ("full", "impoverished"):
                counts = row[regime]["counts_q1_to_q4"]
                cells.extend(["/".join(map(str, counts)), display(row[regime]["g"])])
            cells.extend([display(row["signed_gap"]), display(row["magnitude_gap"])])
            lines.append("| " + " | ".join(cells) + " |")
    return lines + [""]


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _interaction_plot(
    fitnesses: np.ndarray, xs: np.ndarray, trajectories: int, out_path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from atlas_commons import THESIS_COLORS, apply_thesis_style, column, save_figure

    apply_thesis_style()

    r_sum, s_sum = summarize_x_halves(xs)
    # Bin sensory into 2 halves (low = impoverished, high = full), reward into 4 quartiles.
    from exp5.analysis.interaction_analysis import _bin_quantile

    r_bin = _bin_quantile(r_sum, 4)
    s_bin = _bin_quantile(s_sum, 2)

    fig, ax = plt.subplots(figsize=column(0.7))
    for s_label, s_idx, color in [
        ("Lower richness", 0, THESIS_COLORS["red"]),
        ("Higher richness", 1, THESIS_COLORS["blue"]),
    ]:
        means = []
        for r_i in range(4):
            mask = (r_bin == r_i) & (s_bin == s_idx)
            means.append(fitnesses[mask].mean() if mask.any() else np.nan)
        ax.plot(range(1, 5), means, marker="o", color=color, label=s_label)
    ax.set_xticks(range(1, 5))
    ax.set_xlabel("Global reward-weight quartile")
    ax.set_ylabel("Mean fitness")
    ax.set_title(
        "Phase 1 · Means by corrected richness\n"
        f"{len(fitnesses):,} rows in {trajectories} optimizer trajectories"
    )
    ax.legend()
    fig.tight_layout()
    save_figure(fig, Path(out_path).with_suffix(""))


def _search_report(anova: dict, conditional: dict) -> List[str]:
    lines = ["## Phase 1 search histories (descriptive only)", ""]
    if not anova["n_obs"]:
        return lines + ["No eligible search rows.", ""]

    lines += [
        f"{anova['n_obs']:,} candidate evaluations from {anova['n_trajectories']} optimizer trajectories. "
        "The experimental unit is the optimizer trajectory. Adaptive proposals depend on "
        "earlier outcomes, so rows within a trajectory cannot serve as independent replicates.",
        "",
        "### C-H3 · Reward × sensory interaction",
        "",
        *_interaction_report(anova),
        *_h4_report(conditional),
    ]
    return lines


def _factorial_report(factorial: dict, budget: dict, seeds: tuple) -> List[str]:
    lines = [
        "## Phase 3 one-axis substitutions",
        "",
        "These separate runs change one component of a selected configuration at a time. "
        "Each axis has its own self-control. Effects are descriptive.",
        "",
        f"Required budget (train/eval/step cap): {budget['training_episodes']}/"
        f"{budget['eval_episodes']}/{budget['max_steps']}. Expected labels: {seeds}.",
        "Incomplete means are sensitivities only. Both cells must be complete to report g.",
        "",
        "| config | axis | variant | n | mean | g vs self | status |",
        "|-------:|------|---------|--:|------|----------:|--------|",
    ]
    for s in sorted(
        factorial.values(),
        key=lambda entry: (entry["config_idx"], entry["variant_axis"], entry["variant_name"]),
    ):
        g = s["hedges_g_vs_self"]
        g_str = f"{g:+.3f}" if g is not None else "—"
        mean = f"{s['mean']:.5f}" if s["n"] else "—"
        status = "complete" if s["complete"] else f"incomplete, missing {s['missing_seeds']}"
        if s["complete"] and s["variant_name"] != "self" and g is None:
            status += ", no complete self"
        lines.append(
            f"| top{s['config_idx']} | {s['variant_axis']} | {s['variant_name']} | "
            f"{s['n']} | {mean} | {g_str} | {status} |"
        )
    lines.append("")
    for cell in factorial.values():
        for row in cell["excluded"]:
            lines.append(
                f"- Excluded `{row['path']}`, budget {row['budget']}, "
                f"scored {row['episodes_completed']}, fitness {row['fitness']}."
            )

    return lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase1-dir", type=Path, default=Path("tmp/phase1"))
    parser.add_argument("--phase3-dir", type=Path, default=Path("tmp/phase3-factorial"))
    parser.add_argument("--out", type=Path, default=Path("tmp/phase3-audit"))
    for key, value in PHASE3_BUDGET.items():
        parser.add_argument("--" + key.replace("_", "-"), type=int, default=value)
    parser.add_argument("--seeds", default=",".join(map(str, PHASE3_SEEDS)))
    parser.add_argument("--factorial-only", action="store_true", help="Skip Phase 1 and figures")
    args = parser.parse_args()
    seeds = tuple(int(seed) for seed in args.seeds.split(","))
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        parser.error("provide at least two distinct seed labels")
    budget = {key: vars(args)[key] for key in PHASE3_BUDGET}

    args.out.mkdir(parents=True, exist_ok=True)

    # Factorial summary.
    factorial_raw = _load_factorial(args.phase3_dir, budget, seeds)
    if args.factorial_only and not factorial_raw:
        parser.error(f"No factorial results under {args.phase3_dir}")
    factorial = _factorial_summary(factorial_raw)
    (args.out / "factorial_summary.json").write_text(
        json.dumps(factorial, indent=2, allow_nan=False)
    )

    if args.factorial_only:
        lines = _factorial_report(factorial, budget, seeds)
        (args.out / "analysis.md").write_text("\n".join(lines) + "\n")
        return 0

    fs, xs, trajectories = _collect_phase1_evals(args.phase1_dir)
    anova, conditional = _search_summaries(fs, xs, trajectories)
    (args.out / "anova.json").write_text(json.dumps(anova, indent=2, allow_nan=False))
    (args.out / "h4_conditional.json").write_text(
        json.dumps(conditional, indent=2, allow_nan=False)
    )
    if len(fs):
        _interaction_plot(fs, xs, trajectories, args.out / "phase3_figs" / "fig3_interaction.png")

    lines = [
        "# Joint search and substitution study",
        "",
        f"Phase 1 directory `{args.phase1_dir}`",
        "",
        f"Phase 3 directory `{args.phase3_dir}`",
        "",
        *_search_report(anova, conditional),
    ]
    if factorial:
        lines += _factorial_report(factorial, budget, seeds)

    (args.out / "analysis.md").write_text("\n".join(lines))
    print(f"Wrote Phase 3 analysis to {args.out}/")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
