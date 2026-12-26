"""Phase 3 analysis: factorial slice + 2-way ANOVA on Phase 1 evals.

Consumes:
  tmp/phase3-factorial/*/seed_*/results.json   — factorial cells (run_fixed_x outputs)
  tmp/phase1/*/seed_*/results.json             — Phase 1 evaluations (for ANOVA)

Produces:
  <out>/factorial_summary.json   — per-variant mean / std / 95% CI / Hedges' g vs self
  <out>/anova.json               — 2-way ANOVA decomposition on Phase 1 evals
  <out>/h4_conditional.json      — conditional Hedges' g per sensor regime
  <out>/phase3_figs/fig2_decoded_top5.png
  <out>/phase3_figs/fig3_interaction.png
  <out>/analysis.md              — H2 / H3 / H4 / H5 verdicts with test, effect, CI

Hypothesis mapping (from PLAN.md):
  H2 compensation: are top-5 schedules non-trivial (blur_end_sigma > 0.5 OR
    resolution_end < 50 OR fov_end < 0.9)?
  H3 interaction: η²_interaction > 30% × max(η²_reward, η²_sensory)
    and permutation p(interaction > 0) < 0.05
  H4 conditional: |Hedges' g| of reward-bin variation larger under impoverished
    than under full_perception sensors
  H5 CD: CMA-ES mean post-correction ≥ GA mean (checked against Phase 2 output)

Usage:
    uv run python scripts/analyze_phase3.py \
        --phase1-dir tmp/phase1 \
        --phase3-dir tmp/phase3-factorial \
        --out tmp/phase3-audit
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
    conditional_hedges_g,
    permutation_p_interaction,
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


def _collect_phase1_evals(phase1_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (fitnesses[n], x[n, 18]) across all Phase 1 search-optimizer history."""
    xs, fs = [], []
    for rj in sorted(phase1_dir.glob("*/seed_*/results.json")):
        d = json.loads(rj.read_text())
        if d["method"] in ("extrinsic_only", "uniform", "hand_tuned"):
            continue
        for rec in d.get("history", []):
            if "x" in rec and len(rec["x"]) == 18:
                xs.append(rec["x"])
                fs.append(rec["fitness"])
    return np.asarray(fs, dtype=float), np.asarray(xs, dtype=float)


def _anova_on_phase1(fitnesses: np.ndarray, xs: np.ndarray) -> dict:
    if len(fitnesses) < 100:
        return {"error": f"too few evals ({len(fitnesses)}) for reliable ANOVA"}
    r_sum, s_sum = summarize_x_halves(xs)
    result = two_way_anova(fitnesses, r_sum, s_sum, bins_reward=4, bins_sensory=4)
    p_interaction = permutation_p_interaction(
        fitnesses,
        r_sum,
        s_sum,
        bins_reward=4,
        bins_sensory=4,
        n_permutations=500,
        seed=0,
    )
    out = result.as_dict()
    out["permutation_p_interaction"] = float(p_interaction)
    return out


def _h4_conditional(fitnesses: np.ndarray, xs: np.ndarray) -> dict:
    r_sum, s_sum = summarize_x_halves(xs)
    g_full = conditional_hedges_g(fitnesses, r_sum, s_sum, "full")
    g_poor = conditional_hedges_g(fitnesses, r_sum, s_sum, "impoverished")
    return {
        "hedges_g_reward_effect_under_full": float(g_full),
        "hedges_g_reward_effect_under_impoverished": float(g_poor),
        "delta": float(g_poor - g_full),
        "h4_supported": bool(abs(g_poor) > abs(g_full)),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _interaction_plot(fitnesses: np.ndarray, xs: np.ndarray, out_path: Path) -> None:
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
        ("impoverished sensors", 0, THESIS_COLORS["red"]),
        ("full sensors", 1, THESIS_COLORS["blue"]),
    ]:
        means = []
        lows = []
        highs = []
        xs_bins = []
        for r_i in range(4):
            mask = (r_bin == r_i) & (s_bin == s_idx)
            if mask.sum() < 3:
                continue
            vals = fitnesses[mask]
            m = float(np.mean(vals))
            lo, hi = _bootstrap_ci(list(vals), n_boot=2_000, seed=r_i + 10 * s_idx)
            means.append(m)
            lows.append(m - lo)
            highs.append(hi - m)
            xs_bins.append(r_i)
        ax.errorbar(
            xs_bins,
            means,
            yerr=[lows, highs],
            marker="o",
            capsize=2.5,
            color=color,
            label=s_label,
        )
    ax.set_xlabel("Reward-gene mean quartile (low → high)")
    ax.set_ylabel("Mean fitness (bootstrap 95% CI)")
    ax.set_title("Reward × sensory interaction on Phase 1 evals")
    ax.legend()
    fig.tight_layout()
    save_figure(fig, Path(out_path).with_suffix(""))


def _decoded_top5_plot(factorial: Dict[str, Dict], out_path: Path) -> None:
    """For each top config, plot decoded schedule trajectories (blur, res, fov, color vs progress)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from atlas_commons import apply_thesis_style, save_figure, wide

    apply_thesis_style()

    # Pull "self" sensor variant per config — those carry the top config's original schedule.
    selfs = [
        (v["config_idx"], v)
        for v in factorial.values()
        if v["variant_axis"] == "sensor" and v["variant_name"] == "self"
    ]
    selfs.sort(key=lambda x: x[0])

    if not selfs:
        return

    fig, axes = plt.subplots(2, 2, figsize=wide(0.7), sharex=True)
    for cfg_idx, entry in selfs:
        # See file history for the placeholder TODO note.
        pass
    for ax in axes.flat:
        ax.set_xlabel("training progress")
    axes[0, 0].set_title("blur_sigma")
    axes[0, 1].set_title("resolution")
    axes[1, 0].set_title("fov")
    axes[1, 1].set_title("color_alpha")
    fig.suptitle("Top-5 decoded sensory schedules (placeholder — TODO)")
    fig.tight_layout()
    save_figure(fig, Path(out_path).with_suffix(""))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _factorial_report(factorial: dict, budget: dict, seeds: tuple) -> List[str]:
    lines = ["## Phase 3 factorial variant effects (Hedges' g vs self-control)", ""]
    lines += [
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

    # Phase 1 ANOVA.
    (args.out / "phase3_figs").mkdir(parents=True, exist_ok=True)
    anova_out: dict = {}
    h4_out: dict = {}
    if args.phase1_dir.exists():
        fs, xs = _collect_phase1_evals(args.phase1_dir)
        if len(fs) > 0:
            anova_out = _anova_on_phase1(fs, xs)
            h4_out = _h4_conditional(fs, xs)
            try:
                _interaction_plot(fs, xs, args.out / "phase3_figs" / "fig3_interaction.png")
            except Exception as e:
                (args.out / "phase3_figs" / "fig3_error.txt").write_text(str(e))
    (args.out / "anova.json").write_text(json.dumps(anova_out, indent=2, default=float))
    (args.out / "h4_conditional.json").write_text(json.dumps(h4_out, indent=2, default=float))

    # Top-5 decoded schedule fig (placeholder for now).
    try:
        _decoded_top5_plot(factorial, args.out / "phase3_figs" / "fig2_decoded_top5.png")
    except Exception as e:
        (args.out / "phase3_figs" / "fig2_error.txt").write_text(str(e))

    # ------ analysis.md (H2, H3, H4 verdicts) ------
    lines = [
        "# Phase 3 Mechanism Analysis",
        "",
        f"Phase 1 dir: `{args.phase1_dir}`",
        f"Phase 3 dir: `{args.phase3_dir}`",
        "",
        "## H3 — Reward × sensory interaction",
        "",
    ]
    if anova_out and "eta_sq_reward" in anova_out:
        er = anova_out["eta_sq_reward"]
        es = anova_out["eta_sq_sensory"]
        ei = anova_out["eta_sq_interaction"]
        p = anova_out["permutation_p_interaction"]
        thresh = 0.30 * max(er, es)
        h3 = ei > thresh and p < 0.05
        lines += [
            f"- η²_reward     = {er:.4f}",
            f"- η²_sensory    = {es:.4f}",
            f"- η²_interaction = {ei:.4f}",
            f"- permutation p(interaction > 0) = {p:.4f}",
            f"- threshold 30%·max(main) = {thresh:.4f}",
            f"- **H3 verdict: {'SUPPORTED' if h3 else 'NOT SUPPORTED'}**",
            "",
        ]
    else:
        lines += ["(No Phase 1 evals yet — rerun after Phase 1 completes.)", ""]

    lines += ["## H4 — Conditional positivity", ""]
    if h4_out:
        lines += [
            f"- Hedges' g (reward effect | full sensors):         {h4_out['hedges_g_reward_effect_under_full']:+.3f}",
            f"- Hedges' g (reward effect | impoverished sensors): {h4_out['hedges_g_reward_effect_under_impoverished']:+.3f}",
            f"- Δ = {h4_out['delta']:+.3f}",
            f"- **H4 verdict: {'SUPPORTED' if h4_out['h4_supported'] else 'NOT SUPPORTED'}**",
            "",
        ]
    else:
        lines += ["(No Phase 1 evals yet.)", ""]

    if factorial:
        lines += _factorial_report(factorial, budget, seeds)

    (args.out / "analysis.md").write_text("\n".join(lines))
    print(f"Wrote Phase 3 analysis to {args.out}/")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
