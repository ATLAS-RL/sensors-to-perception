"""Phase 1 analysis for exp-5 joint-space campaign.

Reads results.json files under tmp/phase1/<method>/seed_<NNNN>/, produces:

    <out>/summary.json            — per-method mean/std/95%-bootstrap-CI
    <out>/pairwise.json           — 21 pairs: Hedges' g + Welch raw p + Holm-adjusted p
    <out>/anytime.png             — best-so-far vs eval idx (mean ± std over seeds)
    <out>/best_x_top5.json        — top-5 configs with decoded (chromosome, schedule)
    <out>/results_table.md        — markdown + LaTeX leaderboard
    <out>/analysis.md             — narrative summary with rankings + pairwise sig

If reevaluation.json files exist (produced by Phase 2), also writes:

    <out>/gap_robustness.json     — per-method mean winner's-curse gap
    <out>/gap_robustness.md       — ranked gap table + pairwise gap comparison

Usage:
    uv run python scripts/analyze_phase1.py --results-dir tmp/phase1 --out tmp/phase1-analysis
"""

from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

METHODS_ORDER = [
    "ga",
    "random_search",
    "bayesian_opt",
    "cma_es",
    "extrinsic_only",
    "uniform",
    "hand_tuned",
]
METHOD_LABEL = {
    "ga": "GA",
    "random_search": "Random Search",
    "bayesian_opt": "Bayesian Opt (TPE)",
    "cma_es": "CMA-ES",
    "extrinsic_only": "Extrinsic Only",
    "uniform": "Uniform",
    "hand_tuned": "Hand-tuned",
}


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


def load_results(results_dir: Path) -> Dict[str, List[dict]]:
    """Returns {method: [results_dict, ...]} sorted by seed."""
    by_method: Dict[str, List[dict]] = {}
    for p in sorted(results_dir.glob("*/seed_*/results.json")):
        d = json.loads(p.read_text())
        by_method.setdefault(d["method"], []).append(d)
    return by_method


def load_reevals(results_dir: Path) -> Dict[str, Dict[int, Dict[str, float]]]:
    """Returns {method: {seed: {a_gap, b_gap, orig_fitness, reeval_a, reeval_b}}}.

    `a` = reevaluation.json (first offset, typically +10000).
    `b` = reevaluation_b.json (second offset, typically +20000; optional).
    """
    out: Dict[str, Dict[int, Dict[str, float]]] = {}
    for p in sorted(results_dir.glob("*/seed_*/results.json")):
        method = p.parent.parent.name
        seed = int(p.parent.name.split("_")[1])
        entry = out.setdefault(method, {}).setdefault(seed, {})
        for name, key_gap, key_reeval in (
            ("reevaluation.json", "a", "reeval_a"),
            ("reevaluation_b.json", "b", "reeval_b"),
        ):
            f = p.parent / name
            if f.exists():
                d = json.loads(f.read_text())
                entry[key_gap] = float(d["gap"])
                entry["orig"] = float(d["orig_fitness"])
                entry[key_reeval] = float(d["reeval_fitness"])
    return out


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------


def bootstrap_ci(
    values: List[float],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float]:
    if rng is None:
        rng = np.random.default_rng(0)
    arr = np.asarray(values, dtype=float)
    if len(arr) < 2:
        return float(arr[0]) if len(arr) else float("nan"), (
            float(arr[0]) if len(arr) else float("nan")
        )
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 100 * alpha / 2)), float(
        np.percentile(means, 100 * (1 - alpha / 2))
    )


def hedges_g(a: List[float], b: List[float]) -> float:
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


def welch_p(a: List[float], b: List[float]) -> float:
    try:
        from scipy import stats

        t, p = stats.ttest_ind(a, b, equal_var=False)
        return float(p)
    except ImportError:
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        if len(a) < 2 or len(b) < 2:
            return float("nan")
        va, vb = a.var(ddof=1), b.var(ddof=1)
        se = math.sqrt(va / len(a) + vb / len(b))
        if se == 0:
            return 1.0
        t = abs(a.mean() - b.mean()) / se
        return 2 * (1 - 0.5 * (1 + math.erf(t / math.sqrt(2))))


def holm_bonferroni(p_values: List[float]) -> List[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        adj_i = min(1.0, (m - rank) * p_values[idx])
        running = max(running, adj_i)
        adj[idx] = running
    return adj


# ---------------------------------------------------------------------------
# Per-method / pairwise
# ---------------------------------------------------------------------------


def per_method_stats(data: Dict[str, List[dict]], rng: np.random.Generator) -> Dict[str, dict]:
    out = {}
    for method, runs in data.items():
        fs = [r["best_fitness"] for r in runs]
        mean = float(np.mean(fs))
        std = float(np.std(fs, ddof=1)) if len(fs) > 1 else 0.0
        ci_lo, ci_hi = bootstrap_ci(fs, rng=rng) if len(fs) > 1 else (mean, mean)
        out[method] = {
            "n": len(fs),
            "mean": mean,
            "std": std,
            "min": float(np.min(fs)),
            "max": float(np.max(fs)),
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "fitnesses": fs,
            "seeds": [int(r["seed"]) for r in runs],
        }
    return out


def pairwise_compare(data: Dict[str, List[dict]]) -> List[dict]:
    methods = [m for m in METHODS_ORDER if m in data]
    p_values: List[float] = []
    entries: List[dict] = []
    for a, b in combinations(methods, 2):
        fa = [r["best_fitness"] for r in data[a]]
        fb = [r["best_fitness"] for r in data[b]]
        g = hedges_g(fa, fb)
        p = welch_p(fa, fb)
        entries.append(
            {
                "a": a,
                "b": b,
                "hedges_g": g,
                "mean_diff": float(np.mean(fa) - np.mean(fb)),
                "p": p,
            }
        )
        p_values.append(p)
    if p_values:
        adj = holm_bonferroni([p if not math.isnan(p) else 1.0 for p in p_values])
        for e, a in zip(entries, adj):
            e["p_holm"] = a
    return entries


# ---------------------------------------------------------------------------
# Top-5 decoded configs
# ---------------------------------------------------------------------------


def top5_decoded(data: Dict[str, List[dict]]) -> List[dict]:
    """Top-5 (best_fitness, method, seed, best_x, decoded) across all search runs."""
    # Only consider black-box optimizers for top-5 (fixed baselines are all same x).
    search = {k: v for k, v in data.items() if k not in ("extrinsic_only", "uniform", "hand_tuned")}
    rows: List[dict] = []
    for method, runs in search.items():
        for r in runs:
            rows.append(
                {
                    "method": method,
                    "seed": int(r["seed"]),
                    "best_fitness": float(r["best_fitness"]),
                    "best_x": [float(v) for v in r["best_x"]],
                    "dimensionality": int(r.get("dimensionality", len(r["best_x"]))),
                }
            )
    rows.sort(key=lambda r: -r["best_fitness"])
    top5 = rows[:5]

    # Try to decode each to chromosome + schedule for human-readable display.
    try:
        from exp5.design_spaces.joint import JointDesignSpace

        js = JointDesignSpace()
        for r in top5:
            if r["dimensionality"] == 18:
                chromo, schedule = js.decode(np.asarray(r["best_x"]))
                r["decoded_reward"] = (
                    chromo.to_dict() if hasattr(chromo, "to_dict") else list(chromo.to_array())
                )
                r["decoded_sensory"] = schedule.to_dict()
    except Exception as e:
        # Keep the raw best_x if decode pathway isn't available in analysis env.
        for r in top5:
            r["decode_error"] = str(e)
    return top5


# ---------------------------------------------------------------------------
# Anytime plot
# ---------------------------------------------------------------------------


def anytime_plot(data: Dict[str, List[dict]], path: Path) -> None:
    import csv as _csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from atlas_commons import (
        CONFIDENCE_ALPHA,
        apply_thesis_style,
        custom,
        get_color_cycle,
        save_figure,
    )

    apply_thesis_style()

    # Source canvas = on-page size for bare \includegraphics{...}:
    # 0.9 × \textwidth ≈ 3.721 in, 0.62 aspect.
    fig, ax = plt.subplots(figsize=custom(3.721, 0.62))
    search_methods = [
        m for m in METHODS_ORDER if m not in ("extrinsic_only", "uniform", "hand_tuned")
    ]
    fixed_methods = [m for m in ("extrinsic_only", "uniform", "hand_tuned") if data.get(m)]
    colors = get_color_cycle(len(search_methods) + len(fixed_methods))

    # Collect curve data for CSV emission alongside the matplotlib plot.
    csv_curves: Dict[str, Dict[str, np.ndarray]] = {}
    csv_fixed: Dict[str, float] = {}
    csv_max_len = 0

    for i, m in enumerate(search_methods):
        runs = data.get(m, [])
        if not runs:
            continue
        max_len = max((len(r.get("history", [])) for r in runs), default=0)
        if max_len == 0:
            continue
        curves = []
        for r in runs:
            hist = r.get("history", [])
            if not hist:
                continue
            best = -float("inf")
            curve = []
            for h in hist:
                best = max(best, h["fitness"])
                curve.append(best)
            while len(curve) < max_len:
                curve.append(curve[-1])
            curves.append(curve[:max_len])
        if not curves:
            continue
        arr = np.asarray(curves)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        xs = np.arange(1, max_len + 1)
        ax.plot(xs, mean, color=colors[i], label=METHOD_LABEL[m])
        ax.fill_between(xs, mean - std, mean + std, alpha=CONFIDENCE_ALPHA, color=colors[i])

        csv_curves[m] = {"mean": mean, "lo": mean - std, "hi": mean + std}
        csv_max_len = max(csv_max_len, max_len)

    # Fixed baselines as horizontal lines.
    for j, m in enumerate(fixed_methods):
        runs = data[m]
        mean = float(np.mean([r["best_fitness"] for r in runs]))
        ax.axhline(
            mean,
            linestyle="--",
            alpha=0.5,
            color=colors[len(search_methods) + j],
            label=f"{METHOD_LABEL[m]} (fixed)",
        )
        csv_fixed[m] = mean

    ax.set_xlabel("# evaluations")
    ax.set_ylabel("Best fitness so far (mean ± std over seeds)")
    ax.set_title("Phase 1 anytime convergence — 18-D joint reward × sensory space")
    ax.legend(loc="lower right", ncol=2)
    fig.tight_layout()
    save_figure(fig, Path(path).with_suffix(""))

    # ---- CSV emit for thesis pgfplots standalone ----
    # path: thesis at <repo_root>/../thesis/figures/data/exp5_anytime.csv
    # This script lives at <repo>/scripts/, so go up two levels.
    try:
        repo_root = Path(__file__).resolve().parent.parent
        thesis_data_dir = repo_root.parent / "thesis" / "figures" / "data"
        thesis_data_dir.mkdir(parents=True, exist_ok=True)
        csv_path = thesis_data_dir / "exp5_anytime.csv"

        # Pad/truncate every search-method curve to csv_max_len for a single
        # rectangular table; pad by repeating the last value (matches the
        # matplotlib plot's flat-tail behaviour).
        def _pad(arr: np.ndarray, n: int) -> np.ndarray:
            if len(arr) >= n:
                return arr[:n]
            return np.concatenate([arr, np.full(n - len(arr), arr[-1])])

        header = ["step"]
        for m in search_methods:
            if m in csv_curves:
                header += [f"{m}_mean", f"{m}_lo", f"{m}_hi"]
        for m in fixed_methods:
            if m in csv_fixed:
                header += [f"{m}_mean"]

        with csv_path.open("w", newline="") as fh:
            w = _csv.writer(fh)
            w.writerow(header)
            for step in range(1, csv_max_len + 1):
                row = [step]
                for m in search_methods:
                    if m not in csv_curves:
                        continue
                    row += [
                        float(_pad(csv_curves[m]["mean"], csv_max_len)[step - 1]),
                        float(_pad(csv_curves[m]["lo"], csv_max_len)[step - 1]),
                        float(_pad(csv_curves[m]["hi"], csv_max_len)[step - 1]),
                    ]
                for m in fixed_methods:
                    if m in csv_fixed:
                        row.append(csv_fixed[m])
                w.writerow(row)
        print(f"[csv] {csv_path}")
    except Exception as exc:
        print(f"[csv] failed to write exp5_anytime.csv: {exc}")


# ---------------------------------------------------------------------------
# Markdown / LaTeX tables
# ---------------------------------------------------------------------------


def results_table_md(stats: Dict[str, dict]) -> str:
    ranked = sorted(
        [(m, stats[m]) for m in stats if stats[m]["n"] > 0],
        key=lambda kv: -kv[1]["mean"],
    )
    lines = [
        "## Phase 1 leaderboard (pre-reeval)",
        "",
        "| Rank | Method | Mean | Std | 95% CI | n |",
        "|-----:|--------|-----:|----:|--------|--:|",
    ]
    for i, (m, s) in enumerate(ranked, 1):
        lines.append(
            f"| {i} | {METHOD_LABEL[m]} | {s['mean']:.4f} | {s['std']:.4f} | "
            f"[{s['ci_lo']:.4f}, {s['ci_hi']:.4f}] | {s['n']} |"
        )
    return "\n".join(lines)


def latex_table(stats: Dict[str, dict]) -> str:
    ranked = sorted(
        [(m, stats[m]) for m in stats if stats[m]["n"] > 0],
        key=lambda kv: -kv[1]["mean"],
    )
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Method & Mean & Std & 95\% CI & $n$ \\",
        r"\midrule",
    ]
    for m, s in ranked:
        lines.append(
            f"{METHOD_LABEL[m]} & {s['mean']:.4f} & {s['std']:.4f} & "
            f"[{s['ci_lo']:.4f}, {s['ci_hi']:.4f}] & {s['n']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def pairwise_md(pairs: List[dict]) -> str:
    lines = [
        "## Pairwise comparisons (Welch + Holm-Bonferroni across 21 pairs)",
        "",
        "| A | B | Mean diff (A−B) | Hedges' g | raw p | Holm p |",
        "|---|---|---------------:|----------:|------:|-------:|",
    ]
    for e in sorted(pairs, key=lambda x: x.get("p_holm", 1.0)):
        lines.append(
            f"| {METHOD_LABEL[e['a']]} | {METHOD_LABEL[e['b']]} | "
            f"{e['mean_diff']:+.4f} | {e['hedges_g']:+.3f} | "
            f"{e['p']:.4g} | {e.get('p_holm', float('nan')):.4g} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Winner's-curse gap analysis (runs only if reeval sidecar files exist)
# ---------------------------------------------------------------------------


def gap_robustness(
    reevals: Dict[str, Dict[int, Dict[str, float]]],
) -> Tuple[Dict[str, dict], List[dict]]:
    per_method: Dict[str, dict] = {}
    per_method_values: Dict[str, List[float]] = {}
    for method, seeds in reevals.items():
        mean_gaps: List[float] = []
        ranges: List[float] = []
        n_both = 0
        for entry in seeds.values():
            gaps = [v for k, v in entry.items() if k in ("a", "b")]
            if not gaps:
                continue
            mean_gaps.append(float(np.mean(gaps)))
            if "a" in entry and "b" in entry:
                ranges.append(abs(entry["a"] - entry["b"]))
                n_both += 1
        if not mean_gaps:
            continue
        per_method_values[method] = mean_gaps
        per_method[method] = {
            "n": len(mean_gaps),
            "n_both_passes": n_both,
            "mean_gap": float(np.mean(mean_gaps)),
            "std_gap": float(np.std(mean_gaps, ddof=1)) if len(mean_gaps) > 1 else 0.0,
            "mean_range_ab": float(np.mean(ranges)) if ranges else float("nan"),
            "p_vs_zero": welch_p(mean_gaps, [0.0] * len(mean_gaps)),
        }

    methods = [m for m in METHODS_ORDER if m in per_method_values]
    entries: List[dict] = []
    p_values: List[float] = []
    for a, b in combinations(methods, 2):
        fa = per_method_values[a]
        fb = per_method_values[b]
        g = hedges_g(fa, fb)
        p = welch_p(fa, fb)
        entries.append(
            {
                "a": a,
                "b": b,
                "mean_diff": float(np.mean(fa) - np.mean(fb)),
                "hedges_g": g,
                "p": p,
            }
        )
        p_values.append(p)
    if p_values:
        adj = holm_bonferroni([p if not math.isnan(p) else 1.0 for p in p_values])
        for e, adj_p in zip(entries, adj):
            e["p_holm"] = adj_p
    return per_method, entries


def gap_robustness_md(per_method: Dict[str, dict], pairs: List[dict]) -> str:
    lines = [
        "## Winner's-curse gap (pair-averaged over reeval offsets where available)",
        "",
        "| Method | n | n_both | Mean gap | Std gap | Mean |Δ_ab| | p(gap≠0) |",
        "|--------|--:|-------:|---------:|--------:|-------------:|---------:|",
    ]
    rank = sorted(per_method.items(), key=lambda kv: -kv[1]["mean_gap"])
    for method, s in rank:
        range_str = f"{s['mean_range_ab']:.4f}" if not math.isnan(s["mean_range_ab"]) else "—"
        lines.append(
            f"| {METHOD_LABEL[method]} | {s['n']} | {s['n_both_passes']} | "
            f"{s['mean_gap']:+.4f} | {s['std_gap']:.4f} | {range_str} | {s['p_vs_zero']:.4g} |"
        )
    lines += [
        "",
        "### Pairwise gap-by-method (Welch + Holm)",
        "",
        "| A | B | Δmean-gap | Hedges' g | raw p | Holm p |",
        "|---|---|----------:|----------:|------:|-------:|",
    ]
    for e in sorted(pairs, key=lambda x: x.get("p_holm", 1.0)):
        lines.append(
            f"| {METHOD_LABEL[e['a']]} | {METHOD_LABEL[e['b']]} | "
            f"{e['mean_diff']:+.4f} | {e['hedges_g']:+.3f} | "
            f"{e['p']:.4g} | {e.get('p_holm', float('nan')):.4g} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("tmp/phase1"))
    parser.add_argument("--out", type=Path, default=Path("tmp/phase1-analysis"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    data = load_results(args.results_dir)
    if not data:
        print(f"No results under {args.results_dir}")
        return 1
    rng = np.random.default_rng(0)
    stats = per_method_stats(data, rng)
    pairs = pairwise_compare(data)
    top5 = top5_decoded(data)

    (args.out / "summary.json").write_text(json.dumps(stats, indent=2, default=float))
    (args.out / "pairwise.json").write_text(json.dumps(pairs, indent=2, default=float))
    (args.out / "best_x_top5.json").write_text(json.dumps(top5, indent=2, default=float))

    table_md = results_table_md(stats)
    pairs_md = pairwise_md(pairs)
    (args.out / "results_table.md").write_text(
        table_md + "\n\n" + pairs_md + "\n\n## LaTeX\n\n```latex\n" + latex_table(stats) + "\n```\n"
    )

    try:
        anytime_plot(data, args.out / "anytime.pdf")
    except Exception as exc:
        (args.out / "plot_errors.txt").write_text(str(exc))

    # Optional winner's-curse gap analysis.
    reevals = load_reevals(args.results_dir)
    has_reevals = any(any(v for v in s.values()) for s in reevals.values())
    if has_reevals:
        per_method, gap_pairs = gap_robustness(reevals)
        (args.out / "gap_robustness.json").write_text(
            json.dumps({"per_method": per_method, "pairwise": gap_pairs}, indent=2, default=float)
        )
        (args.out / "gap_robustness.md").write_text(gap_robustness_md(per_method, gap_pairs))

    # analysis.md narrative.
    lines = [
        "# Phase 1 Analysis",
        "",
        f"Results dir: `{args.results_dir}`",
        "",
        table_md,
        "",
        pairs_md,
        "",
    ]
    if top5:
        lines += [
            "## Top-5 configs",
            "",
            "| # | method | seed | fitness | reward_genes (first 5) |",
            "|--:|--------|-----:|--------:|------------------------|",
        ]
        for i, r in enumerate(top5, 1):
            short = [round(v, 3) for v in r["best_x"][:5]]
            lines.append(
                f"| {i} | {METHOD_LABEL[r['method']]} | {r['seed']} | "
                f"{r['best_fitness']:.4f} | {short} |"
            )
    if has_reevals:
        per_method, gap_pairs = gap_robustness(reevals)
        lines += ["", gap_robustness_md(per_method, gap_pairs)]
    (args.out / "analysis.md").write_text("\n".join(lines))

    print(f"Wrote analysis to {args.out}/")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
