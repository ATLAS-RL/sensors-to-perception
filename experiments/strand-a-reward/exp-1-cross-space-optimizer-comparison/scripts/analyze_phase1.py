"""Phase 1 analysis: per-scale per-method stats, pairwise Hedges' g, anytime curves.

Usage:
    uv run python scripts/analyze_phase1.py \
        --sanity tmp/phase1-sanity \
        --mid tmp/phase1-mid \
        --full tmp/phase1-full \
        --out tmp/phase1-analysis

Writes:
    <out>/summary.json            — per (scale, method) mean/std/95% bootstrap CI
    <out>/pairwise_full.json      — all pairs at full scale with Hedges' g + Holm p
    <out>/results_table.md        — markdown + LaTeX table for the paper
    <out>/scale_ladder.png        — mean fitness vs budget, one line per method
    <out>/anytime_full.png        — best-so-far vs eval idx (full scale, per-method)
    <out>/analysis.md             — narrative summary of findings
"""

from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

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


def load_scale(root: Path) -> Dict[str, List[dict]]:
    by_method: Dict[str, List[dict]] = {}
    for p in sorted(root.glob("*/seed_*/results.json")):
        # Audit F11: restrict discovery to the 7 Craftax method dirs (METHODS_ORDER).
        # tmp/phase1-full also holds yahpo_* surrogate cells and bohb/hyperband_tpe
        # dirs added by later sub-studies; the original run-014 analysis predated
        # them. Filter on the top-level method dir name (the robust discriminator --
        # yahpo results.json carry a colliding-looking `method` field like
        # "ga_yahpo_lcbench") so no extra cell enters any raw or corrected statistic.
        if p.parent.parent.name not in METHODS_ORDER:
            continue
        d = json.loads(p.read_text())
        by_method.setdefault(d["method"], []).append(d)
    return by_method


def bootstrap_ci(
    values: List[float],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> Tuple[float, float]:
    if rng is None:
        rng = np.random.default_rng(0)
    arr = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return lo, hi


def hedges_g(a: List[float], b: List[float]) -> float:
    """Hedges' g: small-sample unbiased Cohen's d. Positive means a > b."""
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
    """Welch's t-test two-sided p-value. Uses scipy if available, otherwise normal approx."""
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
    """Apply Holm-Bonferroni correction. Returns list of adjusted p-values."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        adj_i = min(1.0, (m - rank) * p_values[idx])
        running = max(running, adj_i)
        adj[idx] = running
    return adj


def _stats_from_values(values: List[float], rng: np.random.Generator) -> dict:
    """Bootstrap-CI summary for one method's values.

    Values-based core shared by the raw (in-search `best_fitness`) and corrected
    (paired-reeval) tracks so both use identical CI machinery. (Audit F11.)
    """
    fs = list(values)
    mean = float(np.mean(fs))
    std = float(np.std(fs, ddof=1)) if len(fs) > 1 else 0.0
    ci_lo, ci_hi = bootstrap_ci(fs, rng=rng) if len(fs) > 1 else (mean, mean)
    return {
        "n": len(fs),
        "mean": mean,
        "std": std,
        "min": float(np.min(fs)),
        "max": float(np.max(fs)),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "fitnesses": fs,
    }


def per_method_stats(data: Dict[str, List[dict]], rng: np.random.Generator) -> Dict[str, dict]:
    return {
        method: _stats_from_values([r["best_fitness"] for r in runs], rng)
        for method, runs in data.items()
    }


def _pairwise_from_values(values_by_method: Dict[str, List[float]]) -> List[dict]:
    """All-pairs Hedges' g + Welch + Holm-Bonferroni over METHODS_ORDER.

    Values-based core shared by the raw and corrected tracks. (Audit F11.)
    """
    methods = [m for m in METHODS_ORDER if m in values_by_method]
    p_values = []
    entries = []
    for a, b in combinations(methods, 2):
        fa = values_by_method[a]
        fb = values_by_method[b]
        g = hedges_g(fa, fb)
        p = welch_p(fa, fb)
        entries.append(
            {"a": a, "b": b, "hedges_g": g, "mean_diff": float(np.mean(fa) - np.mean(fb)), "p": p}
        )
        p_values.append(p)
    if p_values:
        adj = holm_bonferroni([p if not math.isnan(p) else 1.0 for p in p_values])
        for e, adj_p in zip(entries, adj):
            e["p_holm"] = adj_p
    return entries


def pairwise_full(data: Dict[str, List[dict]]) -> List[dict]:
    return _pairwise_from_values({m: [r["best_fitness"] for r in runs] for m, runs in data.items()})


def scale_ladder_table(sanity: dict, mid: dict, full: dict, horizon2x: dict | None = None) -> str:
    """Markdown table: mean ± std per (scale, method)."""
    lines = []
    header_cols = ["Method", "sanity (b=24)", "mid (b=48)", "full (b=96)"]
    scales = [sanity, mid, full]
    if horizon2x:
        header_cols.append("horizon2x (b=192)")
        scales.append(horizon2x)
    lines.append("| " + " | ".join(header_cols) + " |")
    lines.append("|--------|" + "|".join(["-------:"] * (len(header_cols) - 1)) + "|")
    for m in METHODS_ORDER:
        cells = [METHOD_LABEL[m]]
        for scale in scales:
            s = scale.get(m)
            if s and s["n"] > 0:
                cells.append(f"{s['mean']:.4f} ± {s['std']:.4f} (n={s['n']})")
            else:
                cells.append("—")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def latex_full_table(full_stats: dict, pairwise: List[dict]) -> str:
    """LaTeX-formatted results table for the paper (full scale only)."""
    rank_order = sorted(
        [m for m in METHODS_ORDER if m in full_stats and full_stats[m]["n"] > 0],
        key=lambda m: -full_stats[m]["mean"],
    )
    lines = []
    lines.append(r"\begin{tabular}{lrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Method & Mean & Std & 95\% CI & $n$ \\")
    lines.append(r"\midrule")
    for m in rank_order:
        s = full_stats[m]
        lines.append(
            f"{METHOD_LABEL[m]} & {s['mean']:.4f} & {s['std']:.4f} & "
            f"[{s['ci_lo']:.4f}, {s['ci_hi']:.4f}] & {s['n']} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def scale_ladder_plot(
    sanity: dict, mid: dict, full: dict, path: Path, horizon2x: dict | None = None
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from atlas_commons import apply_thesis_style, custom, get_color_cycle, save_figure

    apply_thesis_style()

    budgets = [24, 48, 96]
    scales = [sanity, mid, full]
    if horizon2x:
        budgets.append(192)
        scales.append(horizon2x)
    # Source canvas = on-page size for bare \includegraphics{...}: full \textwidth
    # (≈ 4.134 in), 0.7 aspect.
    fig, ax = plt.subplots(figsize=custom(4.134, 0.7))
    colors = get_color_cycle(len(METHODS_ORDER))
    for i, m in enumerate(METHODS_ORDER):
        ys = []
        errs = []
        for scale in scales:
            s = scale.get(m)
            if s and s["n"] > 0:
                ys.append(s["mean"])
                errs.append(s["std"])
            else:
                ys.append(float("nan"))
                errs.append(0.0)
        ax.errorbar(
            budgets, ys, yerr=errs, marker="o", capsize=2.5, color=colors[i], label=METHOD_LABEL[m]
        )
    ax.set_xlabel("Optimization budget (evaluations)")
    ax.set_ylabel("Mean best fitness")
    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets, [str(b) for b in budgets])
    title = "Cross-scale optimizer comparison\non Craftax reward-weight space"
    if 192 in budgets:
        title += " (+ horizon-2×)"
    ax.set_title(title)
    ax.legend(loc="lower right", ncol=2)
    fig.tight_layout()
    save_figure(fig, Path(path).with_suffix(""))


def anytime_plot(data: Dict[str, List[dict]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from atlas_commons import (
        CONFIDENCE_ALPHA,
        apply_thesis_style,
        column,
        get_color_cycle,
        save_figure,
    )

    apply_thesis_style()

    fig, ax = plt.subplots(figsize=column(0.62))
    colors = get_color_cycle(len(METHODS_ORDER))
    for i, m in enumerate(METHODS_ORDER):
        runs = data.get(m, [])
        if not runs:
            continue
        max_len = max(len(r.get("history", [])) for r in runs)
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
    ax.set_xlabel("# evaluations")
    ax.set_ylabel("Best fitness so far (mean ± std over seeds)")
    ax.set_title("Anytime convergence — full scale (budget=96, training=100)")
    ax.legend(loc="lower right", ncol=2)
    fig.tight_layout()
    save_figure(fig, Path(path).with_suffix(""))


def write_analysis_md(sanity: dict, mid: dict, full: dict, pairwise: List[dict], out: Path) -> None:
    ranked_full = sorted(
        [(m, full[m]) for m in full if full[m]["n"] > 0],
        key=lambda kv: -kv[1]["mean"],
    )
    winner = ranked_full[0][0] if ranked_full else "?"
    ga_full = full.get("ga", {"n": 0, "mean": 0, "std": 0})
    ga_mid = mid.get("ga", {"mean": 0, "std": 0})
    ga_sanity = sanity.get("ga", {"mean": 0, "std": 0})

    lines = [
        "# Phase 1 Analysis",
        "",
        "## Scale ladder (mean ± std)",
        "",
        scale_ladder_table(sanity, mid, full),
        "",
        "## GA's rank trajectory",
        "",
        f"- sanity (budget=24): GA {ga_sanity.get('mean', 0):.4f} ± {ga_sanity.get('std', 0):.4f}",
        f"- mid (budget=48): GA {ga_mid.get('mean', 0):.4f} ± {ga_mid.get('std', 0):.4f}",
        f"- full (budget=96): GA {ga_full['mean']:.4f} ± {ga_full['std']:.4f} (n={ga_full['n']})",
        "",
        "## Full-scale ranking",
        "",
        "| Rank | Method | Mean | Std | 95% CI | n |",
        "|-----:|--------|-----:|----:|-------|--:|",
    ]
    for i, (m, s) in enumerate(ranked_full, 1):
        lines.append(
            f"| {i} | {METHOD_LABEL[m]} | {s['mean']:.4f} | {s['std']:.4f} | "
            f"[{s['ci_lo']:.4f}, {s['ci_hi']:.4f}] | {s['n']} |"
        )

    lines += [
        "",
        f"**Winner at full scale: {METHOD_LABEL.get(winner, winner)}**",
        "",
        "## Pairwise significance (Holm-Bonferroni corrected)",
        "",
        "| A | B | Mean diff (A−B) | Hedges' g | raw p | Holm p |",
        "|---|---|----------------:|----------:|------:|-------:|",
    ]
    for e in sorted(pairwise, key=lambda x: x.get("p_holm", 1.0)):
        lines.append(
            f"| {METHOD_LABEL[e['a']]} | {METHOD_LABEL[e['b']]} | "
            f"{e['mean_diff']:+.4f} | {e['hedges_g']:+.3f} | "
            f"{e['p']:.4g} | {e.get('p_holm', float('nan')):.4g} |"
        )

    (out / "analysis.md").write_text("\n".join(lines))


def load_reevals(full_root: Path) -> Dict[str, Dict[int, Dict[str, float]]]:
    """Load all reeval sidecar files under full_root.

    Returns {method: {seed: {"a": gap_a, "b": gap_b, "orig": orig_fitness}}}.
    `a` is reevaluation.json, `b` is reevaluation_b.json (if present).
    """
    out: Dict[str, Dict[int, Dict[str, float]]] = {}
    for p in sorted(full_root.glob("*/seed_*/results.json")):
        method = p.parent.parent.name
        # Audit F11: same 7-method discovery restriction as load_scale -- keeps
        # yahpo_*/bohb/hyperband_tpe out of gap_robustness and the corrected track.
        if method not in METHODS_ORDER:
            continue
        seed = int(p.parent.name.split("_")[1])
        entry = out.setdefault(method, {}).setdefault(seed, {})
        a_path = p.parent / "reevaluation.json"
        b_path = p.parent / "reevaluation_b.json"
        if a_path.exists():
            d = json.loads(a_path.read_text())
            entry["a"] = float(d["gap"])
            entry["orig"] = float(d["orig_fitness"])
            entry["reeval_a"] = float(d["reeval_fitness"])
        if b_path.exists():
            d = json.loads(b_path.read_text())
            entry["b"] = float(d["gap"])
            entry["orig"] = float(d["orig_fitness"])
            entry["reeval_b"] = float(d["reeval_fitness"])
    return out


def gap_robustness(
    reevals: Dict[str, Dict[int, Dict[str, float]]],
) -> Tuple[Dict[str, dict], List[dict]]:
    """Per-method mean-gap (averaged over a+b passes if both present) + pairwise Welch+Holm."""
    per_method: Dict[str, dict] = {}
    per_method_values: Dict[str, List[float]] = {}
    for method, seeds in reevals.items():
        mean_gaps: List[float] = []
        ranges: List[float] = []
        n_both = 0
        for seed, entry in seeds.items():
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
    p_values = []
    entries = []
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


def gap_robustness_md(per_method: Dict[str, dict], pairwise: List[dict]) -> str:
    lines = [
        "## Winner's-curse gap (pair-averaged over offsets +10k and +20k where available)",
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
        "### Pairwise gap-by-method (Welch + Holm-Bonferroni across 21 pairs)",
        "",
        "| A | B | Δmean-gap | Hedges' g | raw p | Holm p |",
        "|---|---|----------:|----------:|------:|-------:|",
    ]
    for e in sorted(pairwise, key=lambda x: x.get("p_holm", 1.0)):
        lines.append(
            f"| {METHOD_LABEL[e['a']]} | {METHOD_LABEL[e['b']]} | "
            f"{e['mean_diff']:+.4f} | {e['hedges_g']:+.3f} | "
            f"{e['p']:.4g} | {e.get('p_holm', float('nan')):.4g} |"
        )
    return "\n".join(lines)


def corrected_values(
    reevals: Dict[str, Dict[int, Dict[str, float]]],
) -> Tuple[Dict[str, List[float]], Dict[str, int]]:
    """Per-method winner's-curse-corrected fitness from the paired reeval passes.

    Audit F11: the corrected value for a seed is mean(reeval_a, reeval_b) -- the
    average of the two paired fresh-RNG reevaluations (offsets +10k / +20k), not
    the in-search `best_fitness`. Seeds missing either pass are skipped and
    counted. Methods are taken in METHODS_ORDER, so yahpo_* surrogate cells and
    the multi-fidelity bohb/hyperband_tpe runs (absent from METHODS_ORDER) are
    excluded exactly as they are from the raw ranking table.

    Returns (values_by_method, n_skipped_by_method).
    """
    values_by_method: Dict[str, List[float]] = {}
    skipped: Dict[str, int] = {}
    for method in METHODS_ORDER:
        seeds = reevals.get(method)
        if not seeds:
            continue
        vals: List[float] = []
        n_skip = 0
        for _seed, entry in sorted(seeds.items()):
            if "reeval_a" in entry and "reeval_b" in entry:
                vals.append(float(np.mean([entry["reeval_a"], entry["reeval_b"]])))
            else:
                n_skip += 1
        if vals:
            values_by_method[method] = vals
        skipped[method] = n_skip
    return values_by_method, skipped


def corrected_ranking_md(
    corrected_stats: Dict[str, dict],
    skipped: Dict[str, int],
    pairwise: List[dict],
) -> str:
    ranked = sorted(
        [(m, s) for m, s in corrected_stats.items() if s["n"] > 0],
        key=lambda kv: -kv[1]["mean"],
    )
    lines = [
        "## Corrected (paired reeval) ranking",
        "",
        "Winner's-curse-corrected fitness: per seed the mean of the two paired "
        "reeval passes (fresh-RNG retrains at offsets +10k and +20k), aggregated "
        "across seeds. Bootstrap CIs and Welch + Holm-Bonferroni pairwise tests "
        "reuse the same machinery as the in-search track.",
        "",
        "| Rank | Method | Mean | Std | 95% CI | n | n_skipped |",
        "|-----:|--------|-----:|----:|-------|--:|----------:|",
    ]
    for i, (m, s) in enumerate(ranked, 1):
        lines.append(
            f"| {i} | {METHOD_LABEL[m]} | {s['mean']:.4f} | {s['std']:.4f} | "
            f"[{s['ci_lo']:.4f}, {s['ci_hi']:.4f}] | {s['n']} | {skipped.get(m, 0)} |"
        )
    lines += [
        "",
        "### Pairwise (corrected, Welch + Holm-Bonferroni)",
        "",
        "| A | B | Mean diff (A−B) | Hedges' g | raw p | Holm p |",
        "|---|---|----------------:|----------:|------:|-------:|",
    ]
    for e in sorted(pairwise, key=lambda x: x.get("p_holm", 1.0)):
        lines.append(
            f"| {METHOD_LABEL[e['a']]} | {METHOD_LABEL[e['b']]} | "
            f"{e['mean_diff']:+.4f} | {e['hedges_g']:+.3f} | "
            f"{e['p']:.4g} | {e.get('p_holm', float('nan')):.4g} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sanity", type=Path, default=Path("tmp/phase1-sanity"))
    parser.add_argument("--mid", type=Path, default=Path("tmp/phase1-mid"))
    parser.add_argument("--full", type=Path, default=Path("tmp/phase1-full"))
    parser.add_argument(
        "--horizon2x", type=Path, default=None, help="Optional 4th scale point (budget=192)."
    )
    parser.add_argument("--out", type=Path, default=Path("tmp/phase1-analysis"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    sanity_raw = load_scale(args.sanity)
    mid_raw = load_scale(args.mid)
    full_raw = load_scale(args.full)
    horizon2x_raw = load_scale(args.horizon2x) if args.horizon2x else {}

    rng = np.random.default_rng(0)
    sanity_stats = per_method_stats(sanity_raw, rng)
    mid_stats = per_method_stats(mid_raw, rng)
    full_stats = per_method_stats(full_raw, rng)
    horizon2x_stats = per_method_stats(horizon2x_raw, rng) if horizon2x_raw else {}

    pairwise = pairwise_full(full_raw)
    pairwise_h2x = pairwise_full(horizon2x_raw) if horizon2x_raw else []

    reevals = load_reevals(args.full)
    gap_per_method, gap_pairwise = gap_robustness(reevals)

    # Audit F11: corrected track. Rank on the paired reeval fitness (not the
    # in-search best_fitness), reusing the raw track's CI + pairwise machinery.
    # Computed after every raw-track rng consumer so raw outputs are unchanged.
    corrected_vals, corrected_skipped = corrected_values(reevals)
    corrected_stats = {m: _stats_from_values(v, rng) for m, v in corrected_vals.items()}
    corrected_pairwise = _pairwise_from_values(corrected_vals)
    corrected_ranked = sorted(
        (m for m in corrected_stats if corrected_stats[m]["n"] > 0),
        key=lambda m: -corrected_stats[m]["mean"],
    )

    summary_payload = {
        "sanity": sanity_stats,
        "mid": mid_stats,
        "full": full_stats,
    }
    if horizon2x_stats:
        summary_payload["horizon2x"] = horizon2x_stats
    (args.out / "summary.json").write_text(json.dumps(summary_payload, indent=2, default=float))
    (args.out / "pairwise_full.json").write_text(json.dumps(pairwise, indent=2, default=float))
    if pairwise_h2x:
        (args.out / "pairwise_horizon2x.json").write_text(
            json.dumps(pairwise_h2x, indent=2, default=float)
        )
    if gap_per_method:
        (args.out / "gap_robustness.json").write_text(
            json.dumps(
                {
                    "per_method": gap_per_method,
                    "pairwise": gap_pairwise,
                },
                indent=2,
                default=float,
            )
        )
        (args.out / "gap_robustness.md").write_text(gap_robustness_md(gap_per_method, gap_pairwise))
    if corrected_stats:
        (args.out / "summary_corrected.json").write_text(
            json.dumps(
                {
                    "per_method": corrected_stats,
                    "ranked": corrected_ranked,
                    "n_skipped": corrected_skipped,
                },
                indent=2,
                default=float,
            )
        )
        (args.out / "pairwise_corrected.json").write_text(
            json.dumps(corrected_pairwise, indent=2, default=float)
        )
    results_md = (
        "## Scale ladder\n\n"
        + scale_ladder_table(sanity_stats, mid_stats, full_stats, horizon2x_stats or None)
        + "\n\n## Full-scale LaTeX table\n\n```latex\n"
        + latex_full_table(full_stats, pairwise)
        + "\n```\n"
    )
    if corrected_stats:
        results_md += (
            "\n"
            + corrected_ranking_md(corrected_stats, corrected_skipped, corrected_pairwise)
            + "\n"
        )
    (args.out / "results_table.md").write_text(results_md)

    try:
        scale_ladder_plot(
            sanity_stats,
            mid_stats,
            full_stats,
            args.out / "scale_ladder.png",
            horizon2x=horizon2x_stats or None,
        )
        anytime_plot(full_raw, args.out / "anytime_full.png")
    except Exception as exc:
        (args.out / "plot_errors.txt").write_text(str(exc))

    write_analysis_md(sanity_stats, mid_stats, full_stats, pairwise, args.out)

    if corrected_stats:
        print("\nCorrected (paired reeval) ranking:")
        for i, m in enumerate(corrected_ranked, 1):
            s = corrected_stats[m]
            sk = corrected_skipped.get(m, 0)
            print(
                f"  {i}. {METHOD_LABEL[m]:<20s} {s['mean']:.4f} "
                f"[{s['ci_lo']:.4f}, {s['ci_hi']:.4f}]  n={s['n']}  skipped={sk}"
            )

    print(f"Wrote analysis to {args.out}/")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
