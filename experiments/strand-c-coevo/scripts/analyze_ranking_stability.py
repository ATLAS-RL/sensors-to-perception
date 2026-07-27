"""L1.1 + L1.2 — paired tests and ranking-stability bootstrap on post-reeval data.

Reads:
    tmp/phase1/<method>/seed_<NNNN>/results.json
    tmp/phase1/<method>/seed_<NNNN>/reevaluation_off10000.json
    tmp/phase1/<method>/seed_<NNNN>/reevaluation_off20000.json

Writes:
    <out>/ranking_bootstrap.json      raw stats
    <out>/ranking_bootstrap.md        human-readable
    <out>/paired_vs_extrinsic.json    paired comparisons
    <out>/paired_vs_extrinsic.md      human-readable

The post-reeval mean of a black-box method at seed s is the average of its two
offset reeval fitnesses (off=10000, off=20000). Extrinsic Only has no reeval
(deterministic given seed), so its "post-reeval" value is just its Phase-1
best_fitness — the method's fitness is already an unbiased estimate for x that
was never optimised.

Usage:
    uv run python scripts/analyze_ranking_stability.py \
        --phase1-dir tmp/phase1 \
        --out tmp/phase2-analysis
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

METHODS = ["extrinsic_only", "bayesian_opt", "ga", "random_search", "cma_es"]
SEED_LIST = [42, 123, 456, 789, 1337, 2026, 7, 99, 314, 1618]


def load_per_seed(phase1_dir: Path) -> Dict[str, Dict[int, float]]:
    """Returns {method: {seed: post_reeval_fitness}}.

    For black-box methods: mean over the two reeval offsets.
    For extrinsic_only: the Phase-1 best_fitness itself.
    """
    out: Dict[str, Dict[int, float]] = {m: {} for m in METHODS}
    for m in METHODS:
        for seed in SEED_LIST:
            d = phase1_dir / m / f"seed_{seed:04d}"
            res = d / "results.json"
            if not res.exists():
                continue
            if m == "extrinsic_only":
                out[m][seed] = float(json.loads(res.read_text())["best_fitness"])
                continue
            vals: List[float] = []
            for off in (10000, 20000):
                rfile = d / f"reevaluation_off{off}.json"
                if rfile.exists():
                    vals.append(float(json.loads(rfile.read_text())["reeval_fitness"]))
            if vals:
                out[m][seed] = float(np.mean(vals))
    return out


def paired_wilcoxon(diffs: List[float]) -> Tuple[float, str]:
    """Returns (p-value, method-name). Falls back to sign test if scipy missing."""
    try:
        from scipy import stats

        arr = np.asarray(diffs, dtype=float)
        nz = arr[arr != 0]
        if len(nz) < 2:
            return float("nan"), "wilcoxon-insufficient"
        _, p = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
        return float(p), "wilcoxon"
    except ImportError:
        arr = np.asarray(diffs, dtype=float)
        nz = arr[arr != 0]
        if len(nz) < 2:
            return float("nan"), "sign-test-insufficient"
        pos = int((nz > 0).sum())
        n = len(nz)
        # two-sided binomial tail under H0: p=0.5
        from math import comb

        k = min(pos, n - pos)
        tail = 2 * sum(comb(n, i) for i in range(0, k + 1)) / (2**n)
        return float(min(1.0, tail)), "sign-test-fallback"


def paired_bootstrap_ci(
    diffs: List[float],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> Tuple[float, float]:
    if rng is None:
        rng = np.random.default_rng(0)
    arr = np.asarray(diffs, dtype=float)
    if len(arr) < 2:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 100 * alpha / 2)), float(
        np.percentile(means, 100 * (1 - alpha / 2))
    )


def paired_vs_extrinsic(data: Dict[str, Dict[int, float]]) -> List[dict]:
    """For each black-box method, paired tests against extrinsic_only."""
    extr = data["extrinsic_only"]
    rows = []
    for m in ("bayesian_opt", "ga", "random_search", "cma_es"):
        diffs = []
        paired_seeds = []
        ex_vals = []
        bx_vals = []
        for seed in SEED_LIST:
            if seed in extr and seed in data[m]:
                diffs.append(extr[seed] - data[m][seed])
                paired_seeds.append(seed)
                ex_vals.append(extr[seed])
                bx_vals.append(data[m][seed])
        if len(diffs) < 2:
            continue
        p, test = paired_wilcoxon(diffs)
        lo, hi = paired_bootstrap_ci(diffs)
        rows.append(
            {
                "method": m,
                "n_pairs": len(diffs),
                "extrinsic_mean": float(np.mean(ex_vals)),
                "method_mean": float(np.mean(bx_vals)),
                "mean_diff": float(np.mean(diffs)),
                "ci95_lo": lo,
                "ci95_hi": hi,
                "paired_p": p,
                "paired_test": test,
                "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
            }
        )
    return rows


def bootstrap_rankings(
    data: Dict[str, Dict[int, float]],
    n_boot: int = 10_000,
    rng: np.random.Generator | None = None,
) -> dict:
    """For each bootstrap iter: resample each method's seeds independently with
    replacement; compute its bootstrap mean; rank the methods. Returns the
    empirical distribution of P(method = rank k)."""
    if rng is None:
        rng = np.random.default_rng(0)
    methods = [m for m in METHODS if data.get(m)]
    # seed-aligned matrix: we resample ROW indices, so each method contributes
    # a 1-D array of its fitnesses (order doesn't matter for this bootstrap).
    mat: List[np.ndarray] = [
        np.array([data[m][s] for s in SEED_LIST if s in data[m]], dtype=float) for m in methods
    ]
    rank_counts = np.zeros((len(methods), len(methods)), dtype=int)
    for _ in range(n_boot):
        means = np.empty(len(methods))
        for i, arr in enumerate(mat):
            idx = rng.integers(0, len(arr), size=len(arr))
            means[i] = arr[idx].mean()
        # rank 1 = highest mean
        order = np.argsort(-means)
        for rank, mi in enumerate(order):
            rank_counts[mi, rank] += 1
    probs = rank_counts / n_boot
    return {
        "methods": methods,
        "n_boot": n_boot,
        "rank_probs": probs.tolist(),  # [method][rank-1]
        "p_method_is_rank1": {m: float(probs[i, 0]) for i, m in enumerate(methods)},
        "p_method_in_top2": {m: float(probs[i, :2].sum()) for i, m in enumerate(methods)},
        "observed_means": {
            m: float(np.mean([data[m][s] for s in SEED_LIST if s in data[m]])) for m in methods
        },
    }


def render_paired_md(rows: List[dict]) -> str:
    lines = [
        "# Paired comparisons: Extrinsic Only vs. each black-box (post-reeval)",
        "",
        "Paired statistic: seed-matched difference `Extrinsic(seed) − Method(seed)`, "
        "where Method's post-reeval value is the mean over offsets +10000, +20000.",
        "",
        "| Method | n | Extrinsic mean | Method mean | Mean diff | 95% CI | Paired p | CI excludes 0 |",
        "|--------|--:|---------------:|------------:|----------:|--------|---------:|:-------------:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['method']} | {r['n_pairs']} | {r['extrinsic_mean']:.4f} | "
            f"{r['method_mean']:.4f} | {r['mean_diff']:+.4f} | "
            f"[{r['ci95_lo']:+.4f}, {r['ci95_hi']:+.4f}] | {r['paired_p']:.4g} | "
            f"{'YES' if r['ci_excludes_zero'] else 'no'} |"
        )
    lines.append("")
    lines.append(
        "**Reading:** a positive Mean diff means extrinsic beats the method on average per seed."
    )
    lines.append(
        "A 95% CI that excludes 0 AND paired p < 0.05 supports the claim that extrinsic is truly better on this post-reeval axis."
    )
    return "\n".join(lines) + "\n"


def render_ranking_md(r: dict) -> str:
    methods = r["methods"]
    probs = np.array(r["rank_probs"])
    observed = r["observed_means"]
    lines = [
        "# Ranking-stability bootstrap (post-reeval means)",
        "",
        f"Bootstrap: resample each method's seeds with replacement, compute mean, rank methods. {r['n_boot']:,} iterations.",
        "",
        "## Observed post-reeval means",
        "",
        "| Method | Mean |",
        "|--------|-----:|",
    ]
    for m in methods:
        lines.append(f"| {m} | {observed[m]:.4f} |")
    lines += [
        "",
        "## P(method = rank k)",
        "",
        "Rank 1 = highest mean. Columns sum to 1 over bootstrap iterations.",
        "",
        "| Method | rank 1 | rank 2 | rank 3 | rank 4 | rank 5 |",
        "|--------|-------:|-------:|-------:|-------:|-------:|",
    ]
    for i, m in enumerate(methods):
        row = probs[i, : len(methods)]
        lines.append(f"| {m} | " + " | ".join(f"{p:.3f}" for p in row) + " |")
    lines += [
        "",
        "## Headline",
        "",
        f"- P(Extrinsic Only = rank 1) = **{r['p_method_is_rank1'].get('extrinsic_only', float('nan')):.3f}**",
        f"- P(Extrinsic Only ∈ top 2) = {r['p_method_in_top2'].get('extrinsic_only', float('nan')):.3f}",
        "",
        "**Reading:** a P(Extrinsic=rank 1) near 1.0 supports the paper's headline. A value near 0.5 or below means the observed ranking is bootstrap-fragile.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase1-dir", type=Path, default=Path("tmp/phase1"))
    parser.add_argument("--out", type=Path, default=Path("tmp/phase2-analysis"))
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    data = load_per_seed(args.phase1_dir)
    for m in METHODS:
        n = len(data.get(m, {}))
        print(f"{m}: {n} seeds loaded")

    # L1.1 paired vs. extrinsic
    paired = paired_vs_extrinsic(data)
    (args.out / "paired_vs_extrinsic.json").write_text(json.dumps(paired, indent=2))
    (args.out / "paired_vs_extrinsic.md").write_text(render_paired_md(paired))

    # L1.2 ranking-stability bootstrap
    rank = bootstrap_rankings(data, n_boot=args.n_boot, rng=rng)
    (args.out / "ranking_bootstrap.json").write_text(json.dumps(rank, indent=2))
    (args.out / "ranking_bootstrap.md").write_text(render_ranking_md(rank))

    print(f"\nWrote {args.out}/paired_vs_extrinsic.{{json,md}}")
    print(f"Wrote {args.out}/ranking_bootstrap.{{json,md}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
