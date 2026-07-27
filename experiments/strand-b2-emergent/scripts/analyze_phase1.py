"""Analyze Phase 1 mask-comparison results (exp-4).

Reads `runs/<campaign>/seeds/<condition>_seed_<NNNN>/results.json` for each
condition × seed combination, computes per-condition summary statistics
(bootstrap CIs, Hedges' g, Holm-corrected p-values), and emits a markdown
table suitable for dropping into `run.md`.

Usage:
    uv run python scripts/analyze_phase1.py \\
        runs/2026-04-17_17-25_003-phase1-mask-comparison
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats


def load_seeds(campaign_dir: Path) -> Dict[str, List[Dict]]:
    seeds_dir = campaign_dir / "seeds"
    if not seeds_dir.exists():
        print(f"Error: no seeds directory at {seeds_dir}", file=sys.stderr)
        sys.exit(1)
    condition_results: Dict[str, List[Dict]] = defaultdict(list)
    for seed_dir in sorted(seeds_dir.iterdir()):
        if not seed_dir.is_dir():
            continue
        result_path = seed_dir / "results.json"
        if not result_path.exists():
            continue
        data = json.loads(result_path.read_text())
        cond = data.get("condition") or seed_dir.name.rsplit("_seed_", 1)[0]
        condition_results[cond].append(data)
    return dict(condition_results)


def bootstrap_ci(values: List[float], n_boot: int = 10000, ci: float = 0.95) -> Tuple[float, float]:
    if len(values) < 2:
        mean = float(np.mean(values)) if values else 0.0
        return mean, mean
    arr = np.array(values, dtype=float)
    rng = np.random.default_rng(42)
    boot_means = np.array(
        [rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)]
    )
    alpha = (1 - ci) / 2
    return float(np.percentile(boot_means, 100 * alpha)), float(
        np.percentile(boot_means, 100 * (1 - alpha))
    )


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    """Hedges' g with small-sample bias correction."""
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 0.0
    m1, m2 = a.mean(), b.mean()
    s1, s2 = a.std(ddof=1), b.std(ddof=1)
    pooled = math.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    if pooled < 1e-12:
        return 0.0
    d = (m1 - m2) / pooled
    df = n1 + n2 - 2
    correction = 1 - 3.0 / (4.0 * df - 1)
    return float(d * correction)


def holm_bonferroni(pvals: List[float]) -> List[float]:
    """Return Holm-adjusted p-values in input order."""
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    adj = [0.0] * n
    max_p = 0.0
    for rank, i in enumerate(order):
        p = pvals[i] * (n - rank)
        max_p = max(max_p, p)
        adj[i] = min(max_p, 1.0)
    return adj


def mask_stats_from_seed(data: Dict) -> Dict[str, float]:
    stats = data.get("final_mask_stats", {}) or {}
    return {
        "entropy": float(stats.get("entropy", 0.0)),
        "top1_mass": float(stats.get("top1_mass", 0.0)),
        "radial_r": float(stats.get("radial_r", 0.0)),
    }


def unique_top1_tiles(data: Dict) -> int:
    tv = data.get("top1_tile_visits", [])
    return int(sum(1 for v in tv if v > 0))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "campaign", help="Path to the campaign dir (e.g., runs/YYYY-MM-DD_HH-MM_003-...)"
    )
    p.add_argument(
        "--metric", default="eval_success_rate", choices=["eval_success_rate", "eval_avg_reward"]
    )
    p.add_argument("--out", default=None, help="Optional output path for markdown summary")
    args = p.parse_args()

    campaign = Path(args.campaign)
    data = load_seeds(campaign)
    if not data:
        print("No results found.", file=sys.stderr)
        sys.exit(1)

    preferred_order = [
        "pixel_baseline",
        "uniform_mask",
        "onehot_center",
        "learned_b1e-5",
        "learned_b1e-3",
    ]
    order = [c for c in preferred_order if c in data] + [
        c for c in data if c not in preferred_order
    ]

    rows = []
    for cond in order:
        seeds = data[cond]
        vals = np.array([r[args.metric] for r in seeds], dtype=float)
        rewards = np.array([r["eval_avg_reward"] for r in seeds], dtype=float)
        ent = np.array([mask_stats_from_seed(r)["entropy"] for r in seeds], dtype=float)
        top1 = np.array([mask_stats_from_seed(r)["top1_mass"] for r in seeds], dtype=float)
        radr = np.array([mask_stats_from_seed(r)["radial_r"] for r in seeds], dtype=float)
        unique_t = [unique_top1_tiles(r) for r in seeds]
        lo, hi = bootstrap_ci(list(vals))
        rows.append(
            {
                "condition": cond,
                "n": len(seeds),
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                "ci_lo": lo,
                "ci_hi": hi,
                "reward_mean": float(rewards.mean()),
                "ent_mean": float(ent.mean()),
                "top1_mean": float(top1.mean()),
                "radr_mean": float(radr.mean()),
                "unique_top1_mean": float(np.mean(unique_t)) if unique_t else 0.0,
                "raw": vals,
            }
        )

    # Markdown summary
    lines = []
    lines.append(f"## Phase 1 results — {args.metric}")
    lines.append("")
    lines.append(
        "| Condition | n | mean ± 95% CI | std | reward | mask_ent | top1_mass | radial_r | unique_top1 |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        ci = f"{r['mean']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]"
        lines.append(
            f"| {r['condition']} | {r['n']} | {ci} | {r['std']:.3f} | {r['reward_mean']:.2f} | "
            f"{r['ent_mean']:.2f} | {r['top1_mean']:.2f} | {r['radr_mean']:+.2f} | {r['unique_top1_mean']:.1f} |"
        )

    # Pairwise tests vs pixel_baseline (and vs uniform_mask) with Holm correction
    def pairwise(baseline_name: str) -> List[Tuple[str, float, float, float]]:
        if baseline_name not in data:
            return []
        base_vals = np.array([r[args.metric] for r in data[baseline_name]], dtype=float)
        entries = []
        for r in rows:
            if r["condition"] == baseline_name:
                continue
            treat = r["raw"]
            try:
                p_val = stats.ttest_ind(treat, base_vals, equal_var=False)[1]
            except Exception:
                p_val = 1.0
            g = hedges_g(treat, base_vals)
            entries.append(
                (r["condition"], float(p_val), g, float(treat.mean() - base_vals.mean()))
            )
        p_adj = holm_bonferroni([e[1] for e in entries])
        return [(e[0], p_adj[i], e[2], e[3]) for i, e in enumerate(entries)]

    for base in ("pixel_baseline", "uniform_mask"):
        entries = pairwise(base)
        if not entries:
            continue
        lines.append("")
        lines.append(f"### Pairwise vs `{base}` ({args.metric}, Holm-corrected)")
        lines.append("")
        lines.append("| Condition | Δ mean | Hedges' g | p_adj | sig |")
        lines.append("|---|---|---|---|---|")
        for name, p, g, delta in entries:
            sig = "✓" if p < 0.05 else ""
            lines.append(f"| {name} | {delta:+.3f} | {g:+.2f} | {p:.4f} | {sig} |")

    summary = "\n".join(lines)
    print(summary)
    if args.out:
        Path(args.out).write_text(summary + "\n")
        print(f"\nSaved to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
