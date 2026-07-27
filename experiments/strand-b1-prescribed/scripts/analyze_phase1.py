"""Phase 1 analysis: pairwise Hedges' g, Holm-Bonferroni, bootstrap CIs,
critical-difference diagram.

Reads `tmp/phase1/<condition>/seed_<N>/results.json` and writes:
  - summary.json: per-condition mean/std/CI
  - pairwise.json: pairwise Hedges' g + Holm-corrected p-values
  - analysis.md: human-readable summary
  - learning_curves.png: mean eval_success_rate ± 95% CI per condition
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from atlas_commons import (
    CONFIDENCE_ALPHA,
    THESIS_COLORS,
    apply_thesis_style,
    column,
    save_figure,
)

apply_thesis_style()
import numpy as np
from atlas_commons import (
    bootstrap_ci,
    cliffs_delta,
    cohens_d_hedges,
)
from scipy import stats

PHASE1_DIR = Path("tmp/phase1")
OUT_DIR = Path("tmp/phase1/analysis")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _load_results(condition: str) -> list:
    cond_dir = PHASE1_DIR / condition
    results = []
    for seed_dir in sorted(cond_dir.glob("seed_*")):
        rp = seed_dir / "results.json"
        if rp.exists():
            with open(rp) as f:
                results.append(json.load(f))
    return results


def _hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    """Bias-corrected Hedges' g (already bias-corrected in cohens_d_hedges)."""
    return float(cohens_d_hedges(a.tolist(), b.tolist()))


def main() -> None:
    conditions = ["fixed_center", "random", "learned"]
    data = {}

    print("# Phase 1 analysis\n")
    print("## Per-condition summary (final eval)\n")
    print("| Condition | n | success_rate (mean ± std) | 95% CI | reward (mean ± std) |")
    print("|---|---|---|---|---|")

    summary = {}
    for cond in conditions:
        results = _load_results(cond)
        succ = np.array([r["eval_success_rate"] for r in results])
        rwd = np.array([r["eval_avg_reward"] for r in results])
        if len(succ) == 0:
            print(f"| {cond} | 0 | (no results yet) | - | - |")
            continue
        data[cond] = {"success": succ, "reward": rwd, "n": len(succ)}
        ci = bootstrap_ci(succ.tolist(), n_boot=10000, ci=0.95)
        summary[cond] = {
            "n": int(len(succ)),
            "success_mean": float(np.mean(succ)),
            "success_std": float(np.std(succ, ddof=1)) if len(succ) > 1 else 0.0,
            "success_ci": list(ci),
            "reward_mean": float(np.mean(rwd)),
            "reward_std": float(np.std(rwd, ddof=1)) if len(rwd) > 1 else 0.0,
        }
        print(
            f"| {cond} | {len(succ)} | {np.mean(succ):.3f} ± {np.std(succ, ddof=1):.3f} | "
            f"[{ci[0]:.3f}, {ci[1]:.3f}] | "
            f"{np.mean(rwd):.2f} ± {np.std(rwd, ddof=1):.2f} |"
        )
    print()

    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Pairwise Hedges' g + Holm-Bonferroni
    print("## Pairwise comparisons (success_rate, Hedges' g + Holm-Bonferroni)\n")
    print("| A | B | mean diff | Hedges' g | Cliff's δ | raw p | Holm p |")
    print("|---|---|---|---|---|---|---|")

    pairs = list(combinations(conditions, 2))
    raw_ps = []
    comparisons = []
    for a, b in pairs:
        if a not in data or b not in data:
            continue
        xa, xb = data[a]["success"], data[b]["success"]
        diff = float(np.mean(xa) - np.mean(xb))
        g = _hedges_g(xa, xb)
        delta = cliffs_delta(xa.tolist(), xb.tolist())
        # Welch's t-test for unequal variance
        t, p = stats.ttest_ind(xa, xb, equal_var=False)
        raw_ps.append(float(p))
        comparisons.append(
            {"a": a, "b": b, "diff": diff, "g": g, "delta": delta, "raw_p": float(p)}
        )

    # Holm-Bonferroni correction: sort p-values, multiply by (n - rank + 1), cap at 1.
    if raw_ps:
        order = np.argsort(raw_ps)
        holm_ps_sorted = np.minimum(
            np.array(raw_ps)[order] * (len(raw_ps) - np.arange(len(raw_ps))),
            1.0,
        )
        # Enforce monotonicity (each Holm-p >= previous)
        for i in range(1, len(holm_ps_sorted)):
            holm_ps_sorted[i] = max(holm_ps_sorted[i], holm_ps_sorted[i - 1])
        holm_ps = [0.0] * len(raw_ps)
        for rank, idx in enumerate(order):
            holm_ps[idx] = float(holm_ps_sorted[rank])
    else:
        holm_ps = []
    for c, hp in zip(comparisons, holm_ps):
        c["holm_p"] = float(hp)
        print(
            f"| {c['a']} | {c['b']} | {c['diff']:+.4f} | {c['g']:+.3f} | {c['delta']:+.3f} | "
            f"{c['raw_p']:.4f} | {c['holm_p']:.4f} |"
        )
    print()

    with open(OUT_DIR / "pairwise.json", "w") as f:
        json.dump(comparisons, f, indent=2)

    # Primary-exit-gate verdict
    print("## Gate verdict\n")
    if "learned" in data and "fixed_center" in data:
        key = next(c for c in comparisons if {c["a"], c["b"]} == {"learned", "fixed_center"})
        passes = key["holm_p"] < 0.01 and abs(key["g"]) >= 0.5
        direction = "learned > fixed_center" if key["diff"] > 0 else "fixed_center > learned"
        print(
            f"- learned vs fixed_center: {direction}, Hedges' g = {key['g']:.3f}, "
            f"Holm p = {key['holm_p']:.4f}. **{'PASS' if passes else 'FAIL'}** (bar: p<0.01 + |g|>=0.5)."
        )

    # Learning-curves figure
    print("\n## Learning curves")
    _plot_learning_curves(data)
    print(f"- saved {OUT_DIR / 'learning_curves.png'}")


def _plot_learning_curves(data: dict) -> None:
    fig, ax = plt.subplots(figsize=column(0.62))
    colors = {
        "fixed_center": THESIS_COLORS["red"],
        "random": THESIS_COLORS["blue"],
        "learned": THESIS_COLORS["green"],
    }
    for cond, d in data.items():
        # For each seed, stitch together checkpoint_evals; align on timestep.
        results = _load_results(cond)
        if not results:
            continue
        series = []
        steps = None
        for r in results:
            ckpts = r.get("checkpoint_evals", [])
            if not ckpts:
                continue
            ts = np.array([c["timestep"] for c in ckpts])
            sr = np.array([c["success_rate"] for c in ckpts])
            series.append(sr)
            if steps is None or len(ts) > len(steps):
                steps = ts
        if not series:
            continue
        # Pad shorter series with NaN for alignment
        maxlen = max(len(s) for s in series)
        padded = np.full((len(series), maxlen), np.nan)
        for i, s in enumerate(series):
            padded[i, : len(s)] = s
        mean = np.nanmean(padded, axis=0)
        std = np.nanstd(padded, axis=0)
        color = colors.get(cond, THESIS_COLORS["grey"])
        ax.plot(steps[: len(mean)], mean, label=cond, color=color, linewidth=1.4)
        ax.fill_between(
            steps[: len(mean)],
            mean - 1.96 * std / np.sqrt(len(series)),
            mean + 1.96 * std / np.sqrt(len(series)),
            alpha=CONFIDENCE_ALPHA,
            color=color,
        )
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Eval success rate (at checkpoint)")
    ax.set_title("Phase 1: gaze-policy comparison (Craftax, n=10)")
    ax.legend()
    fig.tight_layout()
    save_figure(fig, OUT_DIR / "learning_curves")


if __name__ == "__main__":
    main()
