#!/usr/bin/env python3
"""PLAN5 Thread 1 — paired between-seed variance analysis.

Reframes the floor-lifting pattern observed across Plans 3 (aux_w1.0) and
4 (progwd_abs10k, pixcur_abs10k) as a between-seed variance-reduction
claim. For each (baseline, treatment) pool with matching seeds, computes:

  - mu, sigma, n per condition
  - paired Pitman-Morgan variance-ratio test (closed-form, via correlation
    of differences and sums of paired samples)
  - Levene's test (robust one-way variance comparison)
  - Bootstrap 95% CI on sigma-ratio (1000 paired-seed resamples)

Emits a LaTeX-ready stdout table and dumps a JSON summary.

Usage:
  .venv/bin/python scripts/analyze_variance.py [--out OUTDIR]
"""

import argparse
import glob
import json
import math
import statistics
from pathlib import Path

from scipy import stats  # noqa: F401  (scipy is a project dep)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# (pool_label, [campaign_dirs], baseline_cond, treatment_cond)
POOLS = [
    (
        "plan3_aux_w1.0",
        [
            "2026-04-14_00-50_plan3-a1-aux-prediction",
            "2026-04-14_22-15_plan3-a1-n10-confirm",
            "2026-04-15_08-55_plan3-a1-n15-extend",
        ],
        "pixel_baseline",
        "aux_w1.0",
    ),
    (
        "plan4_progwd_abs10k",
        [
            "2026-04-15_16-55_plan4-a1",
            "2026-04-15_23-10_plan4-a2-progwd-extend",
        ],
        "pixel_baseline",
        "progwd_abs10k",
    ),
    (
        "plan4_pixcur_abs10k",
        ["2026-04-15_16-55_plan4-a1"],
        "pixel_baseline",
        "pixcur_abs10k",
    ),
    (
        "plan5_progwd_100k",
        ["2026-04-16_04-52_plan5-a1-progwd-100k"],
        "pixel_baseline",
        "progwd_abs10k",
    ),
]


def load_cond(campaign_dirs, cond):
    """seed_int -> eval_success_rate (percent). Pools across campaigns."""
    out = {}
    for cd in campaign_dirs:
        for d in sorted(glob.glob(str(PROJECT_ROOT / "runs" / cd / "seeds" / f"{cond}_seed_*"))):
            rj = Path(d) / "results.json"
            if not rj.exists():
                continue
            try:
                with rj.open() as f:
                    r = json.load(f)
                seed = int(r["seed"])
                sr = 100.0 * float(r["eval_success_rate"])
            except (KeyError, ValueError, json.JSONDecodeError):
                continue
            out[seed] = sr
    return out


def pitman_morgan(x, y):
    """Paired-sample variance-ratio test. Returns (t_statistic, two-sided p, n)."""
    n = len(x)
    if n < 3:
        return float("nan"), float("nan"), n
    diff = [xi - yi for xi, yi in zip(x, y)]
    summ = [xi + yi for xi, yi in zip(x, y)]
    # Pearson r between diff and sum; under H0 (equal variances) r = 0.
    r, _ = stats.pearsonr(diff, summ)
    # Closed-form t statistic (Morgan 1939; df = n - 2).
    if abs(r) >= 1.0:
        return float("inf"), 0.0, n
    t = r * math.sqrt((n - 2) / (1 - r * r))
    p = 2 * (1 - stats.t.cdf(abs(t), df=n - 2))
    return float(t), float(p), n


def bootstrap_sigma_ratio_ci(x, y, n_boot=1000, rng_seed=42):
    """Bootstrap 95% CI on sigma(y) / sigma(x) over paired resamples."""
    import random

    rng = random.Random(rng_seed)
    n = len(x)
    if n < 3:
        return float("nan"), float("nan")
    ratios = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        xb = [x[i] for i in idx]
        yb = [y[i] for i in idx]
        sx = statistics.pstdev(xb)
        sy = statistics.pstdev(yb)
        if sx > 0:
            ratios.append(sy / sx)
    ratios.sort()
    lo = ratios[int(0.025 * len(ratios))]
    hi = ratios[int(0.975 * len(ratios))]
    return lo, hi


def summarise(vals):
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "sd": float("nan")}
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals) if n > 1 else 0.0
    return {"n": n, "mean": mean, "sd": sd}


def analyse_pool(pool_label, campaign_dirs, baseline_cond, treatment_cond):
    base = load_cond(campaign_dirs, baseline_cond)
    treat = load_cond(campaign_dirs, treatment_cond)
    paired_seeds = sorted(set(base).intersection(treat))
    x = [base[s] for s in paired_seeds]  # baseline SR
    y = [treat[s] for s in paired_seeds]  # treatment SR

    base_stats = summarise(x)
    treat_stats = summarise(y)
    sigma_ratio = treat_stats["sd"] / base_stats["sd"] if base_stats["sd"] > 0 else float("nan")
    pm_t, pm_p, pm_n = pitman_morgan(x, y)
    try:
        lev_stat, lev_p = stats.levene(x, y, center="median")
        lev_stat, lev_p = float(lev_stat), float(lev_p)
    except Exception:
        lev_stat, lev_p = float("nan"), float("nan")
    boot_lo, boot_hi = bootstrap_sigma_ratio_ci(x, y)

    deltas = [yi - xi for xi, yi in zip(x, y)]
    delta_stats = summarise(deltas)

    return {
        "pool": pool_label,
        "baseline_cond": baseline_cond,
        "treatment_cond": treatment_cond,
        "campaigns": campaign_dirs,
        "n_paired": len(paired_seeds),
        "paired_seeds": paired_seeds,
        "baseline": base_stats,
        "treatment": treat_stats,
        "delta": delta_stats,
        "sigma_ratio": sigma_ratio,
        "pitman_morgan_t": pm_t,
        "pitman_morgan_p": pm_p,
        "levene_stat": lev_stat,
        "levene_p": lev_p,
        "bootstrap_95_ci_sigma_ratio": [boot_lo, boot_hi],
    }


def print_table(rows):
    print("\n" + "=" * 110)
    print("PLAN5 Thread 1 — paired between-seed variance analysis")
    print("=" * 110)
    header = (
        f"{'pool':22s}  {'n':>3s}  {'μ_base':>7s}  {'σ_base':>7s}  "
        f"{'μ_treat':>7s}  {'σ_treat':>7s}  {'σ-ratio':>7s}  "
        f"{'95% CI':>16s}  {'PM p':>7s}  {'Lev p':>7s}"
    )
    print(header)
    print("-" * 110)
    for r in rows:
        n = r["n_paired"]
        if n < 2:
            print(f"{r['pool']:22s}  n={n:2d} (insufficient)")
            continue
        bm = r["baseline"]["mean"]
        bs = r["baseline"]["sd"]
        tm = r["treatment"]["mean"]
        ts = r["treatment"]["sd"]
        sr = r["sigma_ratio"]
        ci_lo, ci_hi = r["bootstrap_95_ci_sigma_ratio"]
        pmp = r["pitman_morgan_p"]
        levp = r["levene_p"]
        print(
            f"{r['pool']:22s}  {n:3d}  {bm:7.2f}  {bs:7.2f}  "
            f"{tm:7.2f}  {ts:7.2f}  {sr:7.3f}  "
            f"[{ci_lo:5.2f},{ci_hi:5.2f}]  {pmp:7.3f}  {levp:7.3f}"
        )
    print("=" * 110)


def print_latex_table(rows):
    print("\n% PLAN5 Thread 1 — variance analysis (LaTeX fragment)")
    print("\\begin{tabular}{lcrrrrrrr}")
    print("\\toprule")
    print(
        "Pool & $n$ & $\\mu_{\\text{base}}$ & $\\sigma_{\\text{base}}$ "
        "& $\\mu_{\\text{treat}}$ & $\\sigma_{\\text{treat}}$ "
        "& $\\sigma$-ratio & 95\\% CI & PM $p$ \\\\"
    )
    print("\\midrule")
    for r in rows:
        n = r["n_paired"]
        if n < 2:
            print(f"{r['pool'].replace('_', '\\_')} & {n} & — & — & — & — & — & — & — \\\\")
            continue
        bm = r["baseline"]["mean"]
        bs = r["baseline"]["sd"]
        tm = r["treatment"]["mean"]
        ts = r["treatment"]["sd"]
        sr = r["sigma_ratio"]
        ci_lo, ci_hi = r["bootstrap_95_ci_sigma_ratio"]
        pmp = r["pitman_morgan_p"]
        print(
            f"{r['pool'].replace('_', '\\_')} & {n} & {bm:.2f} & {bs:.2f} "
            f"& {tm:.2f} & {ts:.2f} & {sr:.3f} & [{ci_lo:.2f}, {ci_hi:.2f}] "
            f"& {pmp:.3f} \\\\"
        )
    print("\\bottomrule")
    print("\\end{tabular}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output directory for JSON summary (default: "
        "runs/2026-04-16_<HH-MM>_plan5-analysis/).",
    )
    args = parser.parse_args()

    if args.out is None:
        from datetime import datetime

        stamp = datetime.now().strftime("%H-%M")
        out_dir = PROJECT_ROOT / "runs" / f"2026-04-16_{stamp}_plan5-analysis"
    else:
        out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for label, dirs, base_cond, treat_cond in POOLS:
        rows.append(analyse_pool(label, dirs, base_cond, treat_cond))

    print_table(rows)
    print_latex_table(rows)

    # Small-n warning banner
    print()
    for r in rows:
        if 0 < r["n_paired"] < 5:
            print(
                f"  warning: {r['pool']} has n={r['n_paired']} paired — "
                "variance tests under-powered; report with caveat."
            )

    out_json = out_dir / "variance_summary.json"
    with out_json.open("w") as f:
        json.dump(rows, f, indent=2)
    print(f"\n[ok] wrote {out_json}")


if __name__ == "__main__":
    main()
