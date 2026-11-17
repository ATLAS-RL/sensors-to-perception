#!/usr/bin/env python3
"""Emit the five exp-2 (plan34 + plan5) figure CSVs consumed by the thesis pgfplots stack.

Outputs five CSVs (plus three sidecars) into `<atlas-rl>/thesis/figures/data/`:

  plan34_floor_lifting_scatter.csv (+ _fits)   Two-panel scatter (Plan 3 + Plan 4) with OLS fits.
  plan34_floor_lifting_halves.csv              Lower vs upper half of pixel-baseline grouped bars.
  plan34_winners_curse.csv                     Δ̄ trajectory as paired-n grows.
  plan5_variance_100k.csv (+ _meta)            Between-seed σ comparison at 100 k with bootstrap CI.
  plan5_seed_histograms.csv (+ _meta)          Pre-binned overlaid final-SR histograms.

Each CSV is paired with a standalone in `thesis/figures/tikz/<name>.tex` that
reads the CSV via `\\addplot table` and renders the figure under pgfplots, so
the thesis build has no matplotlib dependency. Re-run this script after a new
campaign lands to refresh the data; the standalones are untouched.

Run from anywhere:
    .venv/bin/python scripts/build_thesis_csvs.py
"""

from __future__ import annotations

import csv
import glob
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import scipy
from scipy import stats

HERE = Path(__file__).resolve().parent  # exp-2/scripts/
EXP2 = HERE.parent  # exp-2/
RUNS = EXP2 / "runs"
REPO_ROOT = EXP2.parent  # atlas-rl/
DATA_DIR = REPO_ROOT / "thesis" / "figures" / "data"


def _write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    print(f"[csv] {path.relative_to(REPO_ROOT)}")


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")
    print(f"[json] {path.relative_to(EXP2)}")


PLAN3_CAMPAIGNS = [
    RUNS / "2026-04-14_22-15_plan3-a1-n10-confirm",
    RUNS / "2026-04-15_08-55_plan3-a1-n15-extend",
]
PLAN4_CAMPAIGNS = [
    RUNS / "2026-04-15_16-55_plan4-a1",
    RUNS / "2026-04-15_23-10_plan4-a2-progwd-extend",
]
PLAN5_CAMPAIGN = RUNS / "2026-04-16_04-52_plan5-a1-progwd-100k"


def load_seeds(campaign_dirs: Sequence[Path], condition: str) -> dict[int, float]:
    """Return seed -> eval_success_rate * 100 (percentage points)."""
    out: dict[int, float] = {}
    for camp in campaign_dirs:
        if not camp.is_dir():
            print(f"[warn] campaign dir missing: {camp} — rows depending on it will be skipped")
            continue
        pattern = str(camp / "seeds" / f"{condition}_seed_*" / "results.json")
        for rj in sorted(glob.glob(pattern)):
            with open(rj) as f:
                r = json.load(f)
            out[int(r["seed"])] = 100.0 * float(r["eval_success_rate"])
    return out


@dataclass
class Paired:
    """Paired pixel vs treatment deltas, indexed by seed."""

    name: str
    n: int
    seeds: list[int]
    pix: list[float]
    treat: list[float]
    delta: list[float]
    mean: float
    sd: float
    dz: float
    wins: int
    pearson_r: float
    pearson_r_coupled: float

    @classmethod
    def build(
        cls, name: str, pix_by_seed: dict[int, float], treat_by_seed: dict[int, float]
    ) -> "Paired":
        seeds = sorted(set(pix_by_seed) & set(treat_by_seed))
        pix = [pix_by_seed[s] for s in seeds]
        treat = [treat_by_seed[s] for s in seeds]
        delta = [t - p for p, t in zip(pix, treat)]
        n = len(seeds)
        mean = statistics.mean(delta) if n else float("nan")
        sd = statistics.stdev(delta) if n > 1 else float("nan")
        dz = mean / sd if sd else float("nan")
        wins = sum(1 for d in delta if d > 0)
        # pearson_r is r(pix, treat): the uncoupled association between baseline and
        # treatment scores. r(pix, delta) with delta = treat - pix is mathematically
        # coupled (E[r] ~ -0.71 under the null, since cov(x, y-x) = cov(x,y) - var(x))
        # and until 2026-07-12 was reported as "floor-lifting" evidence (audit F1);
        # it is kept only as pearson_r_coupled for comparison against old reports.
        r = pearson(pix, treat) if n > 1 else float("nan")
        r_coupled = pearson(pix, delta) if n > 1 else float("nan")
        return cls(name, n, seeds, pix, treat, delta, mean, sd, dz, wins, r, r_coupled)


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))
    return num / (dx * dy) if dx * dy else 0.0


def fig_scatter(pl3: Paired, pl4: Paired) -> None:
    scatter_rows = []
    fit_rows = []
    for panel_key, p in (("plan3", pl3), ("plan4", pl4)):
        x_arr = np.asarray(p.pix, dtype=float)
        y_arr = np.asarray(p.delta, dtype=float)
        for s, x, y in zip(p.seeds, p.pix, p.delta):
            scatter_rows.append((panel_key, int(s), f"{x:.6f}", f"{y:.6f}"))
        if len(x_arr) > 1:
            m_ols, b_ols = np.polyfit(x_arr, y_arr, 1)
        else:
            m_ols, b_ols = float("nan"), float("nan")
        pix_median = float(np.median(x_arr)) if len(x_arr) else float("nan")
        fit_rows.append(
            (
                panel_key,
                f"{m_ols:.6f}",
                f"{b_ols:.6f}",
                f"{p.pearson_r:.6f}",
                p.n,
                f"{float(x_arr.min()) - 2.0:.6f}" if len(x_arr) else "nan",
                f"{float(x_arr.max()) + 2.0:.6f}" if len(x_arr) else "nan",
                f"{pix_median:.6f}",
                f"{p.pearson_r_coupled:.6f}",
            )
        )

    _write_csv(
        DATA_DIR / "plan34_floor_lifting_scatter.csv",
        ("panel", "seed", "pixel_baseline_succ", "delta"),
        scatter_rows,
    )
    _write_csv(
        DATA_DIR / "plan34_floor_lifting_scatter_fits.csv",
        (
            "panel",
            "slope",
            "intercept",
            "pearson_r",
            "n",
            "xmin",
            "xmax",
            "pix_median",
            "pearson_r_coupled",
        ),
        fit_rows,
    )


def fig_halves(pl3: Paired, pl4: Paired) -> None:
    def halves(p: Paired) -> tuple[float, float, float, float]:
        order = sorted(range(p.n), key=lambda i: p.pix[i])
        half = p.n // 2
        lower_idx = order[:half]
        upper_idx = order[-half:]
        lower = [p.delta[i] for i in lower_idx]
        upper = [p.delta[i] for i in upper_idx]
        l_mean = statistics.mean(lower)
        u_mean = statistics.mean(upper)
        l_se = statistics.stdev(lower) / math.sqrt(len(lower)) if len(lower) > 1 else 0.0
        u_se = statistics.stdev(upper) / math.sqrt(len(upper)) if len(upper) > 1 else 0.0
        return l_mean, u_mean, l_se, u_se

    p3_l, p3_u, p3_le, p3_ue = halves(pl3)
    p4_l, p4_u, p4_le, p4_ue = halves(pl4)

    _write_csv(
        DATA_DIR / "plan34_floor_lifting_halves.csv",
        ("plan", "half", "delta_mean", "se"),
        (
            ("plan3", "lower", f"{p3_l:.6f}", f"{p3_le:.6f}"),
            ("plan3", "upper", f"{p3_u:.6f}", f"{p3_ue:.6f}"),
            ("plan4", "lower", f"{p4_l:.6f}", f"{p4_le:.6f}"),
            ("plan4", "upper", f"{p4_u:.6f}", f"{p4_ue:.6f}"),
        ),
    )


def fig_winners_curse(pl3_by_n: dict[int, Paired], pl4_by_n: dict[int, Paired]) -> None:
    def _ci(p: Paired) -> tuple[float, float, float]:
        n = p.n
        if n <= 1 or math.isnan(p.sd):
            return p.mean, p.mean, p.mean
        se = p.sd / math.sqrt(n)
        # Hardcoded t_{0.975} for small df; mirrors the matplotlib version.
        t_crit = {2: 4.303, 4: 2.776, 9: 2.262, 13: 2.160}.get(n - 1, 1.96)
        return p.mean, p.mean - t_crit * se, p.mean + t_crit * se

    rows = []
    for n in sorted(pl3_by_n):
        if pl3_by_n[n].n < 2:
            print(f"[warn] plan3 n={n} snapshot has {pl3_by_n[n].n} paired seeds; row skipped")
            continue
        m, lo, hi = _ci(pl3_by_n[n])
        rows.append(("plan3", n, f"{m:.6f}", f"{lo:.6f}", f"{hi:.6f}"))
    for n in sorted(pl4_by_n):
        if pl4_by_n[n].n < 2:
            print(f"[warn] plan4 n={n} snapshot has {pl4_by_n[n].n} paired seeds; row skipped")
            continue
        m, lo, hi = _ci(pl4_by_n[n])
        rows.append(("plan4", n, f"{m:.6f}", f"{lo:.6f}", f"{hi:.6f}"))
    _write_csv(
        DATA_DIR / "plan34_winners_curse.csv",
        ("plan", "n", "mean", "ci_lo", "ci_hi"),
        rows,
    )


# The ratio interval's upper bound is unstable at 1000 resamples: on the 25 pairs it runs
# from 0.84 to 0.93 across RNG seeds. 200k resamples hold it at 0.89.
RATIO_CI_RESAMPLES = 200_000
RATIO_CI_SEED = 1


def _bootstrap_sigma_ratio_ci(
    pix: Sequence[float],
    treat: Sequence[float],
    n_boot: int = RATIO_CI_RESAMPLES,
    seed: int = RATIO_CI_SEED,
) -> tuple[float, float]:
    """Paired bootstrap 95% CI for σ(treat) / σ(pix)."""
    rng = np.random.default_rng(seed)
    n = len(pix)
    pix_arr = np.asarray(pix, dtype=float)
    tr_arr = np.asarray(treat, dtype=float)
    ratios = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sp = pix_arr[idx].std(ddof=1)
        st = tr_arr[idx].std(ddof=1)
        ratios[i] = st / sp if sp > 0 else np.nan
    ratios = ratios[np.isfinite(ratios)]
    return float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))


def _upper_bound_spread(
    pix: Sequence[float], treat: Sequence[float], n_boot: int, n_seeds: int
) -> dict[str, float | int]:
    """Spread of the interval's upper bound across RNG seeds 0..n_seeds-1 at one resample count."""
    ups = np.array(
        [_bootstrap_sigma_ratio_ci(pix, treat, n_boot=n_boot, seed=s)[1] for s in range(n_seeds)]
    )
    return {
        "resamples": n_boot,
        "rng_seeds": n_seeds,
        "upper_min": float(ups.min()),
        "upper_max": float(ups.max()),
        "upper_mean": float(ups.mean()),
        "upper_sd": float(ups.std(ddof=1)),
    }


def _pitman_morgan_p(x: Sequence[float], y: Sequence[float]) -> float:
    """Two-sided paired Pitman--Morgan equal-variance test."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if len(x_arr) != len(y_arr) or len(x_arr) < 3:
        raise ValueError("Pitman--Morgan requires equal paired samples with n >= 3")
    correlation = float(stats.pearsonr(x_arr - y_arr, x_arr + y_arr).statistic)
    if abs(correlation) >= 1.0:
        return 0.0
    statistic = correlation * math.sqrt((len(x_arr) - 2) / (1 - correlation**2))
    return float(2 * stats.t.sf(abs(statistic), df=len(x_arr) - 2))


def fig_plan5_variance(pix: Sequence[float], treat: Sequence[float]) -> None:
    pix_arr = np.asarray(pix, dtype=float)
    tr_arr = np.asarray(treat, dtype=float)
    n = len(pix_arr)
    sd_pix = float(pix_arr.std(ddof=1))
    sd_treat = float(tr_arr.std(ddof=1))
    ratio = sd_treat / sd_pix if sd_pix > 0 else float("nan")
    rng = np.random.default_rng(123)
    n_boot = 1000
    sp_boot = np.empty(n_boot)
    st_boot = np.empty(n_boot)
    for i in range(n_boot):
        sp_boot[i] = pix_arr[rng.integers(0, n, size=n)].std(ddof=1)
        st_boot[i] = tr_arr[rng.integers(0, n, size=n)].std(ddof=1)
    sp_lo, sp_hi = np.percentile(sp_boot, [2.5, 97.5])
    st_lo, st_hi = np.percentile(st_boot, [2.5, 97.5])
    ratio_lo, ratio_hi = _bootstrap_sigma_ratio_ci(pix_arr, tr_arr)
    pitman_morgan_p = _pitman_morgan_p(pix_arr, tr_arr)
    canonical = {
        "status": "canonical_thesis_export",
        "n_paired": n,
        "sigma_ratio": ratio,
        "bootstrap_95_ci_sigma_ratio": [ratio_lo, ratio_hi],
        "pitman_morgan_p": pitman_morgan_p,
        "procedure": {
            "implementation": "scripts/build_thesis_csvs.py::_bootstrap_sigma_ratio_ci",
            "resamples": RATIO_CI_RESAMPLES,
            "rng": "numpy.random.default_rng",
            "rng_seed": RATIO_CI_SEED,
            "sd": "numpy.std(ddof=1)",
            "quantiles": "numpy.percentile([2.5, 97.5], method='linear')",
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "sampling_unit": "paired seed label",
        },
        # Why the count is 200k: the evidence behind the "not converged" reason below.
        "upper_bound_stability": [
            _upper_bound_spread(pix_arr, tr_arr, n_boot=1000, n_seeds=200),
            _upper_bound_spread(pix_arr, tr_arr, n_boot=10_000, n_seeds=40),
        ],
        "supersedes": [
            {
                "interval": [0.43693997894168274, 0.8532156598546737],
                "procedure": (
                    "scripts/build_thesis_csvs.py: numpy.random.default_rng(42), "
                    "numpy.std(ddof=1), linear percentiles, 1000 resamples"
                ),
                "reason": "upper bound is a low draw; not converged at 1000 resamples",
            },
            {
                "interval": [0.4440665361397965, 0.9085864330712335],
                "procedure": (
                    "scripts/analyze_variance.py: random.Random(42), statistics.pstdev, "
                    "integer order statistics, 1000 resamples"
                ),
            },
        ],
    }
    _write_json(PLAN5_CAMPAIGN / "canonical_variance_result.json", canonical)

    _write_csv(
        DATA_DIR / "plan5_variance_100k.csv",
        ("condition", "sigma", "boot_lo", "boot_hi"),
        (
            ("pixel_baseline", f"{sd_pix:.6f}", f"{sp_lo:.6f}", f"{sp_hi:.6f}"),
            ("progwd_abs10k", f"{sd_treat:.6f}", f"{st_lo:.6f}", f"{st_hi:.6f}"),
        ),
    )
    _write_csv(
        DATA_DIR / "plan5_variance_100k_meta.csv",
        ("n", "ratio", "ratio_lo", "ratio_hi", "pitman_morgan_p"),
        (
            (
                canonical["n_paired"],
                f"{canonical['sigma_ratio']:.6f}",
                f"{canonical['bootstrap_95_ci_sigma_ratio'][0]:.6f}",
                f"{canonical['bootstrap_95_ci_sigma_ratio'][1]:.6f}",
                f"{canonical['pitman_morgan_p']:.6f}",
            ),
        ),
    )


def fig_plan5_histograms(pix: Sequence[float], treat: Sequence[float]) -> None:
    pix_arr = np.asarray(pix, dtype=float)
    tr_arr = np.asarray(treat, dtype=float)
    n = len(pix_arr)

    lo = min(pix_arr.min(), tr_arr.min()) - 5
    hi = max(pix_arr.max(), tr_arr.max()) + 5
    bins = np.linspace(max(0.0, lo), min(100.0, hi), 12)

    counts_pix, _ = np.histogram(pix_arr, bins=bins)
    counts_tr, _ = np.histogram(tr_arr, bins=bins)
    hist_rows = []
    for i in range(len(bins) - 1):
        hist_rows.append(
            (f"{bins[i]:.6f}", f"{bins[i+1]:.6f}", int(counts_pix[i]), int(counts_tr[i]))
        )
    # Sentinel row so `ybar interval` knows the right edge of the last bin.
    hist_rows.append((f"{bins[-1]:.6f}", f"{bins[-1]:.6f}", 0, 0))
    _write_csv(
        DATA_DIR / "plan5_seed_histograms.csv",
        ("bin_left", "bin_right", "count_pix", "count_treat"),
        hist_rows,
    )
    _write_csv(
        DATA_DIR / "plan5_seed_histograms_meta.csv",
        ("condition", "mean", "sigma", "n"),
        (
            ("pixel_baseline", f"{pix_arr.mean():.6f}", f"{pix_arr.std(ddof=1):.6f}", n),
            ("progwd_abs10k", f"{tr_arr.mean():.6f}", f"{tr_arr.std(ddof=1):.6f}", n),
        ),
    )


def build_plan5_figures() -> None:
    p5_pix = load_seeds([PLAN5_CAMPAIGN], "pixel_baseline")
    p5_pw = load_seeds([PLAN5_CAMPAIGN], "progwd_abs10k")
    paired_seeds = sorted(set(p5_pix) & set(p5_pw))
    pix = [p5_pix[s] for s in paired_seeds]
    treat = [p5_pw[s] for s in paired_seeds]
    if len(paired_seeds) < 2:
        print(f"[plan5] skip: only {len(paired_seeds)} paired seeds available at {PLAN5_CAMPAIGN}")
        return
    fig_plan5_variance(pix, treat)
    fig_plan5_histograms(pix, treat)


def main() -> None:
    p3_pix = {**load_seeds(PLAN3_CAMPAIGNS, "pixel_baseline")}
    p3_aux10 = {**load_seeds(PLAN3_CAMPAIGNS, "aux_w1.0")}
    pl3_pooled = Paired.build("plan3_n14", p3_pix, p3_aux10)

    p4_pix = {**load_seeds(PLAN4_CAMPAIGNS, "pixel_baseline")}
    p4_pw = {**load_seeds(PLAN4_CAMPAIGNS, "progwd_abs10k")}
    pl4_pooled = Paired.build("plan4_n10", p4_pix, p4_pw)

    # Winner's-curse trajectory snapshots match the historical n-cuts.
    PLAN3_A1 = [RUNS / "2026-04-14_17-30_plan3-a1-aux"]
    PLAN3_N10 = [RUNS / "2026-04-14_22-15_plan3-a1-n10-confirm"]
    p3_pix_a1 = load_seeds(PLAN3_A1, "pixel_baseline")
    p3_aux_a1 = load_seeds(PLAN3_A1, "aux_w1.0")
    p3_pix_n10 = {
        **load_seeds(PLAN3_A1, "pixel_baseline"),
        **load_seeds(PLAN3_N10, "pixel_baseline"),
    }
    p3_aux_n10 = {**load_seeds(PLAN3_A1, "aux_w1.0"), **load_seeds(PLAN3_N10, "aux_w1.0")}

    pl3_n3 = Paired.build("plan3_n3", p3_pix_a1, p3_aux_a1)
    pl3_n10 = Paired.build("plan3_n10", p3_pix_n10, p3_aux_n10)
    pl3_n14 = pl3_pooled

    PLAN4_A1 = [RUNS / "2026-04-15_16-55_plan4-a1"]
    p4_pix_a1 = load_seeds(PLAN4_A1, "pixel_baseline")
    p4_pw_a1 = load_seeds(PLAN4_A1, "progwd_abs10k")
    pl4_n5 = Paired.build("plan4_n5", p4_pix_a1, p4_pw_a1)
    pl4_n10 = pl4_pooled

    pl3_by_n = {3: pl3_n3, 10: pl3_n10, 14: pl3_n14}
    pl4_by_n = {5: pl4_n5, 10: pl4_n10}

    fig_scatter(pl3_pooled, pl4_pooled)
    fig_halves(pl3_pooled, pl4_pooled)
    fig_winners_curse(pl3_by_n, pl4_by_n)
    build_plan5_figures()


if __name__ == "__main__":
    main()
