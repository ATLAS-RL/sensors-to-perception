"""Regress gap ~ dim + log(SNR) on the catalogue cells, settle the dimensionality claim.

The §4 paper headline (Regularity 1) claims a "dimensionality envelope": that gap
magnitudes track design-space dimensionality. The cached catalogue actually shows
cells at the same dim with very different gaps (e.g. 4-D fovea +8.9 vs 4-D CFS-mask +2.2)
and 8-D YAHPO cells (+0.1 to +3.2 pp) below 5-D reward cells, suggesting SNR
co-varies and the marginal effect of dim alone is weak.

This script joins figures/exp6_wc_gap_cis.csv with figures/exp6_wc_snr.csv on cell
labels, fits three nested OLS models, and reports partial coefficients with t-stats:

    M0:  gap ~ dim                          (dim alone)
    M1:  gap ~ log(SNR)                     (SNR alone)
    M2:  gap ~ dim + log(SNR)               (joint)

If dim's coefficient in M2 is small or non-significant once log(SNR) is partialled
out, §4 should demote "dimensionality envelope" to descriptive language and lead
with the GA-largest claim instead.

Output: figures/exp6_wc_regularity_fit.csv with one row per model.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

PAPER = Path(__file__).resolve().parent.parent
SNR_CSV = PAPER / "figures" / "exp6_wc_snr.csv"
GAP_CSV = PAPER / "figures" / "exp6_wc_gap_cis.csv"
OUT = PAPER / "figures" / "exp6_wc_regularity_fit.csv"

# Map (snr_csv label) -> (phase, method) keys in gap_cis CSV. Manual map because
# the snr CSV uses human-readable cell labels and the gap CSV uses snake_case.
SNR_LABEL_TO_GAP_KEYS = {
    "Reward weights × GA (5-D)": ("phase1_reward_5d", "ga"),
    "Reward weights × CMA-ES (5-D)": ("phase1_reward_5d", "cma_es"),
    "Reward weights × BOHB (5-D)": ("phase1_reward_5d", "bohb"),
    "Sensory schedules × GA (13-D)": ("phase2_sensory_13d", "ga"),
    "Fovea hyperparameters × BO-TPE (4-D)": ("fovea_4d", "bayesian_opt"),
    "CFS network-mask × BO-TPE (4-D)": ("cfs_net_4d", "bayesian_opt"),
    "CFS input-band × BO-TPE (4-D)": ("cfs_input_4d", "bayesian_opt"),
    "Learned-mask β × grid (1-D)": ("learned_mask_1d", "grid"),
    "YAHPO LCBench 167190 × BO-TPE (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_167190_bayesian_opt"),
    "YAHPO LCBench 167190 × CMA-ES (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_167190_cma_es"),
    "YAHPO LCBench 167190 × GA (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_167190_ga"),
    "YAHPO LCBench 167190 × Random Search (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_167190_random_search"),
    "YAHPO LCBench 167181 × BO-TPE (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_167181_bayesian_opt"),
    "YAHPO LCBench 167181 × CMA-ES (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_167181_cma_es"),
    "YAHPO LCBench 167181 × GA (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_167181_ga"),
    "YAHPO LCBench 167181 × Random Search (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_167181_random_search"),
    "YAHPO LCBench 126025 × BO-TPE (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_126025_bayesian_opt"),
    "YAHPO LCBench 126025 × CMA-ES (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_126025_cma_es"),
    "YAHPO LCBench 126025 × GA (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_126025_ga"),
    "YAHPO LCBench 126025 × Random Search (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_126025_random_search"),
    "YAHPO LCBench 168329 × BO-TPE (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_168329_bayesian_opt"),
    "YAHPO LCBench 168329 × CMA-ES (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_168329_cma_es"),
    "YAHPO LCBench 168329 × GA (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_168329_ga"),
    "YAHPO LCBench 168329 × Random Search (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_168329_random_search"),
}


def parse_dim(label: str) -> int:
    m = re.search(r"\((\d+)-D\)", label)
    if not m:
        raise ValueError(f"could not parse dim from {label!r}")
    return int(m.group(1))


def load_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Returns (gap_pp, dim, log_snr, labels) aligned across the catalogue intersection."""
    gap_lookup: dict[tuple[str, str], float] = {}
    with GAP_CSV.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            gap_lookup[(row["phase"], row["method"])] = float(row["gap_mean"])

    cells: list[tuple[str, int, float, float]] = []
    with SNR_CSV.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row["cell"]
            if label not in SNR_LABEL_TO_GAP_KEYS:
                continue
            keys = SNR_LABEL_TO_GAP_KEYS[label]
            if keys not in gap_lookup:
                continue
            dim = parse_dim(label)
            snr = float(row["snr"])
            gap = gap_lookup[keys]
            cells.append((label, dim, snr, gap))

    labels = [c[0] for c in cells]
    dim = np.array([c[1] for c in cells], dtype=float)
    snr = np.array([c[2] for c in cells], dtype=float)
    gap_pp = np.array([100 * c[3] for c in cells], dtype=float)  # to percentage points
    log_snr = np.log(snr)
    return gap_pp, dim, log_snr, labels


def ols(y: np.ndarray, X: np.ndarray) -> dict:
    """Plain OLS with t-stats and R^2. X is (n, p+1) with intercept column."""
    n, p1 = X.shape
    p = p1 - 1  # number of non-intercept regressors
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    y_hat = X @ beta
    resid = y - y_hat
    rss = float(resid @ resid)
    tss = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - rss / tss
    sigma2 = rss / (n - p1) if n > p1 else float("nan")
    cov = sigma2 * XtX_inv
    se = np.sqrt(np.diag(cov))
    t_stats = beta / se
    # Two-sided p-values, two ways:
    #   * normal approximation (kept for backward compatibility), and
    #   * exact Student-t on the residual df = n - p1 (the paper's headline p).
    # The small-sample catalogue (n=24, p1=3 -> df=21 for M2) makes the t-tail
    # noticeably heavier than the normal tail, so the t-based p is the one the
    # paper cites (logSNR p = 0.014 vs the 0.007 normal-approx).
    from math import erf, sqrt as msqrt
    def two_sided_p_normal(t: float) -> float:
        return 2.0 * (1.0 - 0.5 * (1 + erf(abs(t) / msqrt(2.0))))

    df = n - p1
    from scipy import stats as _sps
    def two_sided_p_t(t: float) -> float:
        if df <= 0:
            return float("nan")
        return float(2.0 * _sps.t.sf(abs(t), df))

    p_values = np.array([two_sided_p_normal(float(t)) for t in t_stats])
    p_values_t = np.array([two_sided_p_t(float(t)) for t in t_stats])
    return {
        "n": int(n),
        "p": int(p),
        "df": int(df),
        "beta": beta,
        "se": se,
        "t": t_stats,
        "p_values": p_values,
        "p_values_t": p_values_t,
        "r2": float(r2),
        "rss": float(rss),
    }


def main() -> int:
    gap_pp, dim, log_snr, labels = load_data()
    n = len(labels)
    print(f"n = {n} catalogue cells in the (gap × SNR) intersection\n")
    print("Cell-level rows:")
    print(f"  {'label':52s}  {'dim':>4s}  {'log SNR':>8s}  {'gap (pp)':>10s}")
    for lbl, d, ls, g in zip(labels, dim, log_snr, gap_pp):
        print(f"  {lbl[:52]:52s}  {d:>4.0f}  {ls:>+8.2f}  {g:>+10.3f}")
    print()

    intercept = np.ones((n, 1))
    rows: list[dict] = []
    for name, X_extra, regressor_names in [
        ("M0: gap ~ dim", dim.reshape(-1, 1), ["dim"]),
        ("M1: gap ~ log(SNR)", log_snr.reshape(-1, 1), ["log_snr"]),
        ("M2: gap ~ dim + log(SNR)", np.column_stack([dim, log_snr]), ["dim", "log_snr"]),
    ]:
        X = np.column_stack([intercept, X_extra])
        fit = ols(gap_pp, X)
        coef_str = ", ".join(
            f"{rn}: β={fit['beta'][i+1]:+.3f} (SE={fit['se'][i+1]:.3f}, t={fit['t'][i+1]:+.2f}, "
            f"p_norm={fit['p_values'][i+1]:.3g}, p_t={fit['p_values_t'][i+1]:.3g})"
            for i, rn in enumerate(regressor_names)
        )
        print(f"{name:32s}  R²={fit['r2']:.3f}  df={fit['df']}  intercept={fit['beta'][0]:+.3f}  {coef_str}")
        rows.append({
            "model": name,
            "n": fit["n"],
            "df": fit["df"],
            "r2": f"{fit['r2']:.3f}",
            "intercept": f"{fit['beta'][0]:+.3f}",
            "intercept_se": f"{fit['se'][0]:.3f}",
            "intercept_p": f"{fit['p_values'][0]:.4g}",
            "intercept_p_t": f"{fit['p_values_t'][0]:.4g}",
            "dim_beta": f"{fit['beta'][1]:+.3f}" if "dim" in regressor_names else "",
            "dim_se": f"{fit['se'][1]:.3f}" if "dim" in regressor_names else "",
            "dim_p": f"{fit['p_values'][1]:.4g}" if "dim" in regressor_names else "",
            "dim_p_t": f"{fit['p_values_t'][1]:.4g}" if "dim" in regressor_names else "",
            "log_snr_beta": (
                f"{fit['beta'][regressor_names.index('log_snr') + 1]:+.3f}"
                if "log_snr" in regressor_names else ""
            ),
            "log_snr_se": (
                f"{fit['se'][regressor_names.index('log_snr') + 1]:.3f}"
                if "log_snr" in regressor_names else ""
            ),
            "log_snr_p": (
                f"{fit['p_values'][regressor_names.index('log_snr') + 1]:.4g}"
                if "log_snr" in regressor_names else ""
            ),
            "log_snr_p_t": (
                f"{fit['p_values_t'][regressor_names.index('log_snr') + 1]:.4g}"
                if "log_snr" in regressor_names else ""
            ),
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model", "n", "df", "r2",
        "intercept", "intercept_se", "intercept_p", "intercept_p_t",
        "dim_beta", "dim_se", "dim_p", "dim_p_t",
        "log_snr_beta", "log_snr_se", "log_snr_p", "log_snr_p_t",
    ]
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} model rows to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
