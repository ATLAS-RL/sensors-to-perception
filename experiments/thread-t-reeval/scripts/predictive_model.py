"""Order-statistics predictive model for the gap envelope.

Mechanism. The optimiser sees B candidates each carrying within-candidate noise
sigma_reeval on top of an underlying mean. The selection step picks the
empirical max; under post-hoc max selection over Gaussian noise, the bias of
the picked candidate's reported mean obeys the order-statistic baseline

    bias = sigma_reeval * E[max_{B} N(0,1)] approx sigma_reeval * sqrt(2 log B)

This baseline is the prediction RS would obey if the B candidates were at the
SAME underlying mean. Real cells deviate from this baseline in two ways:

1. SNR damping. When candidate true means span sigma_search across the
   population, only the top few candidates (in mean) are competitive in
   noise space; the "effective B" shrinks with rising SNR = sigma_search /
   sigma_reeval.

2. Family-specific concentration. Population-based optimisers (GA) and
   model-based optimisers (BO-TPE, CMA-ES) concentrate sampling in promising
   regions, which both shrinks the effective B (correlated samples) and
   amplifies the per-region noise exposure.

We fit three nested models on the (gap x sigma_reeval x B x SNR) catalogue:

    M_unit:    gap_hat = c_family * (sigma_reeval * sqrt(2 log B))            (1-coef per family)
    M_snr:     gap_hat = c_family * (sigma_reeval * sqrt(2 log B)) * exp(-alpha * log(1 + SNR))
                       = c_family * pred_unit / (1 + SNR)^alpha               (SNR-damped)
    M_2coef:   gap_hat = c_{family, paradigm} * (sigma_reeval * sqrt(2 log B)) (per family x paradigm)

c_family is a per-optimiser-family slope; alpha is a single global SNR-damping
exponent. The exponent form recovers M_unit at alpha = 0 and approaches 1/SNR
damping at alpha = 1. M_2coef stratifies c by (family, paradigm in
{pixel-RL, tabular-HPO}) to test the BO-TPE substrate split visible in
exp6_wc_c_per_cell_summary.csv.

Outputs:
  figures/exp6_wc_predicted_vs_observed.csv   # cell-level rows with pred/obs
  figures/exp6_wc_predictive_fit.csv          # per-model summary (R^2, coefs)
  figures/exp6_wc_predictive_fit_2coef.csv    # M_2coef summary + LOOCV R^2
  figures/exp6_wc_samplesize_table.csv        # B2: sample-size guide derived
                                              # from the fitted model

The sample-size guide inverts the fitted formula to give required (k, n)
for a target detection MDE at alpha=0.05, power=0.8.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

PAPER = Path(__file__).resolve().parent.parent
SNR_CSV = PAPER / "figures" / "exp6_wc_snr.csv"
GAP_CSV = PAPER / "figures" / "exp6_wc_gap_cis.csv"
OUT_CELLS = PAPER / "figures" / "exp6_wc_predicted_vs_observed.csv"
OUT_FIT = PAPER / "figures" / "exp6_wc_predictive_fit.csv"
OUT_FIT_2COEF = PAPER / "figures" / "exp6_wc_predictive_fit_2coef.csv"
OUT_SAMPLE = PAPER / "figures" / "exp6_wc_samplesize_table.csv"

SNR_LABEL_TO_GAP_KEYS = {
    "Reward weights × GA (5-D)": ("phase1_reward_5d", "ga", "GA", 48),
    "Reward weights × CMA-ES (5-D)": ("phase1_reward_5d", "cma_es", "CMA-ES", 48),
    "Reward weights × BOHB (5-D)": ("phase1_reward_5d", "bohb", "BOHB", 50),
    "Sensory schedules × GA (13-D)": ("phase2_sensory_13d", "ga", "GA", 48),
    "Fovea hyperparameters × BO-TPE (4-D)": ("fovea_4d", "bayesian_opt", "BO-TPE", 48),
    "CFS network-mask × BO-TPE (4-D)": ("cfs_net_4d", "bayesian_opt", "BO-TPE", 48),
    "CFS input-band × BO-TPE (4-D)": ("cfs_input_4d", "bayesian_opt", "BO-TPE", 48),
    "Learned-mask β × grid (1-D)": ("learned_mask_1d", "grid", "Grid", 3),
    "YAHPO LCBench 167190 × BO-TPE (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_167190_bayesian_opt", "BO-TPE", 50),
    "YAHPO LCBench 167190 × CMA-ES (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_167190_cma_es", "CMA-ES", 50),
    "YAHPO LCBench 167190 × GA (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_167190_ga", "GA", 50),
    "YAHPO LCBench 167190 × Random Search (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_167190_random_search", "RS", 50),
    "YAHPO LCBench 167181 × BO-TPE (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_167181_bayesian_opt", "BO-TPE", 50),
    "YAHPO LCBench 167181 × CMA-ES (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_167181_cma_es", "CMA-ES", 50),
    "YAHPO LCBench 167181 × GA (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_167181_ga", "GA", 50),
    "YAHPO LCBench 167181 × Random Search (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_167181_random_search", "RS", 50),
    "YAHPO LCBench 126025 × BO-TPE (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_126025_bayesian_opt", "BO-TPE", 50),
    "YAHPO LCBench 126025 × CMA-ES (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_126025_cma_es", "CMA-ES", 50),
    "YAHPO LCBench 126025 × GA (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_126025_ga", "GA", 50),
    "YAHPO LCBench 126025 × Random Search (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_126025_random_search", "RS", 50),
    "YAHPO LCBench 168329 × BO-TPE (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_168329_bayesian_opt", "BO-TPE", 50),
    "YAHPO LCBench 168329 × CMA-ES (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_168329_cma_es", "CMA-ES", 50),
    "YAHPO LCBench 168329 × GA (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_168329_ga", "GA", 50),
    "YAHPO LCBench 168329 × Random Search (8-D)": ("yahpo_lcbench_8d", "yahpo_lcbench_168329_random_search", "RS", 50),
    "rbv2_xgboost real 31 × BO-TPE (17-D)": ("real_xgboost_anchor", "yahpo_rbv2_xgboost_real_31_bayesian_opt", "BO-TPE", 50),
    "rbv2_xgboost real 31 × CMA-ES (17-D)": ("real_xgboost_anchor", "yahpo_rbv2_xgboost_real_31_cma_es", "CMA-ES", 50),
    "rbv2_xgboost real 31 × GA (17-D)": ("real_xgboost_anchor", "yahpo_rbv2_xgboost_real_31_ga", "GA", 50),
    "rbv2_xgboost real 31 × Random Search (17-D)": ("real_xgboost_anchor", "yahpo_rbv2_xgboost_real_31_random_search", "RS", 50),
    "rbv2_xgboost real 1067 × BO-TPE (17-D)": ("real_xgboost_anchor", "yahpo_rbv2_xgboost_real_1067_bayesian_opt", "BO-TPE", 50),
    "rbv2_xgboost real 1067 × CMA-ES (17-D)": ("real_xgboost_anchor", "yahpo_rbv2_xgboost_real_1067_cma_es", "CMA-ES", 50),
    "rbv2_xgboost real 1067 × GA (17-D)": ("real_xgboost_anchor", "yahpo_rbv2_xgboost_real_1067_ga", "GA", 50),
    "rbv2_xgboost real 1067 × Random Search (17-D)": ("real_xgboost_anchor", "yahpo_rbv2_xgboost_real_1067_random_search", "RS", 50),
    "rbv2_xgboost real 1464 × BO-TPE (17-D)": ("real_xgboost_anchor", "yahpo_rbv2_xgboost_real_1464_bayesian_opt", "BO-TPE", 50),
    "rbv2_xgboost real 1464 × CMA-ES (17-D)": ("real_xgboost_anchor", "yahpo_rbv2_xgboost_real_1464_cma_es", "CMA-ES", 50),
    "rbv2_xgboost real 1464 × GA (17-D)": ("real_xgboost_anchor", "yahpo_rbv2_xgboost_real_1464_ga", "GA", 50),
    "rbv2_xgboost real 1464 × Random Search (17-D)": ("real_xgboost_anchor", "yahpo_rbv2_xgboost_real_1464_random_search", "RS", 50),
}


def parse_dim(label: str) -> int:
    m = re.search(r"\((\d+)-D\)", label)
    if not m:
        raise ValueError(f"could not parse dim from {label!r}")
    return int(m.group(1))


def classify_paradigm(label: str) -> str:
    """Mirror per_cell_c_stratification.classify_paradigm: pixel-RL vs tabular-HPO vs tabular-real."""
    label_lower = label.lower()
    if "real" in label_lower and ("yahpo" in label_lower or "rbv2" in label_lower):
        return "tabular-real"
    if "yahpo" in label_lower or "lcbench" in label_lower or "rbv2" in label_lower:
        return "tabular-HPO"
    return "pixel-RL"


def load_data(include_real: bool = False):
    """Load catalogue cells joined on (phase, method) across SNR + gap CSVs.

    Real-retrain (tabular-real) cells are excluded from the in-sample fit by
    default, because their cross-candidate variance violates the c-coefficient
    model's homogeneous-noise assumption (sigma_reeval is no longer a tight
    proxy for the cross-candidate std). Per-cell c values for tabular-real
    cells are still computed downstream by per_cell_c_stratification.py
    via the predicted_vs_observed CSV; this function controls only what
    enters fit_unit / fit_2coef. Pass include_real=True to include them.
    """
    gap_lookup: dict[tuple[str, str], float] = {}
    with GAP_CSV.open() as f:
        for row in csv.DictReader(f):
            gap_lookup[(row["phase"], row["method"])] = float(row["gap_mean"])

    cells = []
    with SNR_CSV.open() as f:
        for row in csv.DictReader(f):
            label = row["cell"]
            if label not in SNR_LABEL_TO_GAP_KEYS:
                continue
            phase, method, family, B = SNR_LABEL_TO_GAP_KEYS[label]
            if (phase, method) not in gap_lookup:
                continue
            paradigm = classify_paradigm(label)
            if not include_real and paradigm == "tabular-real":
                continue
            sigma_search = float(row["sigma_search"])
            sigma_reeval = float(row["sigma_reeval"])
            snr = float(row["snr"])
            gap = gap_lookup[(phase, method)]
            cells.append({
                "label": label,
                "family": family,
                "paradigm": paradigm,
                "dim": parse_dim(label),
                "B": int(B),
                "sigma_search": sigma_search,
                "sigma_reeval": sigma_reeval,
                "snr": snr,
                "gap": gap,
            })
    return cells


def fit_unit(cells):
    """M_unit: gap = c_family * (sigma_reeval * sqrt(2 log B)).

    Per-family least-squares slope through origin. Returns dict family -> c.
    """
    families = sorted(set(c["family"] for c in cells))
    c_by_family: dict[str, float] = {}
    for fam in families:
        rows = [c for c in cells if c["family"] == fam]
        x = np.array([c["sigma_reeval"] * np.sqrt(2 * np.log(c["B"])) for c in rows])
        y = np.array([c["gap"] for c in rows])
        # Slope through origin: c = sum(x*y) / sum(x*x)
        c = float((x * y).sum() / (x * x).sum())
        c_by_family[fam] = c
    return c_by_family


def predict_unit(cell, c_family):
    pred_unit = cell["sigma_reeval"] * np.sqrt(2 * np.log(cell["B"]))
    return c_family[cell["family"]] * pred_unit


def fit_snr(cells, n_grid: int = 41):
    """M_snr: gap = c_family * (sigma_reeval * sqrt(2 log B)) / (1 + SNR)^alpha.

    Joint fit: grid-search alpha in [0, 2], at each alpha re-fit per-family c
    via slope-through-origin on the alpha-rescaled predictor. Return the
    (c_by_family, alpha, R^2) at the best alpha.
    """
    alphas = np.linspace(0.0, 2.0, n_grid)
    best = None
    for alpha in alphas:
        families = sorted(set(c["family"] for c in cells))
        c_by_family: dict[str, float] = {}
        for fam in families:
            rows = [c for c in cells if c["family"] == fam]
            x = np.array([
                c["sigma_reeval"] * np.sqrt(2 * np.log(c["B"])) / (1.0 + c["snr"]) ** alpha
                for c in rows
            ])
            y = np.array([c["gap"] for c in rows])
            c_by_family[fam] = float((x * y).sum() / (x * x).sum())
        # Compute R^2 across all cells at this alpha
        y_all = np.array([c["gap"] for c in cells])
        y_hat = np.array([
            c_by_family[c["family"]]
            * c["sigma_reeval"] * np.sqrt(2 * np.log(c["B"]))
            / (1.0 + c["snr"]) ** alpha
            for c in cells
        ])
        ss_res = float(((y_all - y_hat) ** 2).sum())
        ss_tot = float(((y_all - y_all.mean()) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot
        if best is None or r2 > best[2]:
            best = (c_by_family, alpha, r2)
    return best  # (c_by_family, alpha, R^2)


def fit_summary(cells, c_by_family, predict_fn):
    y = np.array([c["gap"] for c in cells])
    y_hat = np.array([predict_fn(c, c_by_family) for c in cells])
    ss_res = float(((y - y_hat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(ss_res / len(y)))
    return {"r2": r2, "rmse_pp": 100.0 * rmse}


def fit_2coef(cells):
    """M_2coef: gap = c_{family, paradigm} * (sigma_reeval * sqrt(2 log B)).

    Per-(family, paradigm) least-squares slope through origin. Buckets with
    only one cell return that cell's empirical c (the slope through-origin
    on n=1 reduces to gap/x_unit).
    """
    keys = sorted({(c["family"], c["paradigm"]) for c in cells})
    c_by_key: dict[tuple[str, str], float] = {}
    for fam, par in keys:
        rows = [c for c in cells if c["family"] == fam and c["paradigm"] == par]
        x = np.array([c["sigma_reeval"] * np.sqrt(2 * np.log(c["B"])) for c in rows])
        y = np.array([c["gap"] for c in rows])
        c_by_key[(fam, par)] = float((x * y).sum() / (x * x).sum())
    return c_by_key


def predict_2coef(cell, c_by_key, fallback_family_c=None):
    """Predict using (family, paradigm) coefficient; fall back to family-mean c
    if the (family, paradigm) bucket is empty after a leave-one-out hold."""
    key = (cell["family"], cell["paradigm"])
    pred_unit = cell["sigma_reeval"] * np.sqrt(2 * np.log(cell["B"]))
    if key in c_by_key:
        return c_by_key[key] * pred_unit
    if fallback_family_c is not None and cell["family"] in fallback_family_c:
        return fallback_family_c[cell["family"]] * pred_unit
    return float("nan")


def loocv_r2(cells, fit_fn, predict_fn, fallback_fit=None):
    """Leave-one-cell-out cross-validation R^2.

    For each cell i, refit on cells \\ {i}; predict cell i; collect the
    held-out predictions. Cells whose family bucket becomes empty after
    removing cell i are SKIPPED (no in-bucket peers to validate against);
    this affects singleton families (BOHB, Grid). For M_2coef, the
    `fallback_fit=fit_unit` is invoked when the (family, paradigm) bucket
    becomes empty but the family has data on the other paradigm, within-
    family LOOCV falls back to the family-mean c.

    Returns: r2, rmse_pp, n_evaluated, n_skipped, y_hat (full-length, NaN
    at skipped indices).
    """
    n = len(cells)
    y_obs = np.array([c["gap"] for c in cells])
    y_hat = np.full(n, np.nan, dtype=float)
    for i in range(n):
        train = [c for j, c in enumerate(cells) if j != i]
        held = cells[i]
        coef = fit_fn(train)
        try:
            if fallback_fit is not None:
                fallback_c = fallback_fit(train)
                pred = predict_fn(held, coef, fallback_c)
            else:
                pred = predict_fn(held, coef)
        except KeyError:
            pred = float("nan")
        y_hat[i] = pred
    mask = ~np.isnan(y_hat)
    n_eval = int(mask.sum())
    if n_eval == 0:
        return {"r2": float("nan"), "rmse_pp": float("nan"),
                "n_evaluated": 0, "n_skipped": n, "y_hat": y_hat}
    ss_res = float(((y_obs[mask] - y_hat[mask]) ** 2).sum())
    ss_tot = float(((y_obs[mask] - y_obs[mask].mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(ss_res / n_eval))
    return {
        "r2": r2,
        "rmse_pp": 100.0 * rmse,
        "n_evaluated": n_eval,
        "n_skipped": n - n_eval,
        "y_hat": y_hat,
    }


def write_cells_csv(cells, c_unit, c_snr, alpha):
    OUT_CELLS.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CELLS.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "label", "family", "dim", "B", "sigma_reeval", "snr",
            "gap_pp", "pred_unit_pp", "pred_snr_pp", "resid_unit_pp", "resid_snr_pp",
        ])
        for c in cells:
            pred_u = c_unit[c["family"]] * c["sigma_reeval"] * np.sqrt(2 * np.log(c["B"]))
            pred_s = (
                c_snr[c["family"]]
                * c["sigma_reeval"]
                * np.sqrt(2 * np.log(c["B"]))
                / (1.0 + c["snr"]) ** alpha
            )
            w.writerow([
                c["label"], c["family"], c["dim"], c["B"],
                f"{c['sigma_reeval']:.4f}", f"{c['snr']:.2f}",
                f"{100*c['gap']:+.2f}", f"{100*pred_u:+.2f}", f"{100*pred_s:+.2f}",
                f"{100*(c['gap'] - pred_u):+.2f}", f"{100*(c['gap'] - pred_s):+.2f}",
            ])


def write_fit_csv(unit_summary, snr_summary, c_unit, c_snr, alpha):
    OUT_FIT.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FIT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "r2", "rmse_pp", "alpha", "c_GA", "c_BO-TPE", "c_CMA-ES", "c_RS", "c_BOHB", "c_Grid"])
        w.writerow([
            "M_unit (c_family * sigma_reeval * sqrt(2 log B))",
            f"{unit_summary['r2']:.3f}", f"{unit_summary['rmse_pp']:.2f}", "",
            f"{c_unit.get('GA', float('nan')):.2f}",
            f"{c_unit.get('BO-TPE', float('nan')):.2f}",
            f"{c_unit.get('CMA-ES', float('nan')):.2f}",
            f"{c_unit.get('RS', float('nan')):.2f}",
            f"{c_unit.get('BOHB', float('nan')):.2f}",
            f"{c_unit.get('Grid', float('nan')):.2f}",
        ])
        w.writerow([
            "M_snr (M_unit / (1+SNR)^alpha)",
            f"{snr_summary['r2']:.3f}", f"{snr_summary['rmse_pp']:.2f}", f"{alpha:.2f}",
            f"{c_snr.get('GA', float('nan')):.2f}",
            f"{c_snr.get('BO-TPE', float('nan')):.2f}",
            f"{c_snr.get('CMA-ES', float('nan')):.2f}",
            f"{c_snr.get('RS', float('nan')):.2f}",
            f"{c_snr.get('BOHB', float('nan')):.2f}",
            f"{c_snr.get('Grid', float('nan')):.2f}",
        ])


def write_2coef_csv(unit_summary, unit_loocv, c_2coef, two_summary, two_loocv):
    """Persist M_2coef coefficients + LOOCV head-to-head with M_unit."""
    OUT_FIT_2COEF.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FIT_2COEF.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "key", "value"])
        w.writerow(["fit_summary", "M_unit_R2_in_sample", f"{unit_summary['r2']:.3f}"])
        w.writerow(["fit_summary", "M_unit_RMSE_pp", f"{unit_summary['rmse_pp']:.2f}"])
        w.writerow(["fit_summary", "M_2coef_R2_in_sample", f"{two_summary['r2']:.3f}"])
        w.writerow(["fit_summary", "M_2coef_RMSE_pp", f"{two_summary['rmse_pp']:.2f}"])
        w.writerow(["loocv", "M_unit_R2_loocv", f"{unit_loocv['r2']:.3f}"])
        w.writerow(["loocv", "M_unit_RMSE_pp_loocv", f"{unit_loocv['rmse_pp']:.2f}"])
        w.writerow(["loocv", "M_unit_n_evaluated", str(unit_loocv["n_evaluated"])])
        w.writerow(["loocv", "M_unit_n_skipped", str(unit_loocv["n_skipped"])])
        w.writerow(["loocv", "M_2coef_R2_loocv", f"{two_loocv['r2']:.3f}"])
        w.writerow(["loocv", "M_2coef_RMSE_pp_loocv", f"{two_loocv['rmse_pp']:.2f}"])
        w.writerow(["loocv", "M_2coef_n_evaluated", str(two_loocv["n_evaluated"])])
        w.writerow(["loocv", "M_2coef_n_skipped", str(two_loocv["n_skipped"])])
        for (fam, par), c in sorted(c_2coef.items()):
            w.writerow(["c_2coef", f"{fam}__{par}", f"{c:.3f}"])


def derive_sample_size_table(c_snr, alpha):
    """B2: invert M_snr to give required reeval seed count for target detection MDE.

    For a given target MDE on the gap (in pp), per-seed within-candidate noise
    sigma_per_seed (proxy for sigma_reeval), and significance/power assumptions
    (alpha=0.05, power=0.8 -> z_alpha + z_beta approx 2.80), the required
    paired-offset seed count to detect a gap of MDE is

        n_required = (z_alpha + z_beta)^2 * sigma_per_seed^2 / MDE^2

    The model itself does not depend on the reeval seed count. We tabulate
    the seed count needed across (sigma, MDE) pairs.
    """
    z_alpha_plus_z_beta = 2.80  # alpha=0.05 (two-sided), power=0.8

    sigmas = [0.05, 0.075, 0.10]   # within-candidate per-seed noise
    mdes = [0.025, 0.05, 0.10]      # target detection size in fitness units

    rows = []
    for sigma in sigmas:
        for mde in mdes:
            n_req = (z_alpha_plus_z_beta ** 2) * (sigma ** 2) / (mde ** 2)
            n_ceil = int(np.ceil(n_req))
            rows.append({
                "sigma_per_seed_pp": int(round(sigma * 100)),
                "target_MDE_pp": int(round(mde * 100)),
                "n_required": n_ceil,
                "k_offsets": 2 if n_ceil <= 8 else 3,
                "n_per_offset": int(np.ceil(n_ceil / (2 if n_ceil <= 8 else 3))),
            })

    OUT_SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_SAMPLE.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["sigma_per_seed_pp", "target_MDE_pp", "n_required", "k_offsets", "n_per_offset"],
        )
        w.writeheader()
        w.writerows(rows)
    return rows


def main() -> int:
    cells = load_data()
    print(f"n = {len(cells)} catalogue cells loaded (surrogate paradigms only)\n")
    cells_with_real = load_data(include_real=True)
    n_real = len(cells_with_real) - len(cells)
    print(f"  (+ {n_real} tabular-real cells reported separately in predicted_vs_observed.csv)\n")

    c_unit = fit_unit(cells)
    print("M_unit (gap = c_family * sigma_reeval * sqrt(2 log B)):")
    for fam, c in sorted(c_unit.items()):
        print(f"  c_{fam:8s} = {c:.3f}")
    unit_summary = fit_summary(cells, c_unit, predict_unit)
    print(f"  R^2 = {unit_summary['r2']:.3f},  RMSE = {unit_summary['rmse_pp']:.2f} pp\n")

    c_snr, alpha, _ = fit_snr(cells)
    print(f"M_snr  (gap = c_family * sigma_reeval * sqrt(2 log B) / (1 + SNR)^alpha):")
    print(f"  alpha = {alpha:.2f}")
    for fam, c in sorted(c_snr.items()):
        print(f"  c_{fam:8s} = {c:.3f}")
    snr_summary = fit_summary(
        cells, c_snr,
        lambda cell, cf: cf[cell["family"]] * cell["sigma_reeval"]
        * np.sqrt(2 * np.log(cell["B"])) / (1.0 + cell["snr"]) ** alpha,
    )
    print(f"  R^2 = {snr_summary['r2']:.3f},  RMSE = {snr_summary['rmse_pp']:.2f} pp\n")

    c_2coef = fit_2coef(cells)
    print("M_2coef (gap = c_{family,paradigm} * sigma_reeval * sqrt(2 log B)):")
    for (fam, par), c in sorted(c_2coef.items()):
        print(f"  c_{fam:8s} {par:11s} = {c:.3f}")
    two_summary = fit_summary(
        cells, c_2coef,
        lambda cell, ck: predict_2coef(cell, ck),
    )
    print(f"  R^2 = {two_summary['r2']:.3f},  RMSE = {two_summary['rmse_pp']:.2f} pp\n")

    print("Leave-one-cell-out cross-validation:")
    unit_loocv = loocv_r2(cells, fit_unit, predict_unit)
    print(f"  M_unit  LOOCV R^2 = {unit_loocv['r2']:.3f},  RMSE = {unit_loocv['rmse_pp']:.2f} pp"
          f"  (n_eval={unit_loocv['n_evaluated']}, n_skipped={unit_loocv['n_skipped']})")
    two_loocv = loocv_r2(cells, fit_2coef, predict_2coef, fallback_fit=fit_unit)
    print(f"  M_2coef LOOCV R^2 = {two_loocv['r2']:.3f},  RMSE = {two_loocv['rmse_pp']:.2f} pp"
          f"  (n_eval={two_loocv['n_evaluated']}, n_skipped={two_loocv['n_skipped']})")
    delta = two_loocv["r2"] - unit_loocv["r2"]
    print(f"  Delta (M_2coef - M_unit) = {delta:+.3f} on R^2; "
          f"{'2-coef wins' if delta > 0 else '1-coef holds'}\n")

    write_cells_csv(cells_with_real, c_unit, c_snr, alpha)
    write_fit_csv(unit_summary, snr_summary, c_unit, c_snr, alpha)
    write_2coef_csv(unit_summary, unit_loocv, c_2coef, two_summary, two_loocv)
    sample_rows = derive_sample_size_table(c_snr, alpha)

    print(f"Wrote per-cell predictions to {OUT_CELLS}")
    print(f"Wrote per-model summary  to {OUT_FIT}")
    print(f"Wrote 2-coef + LOOCV     to {OUT_FIT_2COEF}")
    print(f"Wrote sample-size table  to {OUT_SAMPLE}  ({len(sample_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
