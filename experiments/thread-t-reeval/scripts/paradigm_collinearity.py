#!/usr/bin/env python3
"""Paradigm-collinearity diagnostic for Regularity 1 (SNR vs dimensionality).

Quantifies the between-paradigm confound the manuscript reports in
Section "Empirical Regularity": log(SNR) is collinear with the
pixel-vs-tabular paradigm split, a bare paradigm dummy fits the gap at
least as well as the noise term, and the log(SNR) slope loses
significance once the dummy is included.

Reads the committed 24-cell regression set (pixel-RL + YAHPO; the 12
real-retrain anchor cells are excluded, exactly as for
exp6_wc_regularity_fit.csv) from figures/exp6_wc_predicted_vs_observed.csv
and writes figures/exp6_wc_paradigm_dummy.csv.

Deterministic (closed-form OLS); no randomness, no training. Non-destructive:
exits non-zero if the input cache is absent rather than writing a stub.
"""
from __future__ import annotations

import csv
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
IN = os.path.join(FIG, "exp6_wc_predicted_vs_observed.csv")
OUT = os.path.join(FIG, "exp6_wc_paradigm_dummy.csv")


def paradigm(label: str) -> str:
    if "YAHPO" in label:
        return "tabular"
    if "rbv2_xgboost real" in label:
        return "real"
    return "pixel"


def ols(columns, y):
    """OLS with intercept. Returns (beta, t-test p-values, R^2, dof)."""
    from scipy import stats

    X = np.column_stack([np.ones(len(y))] + columns)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ss_res = float((resid ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot
    n, k = X.shape
    dof = n - k
    sigma2 = ss_res / dof
    cov = sigma2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    p = [2 * stats.t.sf(abs(b / s), dof) for b, s in zip(beta, se)]
    return beta, p, r2, dof


def main() -> int:
    if not os.path.exists(IN):
        sys.stderr.write(
            "ERROR: %s absent; regenerate the predicted-vs-observed cache first.\n" % IN
        )
        return 1
    rows = [r for r in csv.DictReader(open(IN)) if paradigm(r["label"]) in ("pixel", "tabular")]
    y = np.array([float(r["gap_pp"]) for r in rows])
    dim = np.array([float(r["dim"]) for r in rows])
    lsnr = np.array([math.log(float(r["snr"])) for r in rows])
    dummy = np.array([1.0 if paradigm(r["label"]) == "tabular" else 0.0 for r in rows])

    out = []
    # Reference models (reproduce exp6_wc_regularity_fit.csv M1/M2).
    b, p, r2, dof = ols([dim, lsnr], y)
    out.append(("gap ~ dim + log(SNR)", len(y), dof, r2, "log_snr", b[2], p[2]))
    # Paradigm dummy alone, and competing against the noise term.
    b, p, r2, dof = ols([dummy], y)
    out.append(("gap ~ paradigm_dummy", len(y), dof, r2, "dummy", b[1], p[1]))
    b, p, r2, dof = ols([dim, dummy], y)
    out.append(("gap ~ dim + paradigm_dummy", len(y), dof, r2, "dummy", b[2], p[2]))
    b, p, r2, dof = ols([dim, lsnr, dummy], y)
    out.append(("gap ~ dim + log(SNR) + paradigm_dummy", len(y), dof, r2, "log_snr", b[2], p[2]))

    corr = float(np.corrcoef(lsnr, dummy)[0, 1])

    with open(OUT, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "n", "df", "r2", "key_term", "key_beta", "key_p_t"])
        for model, n, dof, r2, term, beta, p in out:
            w.writerow([model, n, dof, "%.4f" % r2, term, "%+.4f" % beta, "%.4f" % p])
        w.writerow(["corr(log_SNR, paradigm_dummy)", len(y), "", "%.4f" % corr, "", "", ""])
    sys.stdout.write("wrote %s (corr log-SNR vs paradigm = %.3f)\n" % (OUT, corr))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
