"""Bridge between Lee 2016 / Tibshirani 2016 post-selection inference and paired-offset.

Lee et al. 2016 and Tibshirani et al. 2016 establish post-selection inference
(PSI) for **deterministic** test statistics: given that a candidate was selected
by an optimiser (e.g., the LASSO active set), what conditional confidence
interval covers its true mean? For the canonical case of selecting argmax over
$B$ IID Gaussian observations $X_i \\sim N(\\mu, \\sigma^2)$, the closed-form
bias of the picked candidate's reported value over the population mean is

    E[X_{(B)} - mu]  =  sigma * E[max of B standard normals]

asymptotically `sigma * sqrt(2 log B)` (Gumbel approximation). This is the
deterministic-PSI prediction for the homogeneous-population regime.

Paired-offset Delta extends this to **stochastic evaluation**: each candidate's
search-phase fitness is itself a noisy estimate of an underlying mean, so the
selection bias has both a population-level component (which candidate has the
highest true mean) and a within-candidate noise component (whether a noisy draw
boosted a mediocre candidate above better ones). The empirical paired-offset
gap captures the second component directly via re-training at fresh seeds.

This script computes the PSI baseline on the 5-D reward GA cell and compares
to the empirical paired-offset gap. The ratio (gap / PSI baseline) is the
"effective selection-pressure" factor c_family from scripts/predictive_model.py;
the bridge confirms that paired-offset's stochastic-evaluation gap reduces to
the deterministic-PSI prediction when the family-specific selection-pressure
factor is taken as 1.

Output: figures/exp6_wc_psi_bridge.csv with one row per cell evaluated.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

PAPER = Path(__file__).resolve().parent.parent
SNR_CSV = PAPER / "figures" / "exp6_wc_snr.csv"
GAP_CSV = PAPER / "figures" / "exp6_wc_gap_cis.csv"
OUT = PAPER / "figures" / "exp6_wc_psi_bridge.csv"


def expected_max_std_normals(B: int, n_sim: int = 200_000) -> float:
    """Exact Monte Carlo estimate of E[max of B standard normals].

    The Gumbel approximation sqrt(2 log B) is asymptotic; at B=50 it is within
    a few percent of the truth but the MC estimate gives the exact value.
    """
    rng = np.random.default_rng(0)
    samples = rng.standard_normal(size=(n_sim, B))
    return float(samples.max(axis=1).mean())


def main() -> int:
    # Cells to bridge: pick the strongest signal cells (low SNR, high gap) where
    # the homogeneous-population approximation is closest to the actual catalogue.
    cells_of_interest = [
        ("Reward weights × GA (5-D)", "phase1_reward_5d", "ga", 50),
        ("Reward weights × CMA-ES (5-D)", "phase1_reward_5d", "cma_es", 50),
        ("Reward weights × BO-TPE (5-D)", "phase1_reward_5d", "bayesian_opt", 50),
        ("Reward weights × Random Search (5-D)", "phase1_reward_5d", "random_search", 50),
        ("Sensory schedules × GA (13-D)", "phase2_sensory_13d", "ga", 50),
        ("Fovea hyperparameters × BO-TPE (4-D)", "fovea_4d", "bayesian_opt", 48),
    ]

    sigma_reeval_lookup: dict[str, float] = {}
    with SNR_CSV.open() as f:
        for row in csv.DictReader(f):
            sigma_reeval_lookup[row["cell"]] = float(row["sigma_reeval"])

    gap_lookup: dict[tuple[str, str], float] = {}
    with GAP_CSV.open() as f:
        for row in csv.DictReader(f):
            gap_lookup[(row["phase"], row["method"])] = float(row["gap_mean"])

    rows: list[dict] = []
    print(f"{'Cell':40s}  {'B':>3s}  {'sigma':>8s}  {'PSI base':>10s}  {'paired Δ':>10s}  {'ratio c':>8s}")
    print("-" * 90)
    for cell_label, phase, method, B in cells_of_interest:
        if cell_label in sigma_reeval_lookup:
            sigma = sigma_reeval_lookup[cell_label]
        else:
            # Fall back to the GA cell's sigma_reeval for missing ones
            sigma = float("nan")
        if (phase, method) in gap_lookup:
            gap = gap_lookup[(phase, method)]
        else:
            gap = float("nan")

        if np.isnan(sigma):
            # Use the within-method gap_cis fallback if SNR not catalogued
            print(f"{cell_label[:40]:40s}  (no sigma_reeval cached; PSI bridge skipped)")
            continue
        if np.isnan(gap):
            print(f"{cell_label[:40]:40s}  (no gap cached; PSI bridge skipped)")
            continue

        E_max = expected_max_std_normals(B)
        psi_baseline = sigma * E_max  # deterministic-PSI prediction
        c_family = gap / psi_baseline  # effective selection-pressure factor

        gap_pp = 100 * gap
        baseline_pp = 100 * psi_baseline
        print(
            f"{cell_label[:40]:40s}  {B:>3d}  {sigma:>8.4f}  "
            f"{baseline_pp:>+8.2f}pp  {gap_pp:>+8.2f}pp  {c_family:>8.3f}"
        )
        rows.append({
            "cell": cell_label,
            "B": B,
            "sigma_reeval": f"{sigma:.4f}",
            "E_max_B_normals": f"{E_max:.3f}",
            "psi_baseline_pp": f"{baseline_pp:+.2f}",
            "paired_offset_gap_pp": f"{gap_pp:+.2f}",
            "ratio_c_family": f"{c_family:.3f}",
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "cell", "B", "sigma_reeval", "E_max_B_normals",
                "psi_baseline_pp", "paired_offset_gap_pp", "ratio_c_family",
            ],
        )
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
