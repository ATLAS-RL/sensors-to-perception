#!/usr/bin/env python3
"""Synthetic Monte-Carlo validation of the paired-offset reevaluation claims.

Stdlib only (random, math, statistics). No numpy / scipy. Fixed RNG seed for
reproducibility. Zero RL training: this is a pure noise-model check that the
paper's empirical catalogue is consistent with first-principles order-statistic
and variance-decomposition theory.

Three analyses, each emitting a CSV under figures/:

  1. BIAS-LAW VALIDATION  (figures/exp6_wc_sim_biaslaw.csv)
     Select the argmax over B candidates with equal true means and per-candidate
     Gaussian observation noise of scale sigma. The expected selection gap
     (observed_max - true_value_of_selected) tracks the order-statistic mean
     E[max_B Z] * sigma, which sqrt(2 log B) bounds from above. Confirms the
     c <= 1 ceiling on gap_bar = c * sigma * sqrt(2 log B).

  2. RANKING-RECOVERY PROBABILITY  (figures/exp6_wc_sim_recovery.csv)
     A small slate of candidates with true means separated by a fixed gap is run
     through a noisy search (one observation per candidate, picks the argmax),
     then a paired-offset reevaluation at n reseed budget. We report, as a
     function of the reeval budget n and the per-seed noise sigma, the
     probability that the reeval (a) recovers the true best and (b) recovers the
     full true ranking. Validates "six seeds suffice" and shows where it breaks.

  3. PAIRED vs UNPAIRED / OFFSET-SPLIT  (figures/exp6_wc_sim_offsetsplit.csv)
     Model X = mu + offset_effect(var tau2) + seed_noise(var sigma2). At a fixed
     six-seed budget, compare the realised standard error of F_reeval for
     K_off in {1, 2, 3} (six in one block; three per offset across two; two per
     offset across three) over tau2/sigma2 in {0, 0.25, 0.5, 1.0}. Generalises
     tab:two-offset-se. Honest at tau2 = 0: the three are equivalent.

Run:  python3 scripts/synthetic_validation.py
"""

import csv
import math
import os
import random
import statistics

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

SEED = 20260529
TRIALS_BIASLAW = 50000
TRIALS_RECOVERY = 30000
TRIALS_OFFSET = 50000

# Resolve figures/ relative to this file so the script runs from any cwd.
_HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.normpath(os.path.join(_HERE, "..", "figures"))


def gauss_std(rng):
    """One standard normal draw."""
    return rng.gauss(0.0, 1.0)


# --------------------------------------------------------------------------- #
# Analysis 1: bias-law validation (order-statistic ceiling)
# --------------------------------------------------------------------------- #

def run_biaslaw(rng):
    """Simulated vs analytic selection gap for argmax over B equal-mean candidates.

    With equal true means (set to 0 WLOG), the observed fitness of candidate j is
    Z_j ~ N(0, sigma^2). The selected candidate is argmax_j Z_j; its selection
    gap is max_j Z_j - true_mean_selected = max_j Z_j (since true mean is 0). The
    Monte-Carlo mean of (max_j Z_j)/sigma estimates E[max_B Z]; we compare it to
    the sqrt(2 log B) upper envelope and report the realised ratio c_emp =
    E[max_B Z] / sqrt(2 log B), which the theory says approaches but never
    exceeds 1.
    """
    rows = []
    Bs = [10, 25, 50, 100]
    sigma = 0.05  # per-seed noise scale in the paper's pixel-RL regime; gap scales linearly in sigma
    for B in Bs:
        # E[max of B standard normals], estimated by Monte Carlo.
        acc_max = 0.0
        acc_max_sq = 0.0
        # Also accumulate the selection gap in fitness units (sigma * max).
        acc_gap = 0.0
        for _ in range(TRIALS_BIASLAW):
            m = max(gauss_std(rng) for _ in range(B))
            acc_max += m
            acc_max_sq += m * m
            acc_gap += sigma * m
        e_max_sim = acc_max / TRIALS_BIASLAW
        var_max = acc_max_sq / TRIALS_BIASLAW - e_max_sim * e_max_sim
        se_e_max = math.sqrt(max(var_max, 0.0) / TRIALS_BIASLAW)
        sqrt2logB = math.sqrt(2.0 * math.log(B))
        gap_sim_pp = 100.0 * (acc_gap / TRIALS_BIASLAW)          # simulated gap in percentage points
        gap_envelope_pp = 100.0 * sigma * sqrt2logB             # sqrt(2 log B) envelope
        c_emp = e_max_sim / sqrt2logB                           # realised fraction of the ceiling
        rows.append(
            {
                "B": B,
                "sigma": f"{sigma:.4f}",
                "E_max_B_sim": f"{e_max_sim:.4f}",
                "E_max_B_sim_se": f"{se_e_max:.5f}",
                "sqrt_2logB": f"{sqrt2logB:.4f}",
                "gap_sim_pp": f"{gap_sim_pp:.4f}",
                "gap_envelope_pp": f"{gap_envelope_pp:.4f}",
                "c_ceiling_emp": f"{c_emp:.4f}",
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# Analysis 2: ranking-recovery probability
# --------------------------------------------------------------------------- #

def run_recovery(rng):
    """P(reeval recovers true best / full ranking) vs reeval budget n and sigma.

    A slate of M candidates has true means mu_k = k * gap_true for k = 0..M-1, so
    candidate M-1 is the true best and the true ranking is fixed. The noisy SEARCH
    phase takes one observation per candidate (noise scale sigma_search) and picks
    the argmax: this argmax is generally NOT the true best, which is the winner's
    curse. The paired-offset REEVAL retrains the search-selected candidate AND the
    rest of the slate at n fresh seeds (n/2 per offset across two offsets) and
    re-ranks by reeval mean. We score whether the reeval mean ranking puts the
    true best on top, and whether it recovers the entire true order.

    sigma_search is held at 0.10 (a hard search regime). The reseed noise sigma
    sweeps {0.05, 0.10}; the budget n sweeps {2, 4, 6, 10, 30}.
    """
    rows = []
    M = 4
    gap_true = 0.03  # 3 pp separation between adjacent candidates (a realistic small effect)
    sigma_search = 0.10
    true_means = [k * gap_true for k in range(M)]
    true_best = M - 1

    for sigma in (0.05, 0.10):
        for n in (2, 4, 6, 10, 30):
            best_hits = 0
            rank_hits = 0
            for _ in range(TRIALS_RECOVERY):
                # SEARCH: one noisy observation per candidate, pick argmax.
                obs = [true_means[k] + sigma_search * gauss_std(rng) for k in range(M)]
                # (the selected candidate is implied; the reeval re-scores the whole slate)

                # REEVAL: n fresh seeds per candidate, split as evenly as possible
                # across two offsets. The offset-level component is tau2 = 0 here
                # (this analysis isolates ranking recovery, not offset drift), so
                # the reeval mean is just the sample mean of n N(mu_k, sigma^2) draws.
                reeval_mean = []
                for k in range(M):
                    s = 0.0
                    for _ in range(n):
                        s += true_means[k] + sigma * gauss_std(rng)
                    reeval_mean.append(s / n)

                # Did the reeval put the true best on top?
                est_best = max(range(M), key=lambda k: reeval_mean[k])
                if est_best == true_best:
                    best_hits += 1

                # Did the reeval recover the full true order (means strictly sorted)?
                order = sorted(range(M), key=lambda k: reeval_mean[k])
                if order == list(range(M)):
                    rank_hits += 1

            p_best = best_hits / TRIALS_RECOVERY
            p_rank = rank_hits / TRIALS_RECOVERY
            # Wald SE on the recovery probabilities (for an honest error bar).
            se_best = math.sqrt(max(p_best * (1 - p_best), 0.0) / TRIALS_RECOVERY)
            se_rank = math.sqrt(max(p_rank * (1 - p_rank), 0.0) / TRIALS_RECOVERY)
            rows.append(
                {
                    "sigma": f"{sigma:.4f}",
                    "n_reeval": n,
                    "M_candidates": M,
                    "gap_true_pp": f"{100.0 * gap_true:.1f}",
                    "sigma_search": f"{sigma_search:.4f}",
                    "p_recover_best": f"{p_best:.4f}",
                    "p_recover_best_se": f"{se_best:.5f}",
                    "p_recover_full_ranking": f"{p_rank:.4f}",
                    "p_recover_full_ranking_se": f"{se_rank:.5f}",
                }
            )
    return rows


# --------------------------------------------------------------------------- #
# Analysis 3: paired vs unpaired offset split under between-offset drift
# --------------------------------------------------------------------------- #

def run_offsetsplit(rng):
    """Realised SE of F_reeval at a 6-seed budget for K_off in {1,2,3} vs tau2/sigma2.

    Model a reeval read X = mu + offset_effect + seed_noise, with
    Var(offset_effect) = tau2 and Var(seed_noise) = sigma2. We hold sigma2 fixed
    and sweep the ratio tau2/sigma2 over {0, 0.25, 0.5, 1.0}.

    The six-seed budget is split across K_off offsets:
      K_off = 1 : all six seeds share a single offset draw (one offset_effect).
      K_off = 2 : three seeds per offset, two independent offset draws.
      K_off = 3 : two seeds per offset, three independent offset draws.
    F_reeval is the grand mean of the six reads. Across trials we measure the
    empirical standard deviation of F_reeval (its realised SE) and normalise each
    K_off SE to the K_off = 2 SE at the same ratio, mirroring tab:two-offset-se.

    Analytic check: SE(F_reeval) = sqrt(tau2/K_off + sigma2/6).
    """
    rows = []
    sigma2 = 1.0  # fix within-offset variance; only the ratio matters after normalisation
    sigma = math.sqrt(sigma2)
    K_offs = [1, 2, 3]
    ratios = [0.0, 0.25, 0.5, 1.0]
    n_total = 6

    for ratio in ratios:
        tau2 = ratio * sigma2
        tau = math.sqrt(tau2)
        se_emp = {}
        se_ana = {}
        for K in K_offs:
            per_offset = n_total // K  # 6/1=6, 6/2=3, 6/3=2 (all exact)
            acc = 0.0
            acc_sq = 0.0
            for _ in range(TRIALS_OFFSET):
                reads = []
                for _off in range(K):
                    off_eff = tau * gauss_std(rng)          # shared within this offset block
                    for _s in range(per_offset):
                        reads.append(off_eff + sigma * gauss_std(rng))
                f = sum(reads) / len(reads)
                acc += f
                acc_sq += f * f
            mean_f = acc / TRIALS_OFFSET
            var_f = acc_sq / TRIALS_OFFSET - mean_f * mean_f
            se_emp[K] = math.sqrt(max(var_f, 0.0))
            se_ana[K] = math.sqrt(tau2 / K + sigma2 / n_total)
        base_emp = se_emp[2]
        base_ana = se_ana[2]
        for K in K_offs:
            rows.append(
                {
                    "tau2_over_sigma2": f"{ratio:.2f}",
                    "K_off": K,
                    "n_per_offset": n_total // K,
                    "se_emp_raw": f"{se_emp[K]:.5f}",
                    "se_emp_norm_k2": f"{se_emp[K] / base_emp:.4f}",
                    "se_analytic_norm_k2": f"{se_ana[K] / base_ana:.4f}",
                }
            )
    return rows


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #

def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    os.makedirs(FIGDIR, exist_ok=True)

    # One RNG, drawn through in a fixed order for full reproducibility.
    rng = random.Random(SEED)

    biaslaw_rows = run_biaslaw(rng)
    recovery_rows = run_recovery(rng)
    offset_rows = run_offsetsplit(rng)

    biaslaw_path = os.path.join(FIGDIR, "exp6_wc_sim_biaslaw.csv")
    recovery_path = os.path.join(FIGDIR, "exp6_wc_sim_recovery.csv")
    offset_path = os.path.join(FIGDIR, "exp6_wc_sim_offsetsplit.csv")

    write_csv(
        biaslaw_path,
        ["B", "sigma", "E_max_B_sim", "E_max_B_sim_se", "sqrt_2logB",
         "gap_sim_pp", "gap_envelope_pp", "c_ceiling_emp"],
        biaslaw_rows,
    )
    write_csv(
        recovery_path,
        ["sigma", "n_reeval", "M_candidates", "gap_true_pp", "sigma_search",
         "p_recover_best", "p_recover_best_se",
         "p_recover_full_ranking", "p_recover_full_ranking_se"],
        recovery_rows,
    )
    write_csv(
        offset_path,
        ["tau2_over_sigma2", "K_off", "n_per_offset",
         "se_emp_raw", "se_emp_norm_k2", "se_analytic_norm_k2"],
        offset_rows,
    )

    # Console summary (captured into the report).
    print("# Synthetic validation -- stdlib Monte Carlo")
    print(f"# seed={SEED}  trials: biaslaw={TRIALS_BIASLAW} "
          f"recovery={TRIALS_RECOVERY} offset={TRIALS_OFFSET}")
    print()

    print("## 1. Bias-law validation (sigma = 0.05, equal true means)")
    print("B    E[max]_sim  (+-SE)     sqrt(2logB)  gap_sim_pp  envelope_pp  c_emp")
    for r in biaslaw_rows:
        print(f"{int(r['B']):<4} {r['E_max_B_sim']:>9} (+-{r['E_max_B_sim_se']})  "
              f"{r['sqrt_2logB']:>9}   {r['gap_sim_pp']:>9}   {r['gap_envelope_pp']:>9}   "
              f"{r['c_ceiling_emp']:>5}")
    print()

    print("## 2. Ranking-recovery probability (M=4, true gap 3.0 pp, sigma_search=0.10)")
    print("sigma  n    P(best)  (+-SE)      P(full rank)  (+-SE)")
    for r in recovery_rows:
        print(f"{r['sigma']}  {int(r['n_reeval']):<3}  {r['p_recover_best']:>6} "
              f"(+-{r['p_recover_best_se']})   {r['p_recover_full_ranking']:>6} "
              f"(+-{r['p_recover_full_ranking_se']})")
    print()

    print("## 3. Offset-split SE (6-seed budget, normalised to K_off=2)")
    print("tau2/sigma2  K_off  n/off  se_emp_raw  se_emp_norm  se_analytic_norm")
    for r in offset_rows:
        print(f"{r['tau2_over_sigma2']:>10}  {int(r['K_off']):<5}  "
              f"{int(r['n_per_offset']):<5}  {r['se_emp_raw']:>9}   "
              f"{r['se_emp_norm_k2']:>9}    {r['se_analytic_norm_k2']:>9}")
    print()

    print(f"wrote: {biaslaw_path}")
    print(f"wrote: {recovery_path}")
    print(f"wrote: {offset_path}")


if __name__ == "__main__":
    main()
