"""Floor-lifting diagnostic for paired-seed Δ vs baseline analysis.

Given a Phase 1 campaign with {condition -> {seed -> eval_success_rate}}, this
computes, for each non-baseline condition:

  - per-seed Δ = treatment - baseline (matched seeds only)
  - Pearson r(baseline, treatment) — the uncoupled association ("r")
  - Pearson r(baseline, Δ) — kept as "r_coupled" for reference only: because
    cov(x, y-x) = cov(x, y) - var(x), its null expectation is ~ -0.71, not 0,
    so it is NOT evidence of floor-lifting (audit F2, fixed 2026-07-12; the
    pre-fix code reported it as the headline "floor-lifting signature")
  - half-split means: lower-half (below baseline median) and upper-half
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from .statistics import pearson_r


def floor_lifting_table(
    per_condition_seed_success: Dict[str, Dict[int, float]],
    baseline: str = "pixel_baseline",
) -> List[Dict]:
    """Compute the floor-lifting table.

    Args:
        per_condition_seed_success: {condition: {seed: eval_success_rate}}.
        baseline: baseline condition name.

    Returns:
        List of dicts, one per non-baseline condition, with keys:
            condition, n, r, r_p, r_coupled, r_coupled_p, delta_mean,
            delta_lower_half, delta_upper_half.
    """
    if baseline not in per_condition_seed_success:
        raise KeyError(f"baseline {baseline!r} missing from input")
    base = per_condition_seed_success[baseline]
    rows: List[Dict] = []
    for cond, seeds in per_condition_seed_success.items():
        if cond == baseline:
            continue
        matched = sorted(set(seeds) & set(base))
        if len(matched) < 4:
            rows.append(
                {
                    "condition": cond,
                    "n": len(matched),
                    "r": 0.0,
                    "r_p": 1.0,
                    "r_coupled": 0.0,
                    "r_coupled_p": 1.0,
                    "delta_mean": 0.0,
                    "delta_lower_half": 0.0,
                    "delta_upper_half": 0.0,
                }
            )
            continue
        base_vals = np.array([base[s] for s in matched], dtype=np.float64)
        cond_vals = np.array([seeds[s] for s in matched], dtype=np.float64)
        deltas = cond_vals - base_vals
        r, p = pearson_r(base_vals, cond_vals)
        r_coupled, p_coupled = pearson_r(base_vals, deltas)
        median = np.median(base_vals)
        lower = deltas[base_vals <= median]
        upper = deltas[base_vals > median]
        rows.append(
            {
                "condition": cond,
                "n": int(len(matched)),
                "r": float(r),
                "r_p": float(p),
                "r_coupled": float(r_coupled),
                "r_coupled_p": float(p_coupled),
                "delta_mean": float(deltas.mean()),
                "delta_lower_half": float(lower.mean() if lower.size else 0.0),
                "delta_upper_half": float(upper.mean() if upper.size else 0.0),
            }
        )
    return rows
