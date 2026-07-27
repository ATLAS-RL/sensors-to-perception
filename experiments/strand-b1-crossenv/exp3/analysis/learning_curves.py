"""
Learning curve analysis and AUC computation.

Extracts and analyzes learning curves from checkpoint evaluations.
"""

from typing import Dict, List, Tuple

import numpy as np


def extract_learning_curve(
    seed_results: List[Dict], metric: str = "success_rate"
) -> Tuple[List[int], List[float]]:
    """Extract learning curve from checkpoint evaluations.

    Args:
        seed_results: List of per-seed result dicts (each has 'checkpoint_evals').
        metric: Which metric to extract from checkpoints.

    Returns:
        (timesteps, values) where values are averaged across seeds.
    """
    if not seed_results or "checkpoint_evals" not in seed_results[0]:
        return ([], [])

    # Collect timesteps from first seed
    timesteps = [ckpt["timestep"] for ckpt in seed_results[0]["checkpoint_evals"]]

    # Average metric across seeds at each checkpoint
    values = []
    for t_idx in range(len(timesteps)):
        seed_vals = []
        for sr in seed_results:
            if t_idx < len(sr.get("checkpoint_evals", [])):
                seed_vals.append(sr["checkpoint_evals"][t_idx].get(metric, 0.0))
        values.append(float(np.mean(seed_vals)) if seed_vals else 0.0)

    return (timesteps, values)


def compute_auc(timesteps: List[int], values: List[float]) -> float:
    """Compute area under the learning curve using trapezoidal rule.

    Args:
        timesteps: X-axis values (training steps).
        values: Y-axis values (metric).

    Returns:
        Normalized AUC (divided by total timestep range).
    """
    if len(timesteps) < 2:
        return 0.0

    t_arr = np.array(timesteps, dtype=np.float64)
    v_arr = np.array(values, dtype=np.float64)

    auc = float(np.trapz(v_arr, t_arr))
    t_range = t_arr[-1] - t_arr[0]

    return auc / t_range if t_range > 0 else 0.0


def compute_learning_speed(
    timesteps: List[int],
    values: List[float],
    threshold: float = 0.5,
) -> float:
    """Compute timestep at which metric first exceeds threshold.

    Args:
        timesteps: X-axis values.
        values: Y-axis values.
        threshold: Value to exceed.

    Returns:
        Timestep at threshold crossing, or inf if never reached.
    """
    for t, v in zip(timesteps, values):
        if v >= threshold:
            return float(t)
    return float("inf")
