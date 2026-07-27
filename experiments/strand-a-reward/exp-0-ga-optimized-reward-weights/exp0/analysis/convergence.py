"""
GA convergence analysis utilities.

Analyzes evolution dynamics: diversity, stagnation, gene convergence, elite trajectory.
"""

from typing import Any, Dict, List, Optional

import numpy as np


def population_diversity(generation_stats: List[Dict[str, Any]]) -> List[float]:
    """Extract population diversity over generations.

    Args:
        generation_stats: List of per-generation stat dicts (from EvolutionEngine.history).

    Returns:
        List of diversity values, one per generation.
    """
    return [float(gs["population_diversity"]) for gs in generation_stats]


def fitness_trajectory(generation_stats: List[Dict[str, Any]]) -> Dict[str, List[float]]:
    """Extract fitness trajectories (best, avg, min, max).

    Args:
        generation_stats: List of per-generation stat dicts.

    Returns:
        Dictionary with keys "best", "avg", "min", "max", each mapping
        to a list of floats over generations.
    """
    return {
        "best": [float(gs["best_fitness"]) for gs in generation_stats],
        "avg": [float(gs["avg_fitness"]) for gs in generation_stats],
        "min": [float(gs["min_fitness"]) for gs in generation_stats],
        "max": [float(gs["max_fitness"]) for gs in generation_stats],
    }


def fitness_stagnation(
    generation_stats: List[Dict[str, Any]],
    window: int = 5,
    threshold: float = 0.001,
) -> Dict[str, Any]:
    """Detect fitness stagnation.

    Stagnation is declared when the improvement in best fitness over a
    rolling window falls below the given threshold.

    Args:
        generation_stats: List of per-generation stat dicts.
        window: Number of generations to look back for improvement.
        threshold: Minimum relative improvement to consider progress.

    Returns:
        Dictionary with:
            stagnation_start: Generation index where stagnation began (or None).
            stagnated: Whether the run ended in stagnation.
            improvement_rates: List of improvement rates per generation (from window onward).
            total_generations: Number of generations analyzed.
    """
    best_values = [float(gs["best_fitness"]) for gs in generation_stats]
    n = len(best_values)

    if n < window + 1:
        return {
            "stagnation_start": None,
            "stagnated": False,
            "improvement_rates": [],
            "total_generations": n,
        }

    improvement_rates = []
    stagnation_start = None

    for i in range(window, n):
        prev_best = best_values[i - window]
        curr_best = best_values[i]

        if prev_best != 0:
            rate = (curr_best - prev_best) / abs(prev_best)
        else:
            rate = float(curr_best - prev_best)

        improvement_rates.append(rate)

        if abs(rate) < threshold and stagnation_start is None:
            stagnation_start = i

        # Reset stagnation if improvement resumes
        if abs(rate) >= threshold:
            stagnation_start = None

    # Re-check: find the first generation from which stagnation never recovers
    final_stagnation_start = None
    for i in range(len(improvement_rates) - 1, -1, -1):
        if abs(improvement_rates[i]) >= threshold:
            if i + 1 < len(improvement_rates):
                final_stagnation_start = window + i + 1
            break
    else:
        # All rates below threshold
        final_stagnation_start = window

    stagnated = final_stagnation_start is not None and final_stagnation_start < n

    return {
        "stagnation_start": final_stagnation_start if stagnated else None,
        "stagnated": stagnated,
        "improvement_rates": improvement_rates,
        "total_generations": n,
    }


def gene_convergence(generation_stats: List[Dict[str, Any]]) -> Dict[str, List[float]]:
    """Track gene values of best chromosome over generations.

    Args:
        generation_stats: List of per-generation stat dicts. Each must have
            a "best_chromosome" key mapping gene names to scaled values.

    Returns:
        Dictionary mapping gene_name to a list of its value at each generation.
    """
    if not generation_stats:
        return {}

    # Collect all gene names from first generation
    first_chromo = generation_stats[0].get("best_chromosome", {})
    gene_names = list(first_chromo.keys())

    result: Dict[str, List[float]] = {name: [] for name in gene_names}

    for gs in generation_stats:
        chromo = gs.get("best_chromosome", {})
        for name in gene_names:
            result[name].append(float(chromo.get(name, 0.0)))

    return result


def convergence_speed(
    generation_stats: List[Dict[str, Any]],
    target_fraction: float = 0.9,
) -> Optional[int]:
    """How many generations to reach target_fraction of final fitness.

    Args:
        generation_stats: List of per-generation stat dicts.
        target_fraction: Fraction of final best fitness to use as the target
            (e.g. 0.9 means 90% of the final best).

    Returns:
        Generation number at which the target was first reached, or None
        if it was never reached.
    """
    best_values = [float(gs["best_fitness"]) for gs in generation_stats]

    if not best_values:
        return None

    final_fitness = best_values[-1]
    initial_fitness = best_values[0]

    if final_fitness == initial_fitness:
        return 0

    target = initial_fitness + target_fraction * (final_fitness - initial_fitness)

    for gen, fitness in enumerate(best_values):
        if final_fitness > initial_fitness:
            # Maximizing: fitness >= target
            if fitness >= target:
                return gen
        else:
            # Minimizing: fitness <= target
            if fitness <= target:
                return gen

    return None


def elite_stability(generation_stats: List[Dict[str, Any]]) -> List[bool]:
    """Whether the best chromosome changed each generation.

    Compares the best_chromosome dict between consecutive generations.
    A True value at index i means the elite was the same as generation i-1.
    The first generation is always True (no predecessor).

    Args:
        generation_stats: List of per-generation stat dicts.

    Returns:
        List of booleans indicating elite stability per generation.
    """
    if not generation_stats:
        return []

    stability = [True]  # First generation: no change by definition

    for i in range(1, len(generation_stats)):
        prev_chromo = generation_stats[i - 1].get("best_chromosome", {})
        curr_chromo = generation_stats[i].get("best_chromosome", {})

        same = True
        for key in set(prev_chromo.keys()) | set(curr_chromo.keys()):
            prev_val = prev_chromo.get(key, 0.0)
            curr_val = curr_chromo.get(key, 0.0)
            if abs(prev_val - curr_val) > 1e-9:
                same = False
                break

        stability.append(same)

    return stability


def summarize_convergence(generation_stats: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Comprehensive convergence summary for a single GA run.

    Combines all convergence metrics into a single summary dict.

    Args:
        generation_stats: List of per-generation stat dicts.

    Returns:
        Dictionary with convergence metrics including trajectory, diversity,
        stagnation, gene values, speed, and stability.
    """
    trajectory = fitness_trajectory(generation_stats)
    diversity = population_diversity(generation_stats)
    stagnation = fitness_stagnation(generation_stats)
    genes = gene_convergence(generation_stats)
    speed_90 = convergence_speed(generation_stats, target_fraction=0.9)
    speed_50 = convergence_speed(generation_stats, target_fraction=0.5)
    stability = elite_stability(generation_stats)

    n_gens = len(generation_stats)
    stable_count = sum(stability) if stability else 0

    return {
        "n_generations": n_gens,
        "fitness_trajectory": trajectory,
        "diversity_trajectory": diversity,
        "stagnation": stagnation,
        "gene_trajectories": genes,
        "convergence_speed_50pct": speed_50,
        "convergence_speed_90pct": speed_90,
        "elite_stability_rate": stable_count / n_gens if n_gens > 0 else 0.0,
        "final_best_fitness": trajectory["best"][-1] if trajectory["best"] else None,
        "final_diversity": diversity[-1] if diversity else None,
    }


def aggregate_seed_convergence(
    seed_stats: Dict[int, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Aggregate convergence metrics across multiple seeds.

    Args:
        seed_stats: Dictionary mapping seed number to its generation_stats list.

    Returns:
        Dictionary with mean/std of convergence metrics across seeds.
    """
    summaries = {seed: summarize_convergence(gs) for seed, gs in seed_stats.items()}

    # Collect scalar metrics across seeds
    final_fitnesses = [
        s["final_best_fitness"] for s in summaries.values() if s["final_best_fitness"] is not None
    ]
    speeds_90 = [
        s["convergence_speed_90pct"]
        for s in summaries.values()
        if s["convergence_speed_90pct"] is not None
    ]
    speeds_50 = [
        s["convergence_speed_50pct"]
        for s in summaries.values()
        if s["convergence_speed_50pct"] is not None
    ]
    stability_rates = [s["elite_stability_rate"] for s in summaries.values()]
    stagnated_count = sum(1 for s in summaries.values() if s["stagnation"]["stagnated"])

    return {
        "n_seeds": len(seed_stats),
        "final_fitness_mean": float(np.mean(final_fitnesses)) if final_fitnesses else None,
        "final_fitness_std": (
            float(np.std(final_fitnesses, ddof=1)) if len(final_fitnesses) > 1 else 0.0
        ),
        "convergence_speed_90pct_mean": float(np.mean(speeds_90)) if speeds_90 else None,
        "convergence_speed_50pct_mean": float(np.mean(speeds_50)) if speeds_50 else None,
        "elite_stability_rate_mean": float(np.mean(stability_rates)) if stability_rates else None,
        "stagnation_fraction": stagnated_count / len(seed_stats) if seed_stats else 0.0,
        "per_seed": summaries,
    }
