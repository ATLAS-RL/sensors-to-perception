"""Paired-offset winner's-curse reevaluation helpers.

Mirrors the exp-1 / exp-3 protocol: each Phase-2 top-ranked candidate is
retrained at two independent seed offsets and the gap between its Phase-2
fitness and the mean reeval fitness is reported.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List


def reeval_seed_plan(base_seeds: List[int], offsets: List[int]) -> List[int]:
    """Return the full list of reeval seeds (Cartesian product)."""
    return [int(b) + int(o) for b in base_seeds for o in offsets]


def winners_curse_gap(phase2_fitness: float, reeval_fitnesses: List[float]) -> Dict[str, float]:
    if not reeval_fitnesses:
        return {"gap": 0.0, "reeval_mean": 0.0, "n": 0}
    reeval_mean = float(sum(reeval_fitnesses) / len(reeval_fitnesses))
    return {
        "gap": float(phase2_fitness) - reeval_mean,
        "reeval_mean": reeval_mean,
        "n": len(reeval_fitnesses),
    }


def build_reeval_table(top_k: List[Dict], reeval_results: Dict[int, List[float]]) -> List[Dict]:
    """Combine top-k pre-reeval ranking with post-reeval means.

    top_k entries must contain: trial, fitness, params.
    reeval_results: {trial_idx -> list of reeval fitnesses}.
    """
    rows: List[Dict] = []
    for entry in top_k:
        trial_idx = entry["trial"]
        fr = reeval_results.get(trial_idx, [])
        stats = winners_curse_gap(entry["fitness"], fr)
        rows.append(
            {
                "trial": trial_idx,
                "phase2_fitness": entry["fitness"],
                "reeval_mean": stats["reeval_mean"],
                "gap": stats["gap"],
                "n_reeval": stats["n"],
                "params": entry.get("params", {}),
            }
        )
    # Sort by post-reeval fitness (descending) to show the corrected ranking.
    rows.sort(key=lambda r: -r["reeval_mean"])
    for rank, row in enumerate(rows, 1):
        row["rank_post"] = rank
    return rows


def save_reeval_json(rows: List[Dict], out_path: str | Path) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(out_path).open("w") as f:
        json.dump(rows, f, indent=2)
