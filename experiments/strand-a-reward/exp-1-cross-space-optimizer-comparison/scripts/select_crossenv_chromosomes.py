"""Select one chromosome per method for Stage 2 cross-env evaluation.

Picks the (method, seed) cell with the highest paired-reeval fitness
(mean of reevaluation.json and reevaluation_b.json) for each method,
across the four search methods + extrinsic_only.

Usage: `uv run python scripts/select_crossenv_chromosomes.py` prints
one line per method:
    <method> <seed> <paired_reeval_fitness> <results_json_path>
"""

from __future__ import annotations

import json
from pathlib import Path

PHASE2_DIR = Path("tmp/phase2")
METHODS = ["ga", "random_search", "bayesian_opt", "cma_es", "extrinsic_only"]


def paired_fitness(seed_dir: Path) -> float | None:
    a = seed_dir / "reevaluation.json"
    b = seed_dir / "reevaluation_b.json"
    if not a.exists() or not b.exists():
        return None
    fa = json.load(open(a))["reeval_fitness"]
    fb = json.load(open(b))["reeval_fitness"]
    return 0.5 * (fa + fb)


def main() -> int:
    for method in METHODS:
        best = None
        for seed_dir in sorted((PHASE2_DIR / method).glob("seed_*")):
            f = paired_fitness(seed_dir)
            if f is None:
                continue
            if best is None or f > best[1]:
                best = (seed_dir, f)
        if best is None:
            print(f"[warn] no paired reeval data for {method}; skipping")
            continue
        seed_dir, fit = best
        seed = int(seed_dir.name.removeprefix("seed_"))
        print(f"{method} {seed} {fit:.6f} {seed_dir / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
