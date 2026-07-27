"""Phase 1 mid-campaign status: methods × seeds completion heatmap + fitness summary.

Scans a results dir, prints:
  1. Completion grid (ok / missing) per (method × seed)
  2. Best-fitness table per method (mean, std, min, max)
  3. Wall-time totals

Usage:
    uv run python scripts/phase1_status.py --results-dir tmp/phase1

Safe to call repeatedly during an active campaign; purely read-only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, List

DEFAULT_METHODS = [
    "ga",
    "random_search",
    "bayesian_opt",
    "cma_es",
    "extrinsic_only",
    "uniform",
    "hand_tuned",
]


def _load_results(results_dir: Path) -> Dict[str, Dict[int, dict]]:
    """{method: {seed: results_dict}}. Missing entries are absent from the mapping."""
    out: Dict[str, Dict[int, dict]] = {}
    for results_json in results_dir.glob("*/seed_*/results.json"):
        method = results_json.parent.parent.name
        seed = int(results_json.parent.name.split("_")[1])
        try:
            out.setdefault(method, {})[seed] = json.loads(results_json.read_text())
        except Exception as e:
            print(f"[warn] {results_json}: {e}", file=sys.stderr)
    return out


def _fmt_table(rows: List[List[str]], headers: List[str]) -> str:
    cols = list(zip(*([headers] + rows)))
    widths = [max(len(c) for c in col) for col in cols]
    pad = lambda row: "  ".join(c.ljust(w) for c, w in zip(row, widths))
    return "\n".join([pad(headers), "  ".join("-" * w for w in widths)] + [pad(r) for r in rows])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument(
        "--methods",
        default=",".join(DEFAULT_METHODS),
        help="Comma-separated method names (default: all 7 exp-5 optimizers)",
    )
    parser.add_argument(
        "--seeds",
        default="42,123,456,789,1337,2026,7,99,314,1618",
        help="Comma-separated seed list (default: exp-5 standard 10-seed list)",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    results = _load_results(args.results_dir)

    # --- completion grid
    print(f"\n=== Completion grid ({args.results_dir}) ===\n")
    header = ["method"] + [f"s={s:<5d}" for s in seeds] + ["done/total"]
    grid_rows: List[List[str]] = []
    for m in methods:
        row = [m]
        n_done = 0
        for s in seeds:
            if s in results.get(m, {}):
                row.append("✓".ljust(6))
                n_done += 1
            else:
                row.append("·".ljust(6))
        row.append(f"{n_done:>3d}/{len(seeds)}")
        grid_rows.append(row)
    print(_fmt_table(grid_rows, header))

    # --- per-method fitness summary
    print("\n=== Fitness summary ===\n")
    header = ["method", "n", "mean", "std", "min", "max", "wall_s (sum)"]
    fit_rows: List[List[str]] = []
    for m in methods:
        per_seed: Dict[int, dict] = results.get(m, {})
        if not per_seed:
            fit_rows.append([m, "0", "-", "-", "-", "-", "-"])
            continue
        fitnesses = [float(d["best_fitness"]) for d in per_seed.values()]
        walls = [float(d.get("wall_time_s", 0.0)) for d in per_seed.values()]
        n = len(fitnesses)
        fit_rows.append(
            [
                m,
                str(n),
                f"{mean(fitnesses):.4f}",
                f"{pstdev(fitnesses):.4f}" if n > 1 else "-",
                f"{min(fitnesses):.4f}",
                f"{max(fitnesses):.4f}",
                f"{sum(walls):.0f}",
            ]
        )
    print(_fmt_table(fit_rows, header))

    # --- overall totals
    all_results = [d for per in results.values() for d in per.values()]
    total_tasks = len(methods) * len(seeds)
    done_tasks = sum(1 for m in methods for s in seeds if s in results.get(m, {}))
    total_wall = sum(float(d.get("wall_time_s", 0.0)) for d in all_results)
    total_evals = sum(int(d.get("n_evaluations", 0)) for d in all_results)
    print(
        f"\n=== Overall: {done_tasks}/{total_tasks} complete "
        f"({done_tasks / max(1, total_tasks):.1%})  "
        f"wall={total_wall:.0f}s  evals={total_evals} ==="
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
