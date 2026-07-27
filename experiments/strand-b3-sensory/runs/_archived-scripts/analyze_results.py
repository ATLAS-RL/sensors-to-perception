#!/usr/bin/env python3
"""Generate all figures and tables from experiment results."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use("Agg")

from src.analysis.statistics import (
    bootstrap_ci,
    cohens_d_hedges,
    kruskal_wallis_test,
    summarize_condition,
    wilcoxon_ranksum,
    bonferroni_correction,
)
from src.analysis.tables import generate_comparison_table
from src.analysis.visualization import plot_bar_comparison, plot_swarm
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


def analyze_experiment(results_path: str, output_dir: str = "tmp/figures") -> None:
    """Analyze results from a single experiment."""
    with open(results_path) as f:
        data = json.load(f)

    experiment_name = data.get("experiment", "unknown")
    conditions = data.get("conditions", [])

    if not conditions:
        logger.warning("No conditions found", path=str(results_path))
        return

    out = Path(output_dir) / experiment_name
    out.mkdir(parents=True, exist_ok=True)

    # Bar chart
    plot_bar_comparison(
        conditions,
        metric="eval_success_mean",
        std_key="eval_success_std",
        output_path=str(out / "bar_success.png"),
        title=f"{experiment_name}: Success Rate Comparison",
    )

    # Swarm plot
    plot_swarm(
        conditions,
        metric_key="eval_success_rate",
        output_path=str(out / "swarm_success.png"),
        title=f"{experiment_name}: Per-Seed Success Rates",
    )

    # Statistics
    groups = []
    names = []
    for c in conditions:
        successes = [sr["eval_success_rate"] for sr in c.get("seed_results", [])]
        if successes:
            groups.append(successes)
            names.append(c["condition"])

    if len(groups) >= 2:
        h_stat, p_val = kruskal_wallis_test(groups)
        print(f"\n{experiment_name} — Kruskal-Wallis: H={h_stat:.3f}, p={p_val:.4f}")

        # Pairwise comparisons
        print("\nPairwise Wilcoxon rank-sum tests:")
        p_values = []
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                u, p = wilcoxon_ranksum(groups[i], groups[j])
                d = cohens_d_hedges(groups[i], groups[j])
                p_values.append(p)
                print(f"  {names[i]} vs {names[j]}: U={u:.1f}, p={p:.4f}, d={d:.2f}")

        adjusted = bonferroni_correction(p_values)
        print(f"\nBonferroni-adjusted p-values: {[f'{p:.4f}' for p in adjusted]}")

    # LaTeX table
    table = generate_comparison_table(conditions, caption=experiment_name)
    table_path = out / "table.tex"
    with open(table_path, "w") as f:
        f.write(table)
    logger.info("Table saved", path=str(table_path))

    # Summary stats
    print(f"\nCondition summaries:")
    for c in conditions:
        successes = [sr["eval_success_rate"] for sr in c.get("seed_results", [])]
        if successes:
            summary = summarize_condition(successes)
            print(f"  {c['condition']}: {summary}")

    logger.info("Figures saved", path=str(out))


def main():
    setup_logging()
    results_dir = Path("tmp")

    # Find all results.json files
    result_files = sorted(results_dir.glob("*/results.json"))

    if not result_files:
        logger.warning("No results found in tmp/", hint="Run experiments first")
        return

    for rf in result_files:
        logger.info("Analyzing experiment", results_file=str(rf))
        analyze_experiment(str(rf))


if __name__ == "__main__":
    main()
