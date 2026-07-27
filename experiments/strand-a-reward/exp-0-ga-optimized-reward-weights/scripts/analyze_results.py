"""Analyze results from all experiments and generate tables/figures."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import json

import numpy as np
from atlas_commons import (
    bootstrap_ci,
    full_analysis,
    get_logger,
    setup_logging,
)

logger = get_logger(__name__)


def load_results(exp_dir: Path) -> dict:
    """Load experiment_results.json from an experiment directory."""
    results_file = exp_dir / "experiment_results.json"
    if results_file.exists():
        with open(results_file) as f:
            return json.load(f)
    return {}


def print_section(title):
    """Print a formatted section header."""
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


# ---------------------------------------------------------------------------
# Per-experiment analyzers
# ---------------------------------------------------------------------------


def analyze_exp1(results_dir: Path, figures_dir: Path):
    """Analyze Experiment 1: Main Comparison."""
    print_section("Experiment 1: Main Comparison")
    data = load_results(results_dir / "exp1")
    if not data:
        print("  No results found.")
        return

    # Extract best fitnesses per method
    groups = {}
    methods = data.get("methods", {})
    for method_name, method_data in methods.items():
        fitnesses = [sr["best_fitness"] for sr in method_data.get("seed_results", [])]
        if fitnesses:
            groups[method_name] = np.array(fitnesses)

    if len(groups) < 2:
        print("  Insufficient methods for comparison.")
        return

    # Statistical analysis
    analysis = full_analysis(groups)
    print(f"  Omnibus test: H={analysis['omnibus']['H']:.4f}, p={analysis['omnibus']['p']:.6f}")
    print(f"  Significant at alpha=0.05: {analysis['significant']}")

    # Summaries
    print("\n  Method summaries:")
    for name, summary in analysis["summaries"].items():
        ci_lo, ci_hi = summary["ci_lower"], summary["ci_upper"]
        print(
            f"    {name:20s}: mean={summary['mean']:.4f}  std={summary['std']:.4f}  "
            f"95% CI=[{ci_lo:.4f}, {ci_hi:.4f}]"
        )

    # Pairwise comparisons
    print("\n  Pairwise comparisons (Holm-Bonferroni corrected):")
    for comp in analysis["pairwise"]:
        sig = "*" if comp["p_corrected"] < 0.05 else " "
        print(
            f"    {comp['group_a']:20s} vs {comp['group_b']:20s}: "
            f"p={comp['p_corrected']:.4f}{sig}  d={comp['cohens_d']:.3f}  "
            f"delta={comp['cliffs_delta']:.3f}"
        )

    # Save analysis
    analysis_path = figures_dir / "exp1_analysis.json"
    # Convert numpy types to native Python for JSON serialization
    with open(analysis_path, "w") as f:
        json.dump(
            analysis,
            f,
            indent=2,
            default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o),
        )
    print(f"\n  Analysis saved to {analysis_path}")


def analyze_exp2(results_dir: Path, figures_dir: Path):
    """Analyze Experiment 2: GA Hyperparameter Sensitivity."""
    print_section("Experiment 2: GA Hyperparameter Sensitivity")
    data = load_results(results_dir / "exp2")
    if not data:
        print("  No results found.")
        return

    variants = data.get("variants", {})
    groups = {}
    for variant_name, variant_data in variants.items():
        seed_results = variant_data.get("seed_results", [])
        fitnesses = [sr["best_fitness"] for sr in seed_results]
        if fitnesses:
            groups[variant_name] = np.array(fitnesses)

    if len(groups) < 2:
        print("  Insufficient variants for comparison.")
        return

    analysis = full_analysis(groups)
    print(f"  Omnibus test: H={analysis['omnibus']['H']:.4f}, p={analysis['omnibus']['p']:.6f}")

    # Rank variants by mean fitness
    ranked = sorted(groups.items(), key=lambda kv: np.mean(kv[1]), reverse=True)
    print("\n  Variants ranked by mean fitness:")
    for name, vals in ranked:
        ci_lo, ci_hi = bootstrap_ci(vals)
        print(
            f"    {name:12s}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}  "
            f"95% CI=[{ci_lo:.4f}, {ci_hi:.4f}]"
        )

    analysis_path = figures_dir / "exp2_analysis.json"
    with open(analysis_path, "w") as f:
        json.dump(
            analysis,
            f,
            indent=2,
            default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o),
        )
    print(f"\n  Analysis saved to {analysis_path}")


def analyze_exp3(results_dir: Path, figures_dir: Path):
    """Analyze Experiment 3: Operator Ablation."""
    print_section("Experiment 3: Operator Ablation")
    data = load_results(results_dir / "exp3")
    if not data:
        print("  No results found.")
        return

    variants = data.get("variants", {})
    groups = {}
    for variant_name, variant_data in variants.items():
        seed_results = variant_data.get("seed_results", [])
        fitnesses = [sr["best_fitness"] for sr in seed_results]
        if fitnesses:
            groups[variant_name] = np.array(fitnesses)

    if len(groups) < 2:
        print("  Insufficient variants for comparison.")
        return

    analysis = full_analysis(groups)
    print(f"  Omnibus test: H={analysis['omnibus']['H']:.4f}, p={analysis['omnibus']['p']:.6f}")

    ranked = sorted(groups.items(), key=lambda kv: np.mean(kv[1]), reverse=True)
    print("\n  Operator combinations ranked by mean fitness:")
    for name, vals in ranked:
        ops = variants[name].get("operators", {})
        ops_str = (
            f"sel={ops.get('selection', '?')}, cx={ops.get('crossover', '?')}, "
            f"mut={ops.get('mutation', '?')}"
        )
        print(f"    {name:20s} ({ops_str}): {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

    analysis_path = figures_dir / "exp3_analysis.json"
    with open(analysis_path, "w") as f:
        json.dump(
            analysis,
            f,
            indent=2,
            default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o),
        )
    print(f"\n  Analysis saved to {analysis_path}")


def analyze_exp4(results_dir: Path, figures_dir: Path):
    """Analyze Experiment 4: Gene Sensitivity."""
    print_section("Experiment 4: Gene Sensitivity")
    data = load_results(results_dir / "exp4")
    if not data:
        print("  No results found.")
        return

    variants = data.get("variants", {})

    # Separate single-gene and pair results
    single_results = {}
    pair_results = {}
    for name, vdata in variants.items():
        fitnesses = [sr["best_fitness"] for sr in vdata.get("seed_results", [])]
        if not fitnesses:
            continue
        if name.startswith("single_"):
            single_results[name.replace("single_", "")] = np.array(fitnesses)
        elif name.startswith("pair_"):
            pair_results[name.replace("pair_", "")] = np.array(fitnesses)

    print("\n  Single-gene sensitivity (ranked by mean fitness):")
    for name, vals in sorted(single_results.items(), key=lambda kv: np.mean(kv[1]), reverse=True):
        print(f"    {name:30s}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

    print("\n  Gene-pair sensitivity (ranked by mean fitness):")
    for name, vals in sorted(pair_results.items(), key=lambda kv: np.mean(kv[1]), reverse=True):
        print(f"    {name:50s}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

    # Compute marginal gene importance from pairs
    if single_results:
        all_groups = {
            **{f"single_{k}": v for k, v in single_results.items()},
            **{f"pair_{k}": v for k, v in pair_results.items()},
        }
        analysis = full_analysis(all_groups)
        print(
            f"\n  Omnibus test (all variants): H={analysis['omnibus']['H']:.4f},"
            f" p={analysis['omnibus']['p']:.6f}"
        )

    analysis_path = figures_dir / "exp4_analysis.json"
    summary_data = {
        "single_gene": {
            k: {"mean": float(np.mean(v)), "std": float(np.std(v))}
            for k, v in single_results.items()
        },
        "gene_pairs": {
            k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in pair_results.items()
        },
    }
    with open(analysis_path, "w") as f:
        json.dump(summary_data, f, indent=2)
    print(f"\n  Analysis saved to {analysis_path}")


def analyze_exp5(results_dir: Path, figures_dir: Path):
    """Analyze Experiment 5: Compute Budget Scaling."""
    print_section("Experiment 5: Compute Budget Scaling")
    data = load_results(results_dir / "exp5")
    if not data:
        print("  No results found.")
        return

    budgets_data = data.get("budgets", {})

    print("\n  Budget | Method          | Mean Fitness | Std")
    print("  " + "-" * 55)
    for budget_label in sorted(
        budgets_data.keys(), key=lambda b: budgets_data[b].get("evaluations", 0)
    ):
        bdata = budgets_data[budget_label]
        n_evals = bdata.get("evaluations", "?")
        methods = bdata.get("methods", {})
        for method_name, mdata in methods.items():
            seed_results = mdata.get("seed_results", [])
            fitnesses = [sr["best_fitness"] for sr in seed_results]
            if fitnesses:
                mean_f = np.mean(fitnesses)
                std_f = np.std(fitnesses)
                print(f"  {n_evals:>6} | {method_name:15s} | {mean_f:.4f}       | {std_f:.4f}")

    # Build scaling curves data for each method
    scaling_data = {}
    for budget_label, bdata in budgets_data.items():
        n_evals = bdata.get("evaluations", 0)
        for method_name, mdata in bdata.get("methods", {}).items():
            if method_name not in scaling_data:
                scaling_data[method_name] = {"budgets": [], "means": [], "stds": []}
            fitnesses = [sr["best_fitness"] for sr in mdata.get("seed_results", [])]
            if fitnesses:
                scaling_data[method_name]["budgets"].append(n_evals)
                scaling_data[method_name]["means"].append(float(np.mean(fitnesses)))
                scaling_data[method_name]["stds"].append(float(np.std(fitnesses)))

    analysis_path = figures_dir / "exp5_analysis.json"
    with open(analysis_path, "w") as f:
        json.dump(scaling_data, f, indent=2)
    print(f"\n  Scaling data saved to {analysis_path}")


def analyze_exp6(results_dir: Path, figures_dir: Path):
    """Analyze Experiment 6: Training Length Transfer."""
    print_section("Experiment 6: Training Length Transfer")
    data = load_results(results_dir / "exp6")
    if not data:
        print("  No results found.")
        return

    weight_sources = data.get("weight_sources", {})

    print("\n  Source          | Length | Mean Fitness | Std")
    print("  " + "-" * 55)
    for source_name, lengths in weight_sources.items():
        for label, ldata in lengths.items():
            seed_results = ldata.get("seed_results", [])
            fitnesses = [sr["best_fitness"] for sr in seed_results]
            if fitnesses:
                mean_f = np.mean(fitnesses)
                std_f = np.std(fitnesses)
                print(f"  {source_name:16s} | {label:6s} | {mean_f:.4f}       | {std_f:.4f}")

    # Compare weight sources at each training length
    for label_key in ["100k", "200k", "500k"]:
        groups = {}
        for source_name, lengths in weight_sources.items():
            if label_key in lengths:
                fitnesses = [
                    sr["best_fitness"] for sr in lengths[label_key].get("seed_results", [])
                ]
                if fitnesses:
                    groups[source_name] = np.array(fitnesses)
        if len(groups) >= 2:
            analysis = full_analysis(groups)
            print(
                f"\n  At {label_key}: H={analysis['omnibus']['H']:.4f},"
                f" p={analysis['omnibus']['p']:.6f}"
            )

    analysis_path = figures_dir / "exp6_analysis.json"
    with open(analysis_path, "w") as f:
        json.dump(weight_sources, f, indent=2, default=str)
    print(f"\n  Analysis saved to {analysis_path}")


def analyze_exp7(results_dir: Path, figures_dir: Path):
    """Analyze Experiment 7: Fitness Function Ablation."""
    print_section("Experiment 7: Fitness Function Ablation")
    data = load_results(results_dir / "exp7")
    if not data:
        print("  No results found.")
        return

    variants = data.get("variants", {})
    groups = {}
    for ff_name, vdata in variants.items():
        seed_results = vdata.get("seed_results", [])
        fitnesses = [sr["best_fitness"] for sr in seed_results]
        if fitnesses:
            groups[ff_name] = np.array(fitnesses)

    if len(groups) < 2:
        print("  Insufficient fitness function variants for comparison.")
        return

    analysis = full_analysis(groups)
    print(f"  Omnibus test: H={analysis['omnibus']['H']:.4f}, p={analysis['omnibus']['p']:.6f}")

    print("\n  Fitness functions ranked by balanced fitness:")
    ranked = sorted(groups.items(), key=lambda kv: np.mean(kv[1]), reverse=True)
    for name, vals in ranked:
        fw = variants[name].get("fitness_weights", {})
        fw_str = (
            f"s={fw.get('success_weight', 0):.1f}, e={fw.get('efficiency_weight', 0):.1f}, "
            f"r={fw.get('reward_weight', 0):.1f}"
        )
        ci_lo, ci_hi = bootstrap_ci(vals)
        print(
            f"    {name:20s} ({fw_str}): "
            f"{np.mean(vals):.4f} +/- {np.std(vals):.4f}  "
            f"95% CI=[{ci_lo:.4f}, {ci_hi:.4f}]"
        )

    # Pairwise comparisons
    print("\n  Pairwise comparisons:")
    for comp in analysis["pairwise"]:
        sig = "*" if comp["p_corrected"] < 0.05 else " "
        print(
            f"    {comp['group_a']:20s} vs {comp['group_b']:20s}: "
            f"p={comp['p_corrected']:.4f}{sig}  d={comp['cohens_d']:.3f}"
        )

    analysis_path = figures_dir / "exp7_analysis.json"
    with open(analysis_path, "w") as f:
        json.dump(
            analysis,
            f,
            indent=2,
            default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o),
        )
    print(f"\n  Analysis saved to {analysis_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

ANALYZERS = {
    "1": analyze_exp1,
    "2": analyze_exp2,
    "3": analyze_exp3,
    "4": analyze_exp4,
    "5": analyze_exp5,
    "6": analyze_exp6,
    "7": analyze_exp7,
}


def main():
    setup_logging()

    parser = argparse.ArgumentParser(description="Analyze experiment results")
    parser.add_argument(
        "--results-dir",
        type=str,
        default="tmp",
        help="Base results directory (default: tmp)",
    )
    parser.add_argument(
        "--figures-dir",
        type=str,
        default="tmp/figures",
        help="Directory for output figures and tables (default: tmp/figures)",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=list(ANALYZERS.keys()),
        help="Which experiments to analyze (default: all, i.e. 1 2 3 4 5 6 7)",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Starting analysis",
        results_dir=str(results_dir.resolve()),
        figures_dir=str(figures_dir.resolve()),
    )

    for exp_num in args.experiments:
        if exp_num in ANALYZERS:
            try:
                ANALYZERS[exp_num](results_dir, figures_dir)
            except Exception as exc:
                logger.error(
                    "Error analyzing experiment",
                    experiment=exp_num,
                    error=str(exc),
                )
        else:
            logger.warning("Unknown experiment number", experiment=exp_num)

    logger.info("Analysis complete")


if __name__ == "__main__":
    main()
