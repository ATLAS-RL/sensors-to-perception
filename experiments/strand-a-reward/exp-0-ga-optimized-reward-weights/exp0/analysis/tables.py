"""
LaTeX table generation for thesis results.

Generates properly formatted LaTeX tables with booktabs styling
for direct inclusion in the thesis document.
"""

from typing import Any, Dict, List, Optional

import numpy as np


def format_mean_std(mean: float, std: float, precision: int = 4) -> str:
    """Format as mean +/- std.

    Args:
        mean: Mean value.
        std: Standard deviation.
        precision: Number of decimal places.

    Returns:
        Formatted string like "0.1234 +/- 0.0056".
    """
    return f"{mean:.{precision}f} $\\pm$ {std:.{precision}f}"


def format_ci(lower: float, upper: float, precision: int = 4) -> str:
    """Format confidence interval.

    Args:
        lower: Lower bound.
        upper: Upper bound.
        precision: Number of decimal places.

    Returns:
        Formatted string like "[0.1200, 0.1300]".
    """
    return f"[{lower:.{precision}f}, {upper:.{precision}f}]"


def _escape_latex(text: str) -> str:
    """Escape special LaTeX characters in text."""
    replacements = {
        "_": "\\_",
        "&": "\\&",
        "%": "\\%",
        "#": "\\#",
    }
    for char, escaped in replacements.items():
        text = text.replace(char, escaped)
    return text


def _bold_best(
    values: List[str], raw_values: List[float], higher_is_better: bool = True
) -> List[str]:
    """Bold the best value in a list of formatted strings.

    Args:
        values: List of formatted string values.
        raw_values: Corresponding numeric values for comparison.
        higher_is_better: Whether higher values are better.

    Returns:
        List with the best value wrapped in \\textbf{}.
    """
    if not raw_values:
        return values

    best_idx = int(np.argmax(raw_values) if higher_is_better else np.argmin(raw_values))
    result = list(values)
    result[best_idx] = f"\\textbf{{{result[best_idx]}}}"
    return result


def comparison_table(
    method_results: Dict[str, Dict[str, Any]],
    metrics: Optional[List[str]] = None,
    caption: str = "",
    label: str = "",
    precision: int = 4,
) -> str:
    """Generate LaTeX table comparing methods across metrics.

    Each method_results entry should contain "mean" and "std" for each metric,
    or alternatively the raw values under the metric name with "mean" and "std"
    nested within.

    Expected structure::

        {
            "GA": {"fitness": {"mean": 0.85, "std": 0.02}, "reward": {"mean": 12.3, "std": 1.1}},
            "Random": {"fitness": {"mean": 0.70, "std": 0.05}, "reward": {"mean": 9.8, "std": 2.0}},
        }

    Args:
        method_results: Dict mapping method name to metric dicts.
        metrics: List of metric names to include (None = all).
        caption: LaTeX caption text.
        label: LaTeX label for cross-referencing.
        precision: Decimal places for numeric formatting.

    Returns:
        LaTeX table string.
    """
    methods = list(method_results.keys())

    if metrics is None:
        # Infer metrics from first method
        first = next(iter(method_results.values()))
        metrics = [k for k in first.keys() if isinstance(first[k], dict)]

    n_metrics = len(metrics)
    col_spec = "l" + "c" * n_metrics

    lines = [
        "\\begin{table}[htbp]",
        "  \\centering",
    ]
    if caption:
        lines.append(f"  \\caption{{{caption}}}")
    if label:
        lines.append(f"  \\label{{{label}}}")
    lines.append(f"  \\begin{{tabular}}{{{col_spec}}}")
    lines.append("    \\toprule")

    # Header row
    header_metrics = [_escape_latex(m.replace("_", " ").title()) for m in metrics]
    header = "    Method & " + " & ".join(header_metrics) + " \\\\"
    lines.append(header)
    lines.append("    \\midrule")

    # Data rows
    for method in methods:
        data = method_results[method]
        cells = []
        for metric in metrics:
            m_data = data.get(metric, {})
            mean = m_data.get("mean", 0.0)
            std = m_data.get("std", 0.0)
            cells.append(format_mean_std(mean, std, precision))

        row = f"    {_escape_latex(method)} & " + " & ".join(cells) + " \\\\"
        lines.append(row)

    lines.append("    \\bottomrule")
    lines.append("  \\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines)


def pairwise_table(
    comparisons: List[Dict[str, Any]],
    caption: str = "",
    label: str = "",
    precision: int = 4,
) -> str:
    """Generate LaTeX table of pairwise statistical comparisons.

    Each comparison dict should have: group_a, group_b, U, p_raw,
    p_corrected, cohens_d, cliffs_delta (as produced by
    statistics.pairwise_comparison).

    Args:
        comparisons: List of comparison result dicts.
        caption: LaTeX caption text.
        label: LaTeX label for cross-referencing.
        precision: Decimal places for numeric formatting.

    Returns:
        LaTeX table string.
    """
    lines = [
        "\\begin{table}[htbp]",
        "  \\centering",
    ]
    if caption:
        lines.append(f"  \\caption{{{caption}}}")
    if label:
        lines.append(f"  \\label{{{label}}}")
    lines.append("  \\begin{tabular}{llccccc}")
    lines.append("    \\toprule")
    lines.append(
        "    Group A & Group B & $U$ & $p$ (raw) & $p$ (corrected) "
        "& Cohen's $d$ & Cliff's $\\delta$ \\\\"
    )
    lines.append("    \\midrule")

    for comp in comparisons:
        group_a = _escape_latex(comp["group_a"])
        group_b = _escape_latex(comp["group_b"])
        U = f"{comp['U']:.1f}"
        p_raw = f"{comp['p_raw']:.{precision}f}"
        p_corr = f"{comp['p_corrected']:.{precision}f}"
        d = f"{comp['cohens_d']:.{precision}f}"
        delta = f"{comp['cliffs_delta']:.{precision}f}"

        # Mark significant results
        sig_marker = ""
        if comp["p_corrected"] < 0.001:
            sig_marker = "***"
        elif comp["p_corrected"] < 0.01:
            sig_marker = "**"
        elif comp["p_corrected"] < 0.05:
            sig_marker = "*"

        row = (
            f"    {group_a} & {group_b} & {U} & {p_raw} & {p_corr}{sig_marker} & {d} & {delta} \\\\"
        )
        lines.append(row)

    lines.append("    \\bottomrule")
    lines.append("  \\end{tabular}")

    if any(comp["p_corrected"] < 0.05 for comp in comparisons):
        lines.append("  \\vspace{2pt}")
        lines.append(
            "  \\footnotesize{* $p < 0.05$, ** $p < 0.01$, *** $p < 0.001$ "
            "(Holm-Bonferroni corrected)}"
        )

    lines.append("\\end{table}")

    return "\n".join(lines)


def gene_sensitivity_table(
    gene_results: Dict[str, Dict[str, float]],
    caption: str = "",
    label: str = "",
    precision: int = 4,
) -> str:
    """Generate LaTeX table of gene sensitivity analysis.

    Args:
        gene_results: Dict mapping gene_name to dict of metric_name -> sensitivity value.
            Example::

                {
                    "curiosity_weight": {"fitness_delta": 0.05, "rank_correlation": 0.82},
                    "exploration_bonus": {"fitness_delta": 0.12, "rank_correlation": 0.45},
                }

        caption: LaTeX caption text.
        label: LaTeX label for cross-referencing.
        precision: Decimal places for numeric formatting.

    Returns:
        LaTeX table string.
    """
    gene_names = list(gene_results.keys())
    if not gene_names:
        return "% Empty gene sensitivity table"

    metric_names = list(next(iter(gene_results.values())).keys())
    n_metrics = len(metric_names)
    col_spec = "l" + "c" * n_metrics

    lines = [
        "\\begin{table}[htbp]",
        "  \\centering",
    ]
    if caption:
        lines.append(f"  \\caption{{{caption}}}")
    if label:
        lines.append(f"  \\label{{{label}}}")
    lines.append(f"  \\begin{{tabular}}{{{col_spec}}}")
    lines.append("    \\toprule")

    header_metrics = [_escape_latex(m.replace("_", " ").title()) for m in metric_names]
    header = "    Gene & " + " & ".join(header_metrics) + " \\\\"
    lines.append(header)
    lines.append("    \\midrule")

    for gene in gene_names:
        data = gene_results[gene]
        cells = [f"{data.get(m, 0.0):.{precision}f}" for m in metric_names]
        display_name = _escape_latex(gene.replace("_", " ").title())
        row = f"    {display_name} & " + " & ".join(cells) + " \\\\"
        lines.append(row)

    lines.append("    \\bottomrule")
    lines.append("  \\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines)


def scaling_table(
    scaling_results: Dict[str, Dict[int, Dict[str, float]]],
    caption: str = "",
    label: str = "",
    precision: int = 4,
) -> str:
    """Generate LaTeX table of compute scaling results.

    Args:
        scaling_results: Dict mapping method_name to dict of
            budget (int) -> {"mean": float, "std": float}.
            Example::

                {
                    "GA": {50: {"mean": 0.72, "std": 0.03}, 100: {"mean": 0.85, "std": 0.02}},
                    "Random": {50: {"mean": 0.60, "std": 0.05}, 100: {"mean": 0.65, "std": 0.04}},
                }

        caption: LaTeX caption text.
        label: LaTeX label for cross-referencing.
        precision: Decimal places for numeric formatting.

    Returns:
        LaTeX table string.
    """
    methods = list(scaling_results.keys())
    if not methods:
        return "% Empty scaling table"

    # Collect all budgets across methods
    all_budgets = sorted(
        set(b for method_data in scaling_results.values() for b in method_data.keys())
    )
    n_budgets = len(all_budgets)
    col_spec = "l" + "c" * n_budgets

    lines = [
        "\\begin{table}[htbp]",
        "  \\centering",
    ]
    if caption:
        lines.append(f"  \\caption{{{caption}}}")
    if label:
        lines.append(f"  \\label{{{label}}}")
    lines.append(f"  \\begin{{tabular}}{{{col_spec}}}")
    lines.append("    \\toprule")

    budget_headers = [f"$N = {b}$" for b in all_budgets]
    header = "    Method & " + " & ".join(budget_headers) + " \\\\"
    lines.append(header)
    lines.append("    \\midrule")

    # For bolding the best per column
    for budget in all_budgets:
        raw_means = []
        for method in methods:
            data = scaling_results[method].get(budget, {})
            raw_means.append(data.get("mean", float("-inf")))

    # Build rows
    for method in methods:
        cells = []
        for budget in all_budgets:
            data = scaling_results[method].get(budget, {})
            mean = data.get("mean", 0.0)
            std = data.get("std", 0.0)
            cell = format_mean_std(mean, std, precision)

            # Check if this is the best for this budget
            budget_means = [
                scaling_results[m].get(budget, {}).get("mean", float("-inf")) for m in methods
            ]
            if mean == max(budget_means) and mean > float("-inf"):
                cell = f"\\textbf{{{cell}}}"

            cells.append(cell)

        row = f"    {_escape_latex(method)} & " + " & ".join(cells) + " \\\\"
        lines.append(row)

    lines.append("    \\bottomrule")
    lines.append("  \\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines)
