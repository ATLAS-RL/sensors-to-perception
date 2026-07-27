"""
LaTeX table generation for experiment results.

Generates publication-ready tables from experiment data.
"""

from typing import Dict, List


def generate_comparison_table(
    results: List[Dict],
    caption: str = "Experimental Results",
    label: str = "tab:results",
) -> str:
    """Generate LaTeX table comparing conditions.

    Args:
        results: List of condition result dicts.
        caption: Table caption.
        label: LaTeX label.

    Returns:
        LaTeX table string.
    """
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Condition & Success Rate & Reward & CV & $n$ \\",
        r"\midrule",
    ]

    for r in results:
        name = r["condition"].replace("_", r"\_")
        success = f"{r['eval_success_mean']:.1%} $\\pm$ {r['eval_success_std']:.1%}"
        reward = f"{r['eval_reward_mean']:.1f} $\\pm$ {r['eval_reward_std']:.1f}"

        # Coefficient of variation
        cv = r["eval_success_std"] / r["eval_success_mean"] if r["eval_success_mean"] > 0 else 0.0
        cv_str = f"{cv:.2f}"
        n = len(r.get("seeds", []))

        lines.append(f"{name} & {success} & {reward} & {cv_str} & {n} \\\\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )

    return "\n".join(lines)


def generate_pairwise_table(
    names: List[str],
    p_values: List[List[float]],
    effect_sizes: List[List[float]],
    caption: str = "Pairwise Comparisons",
    label: str = "tab:pairwise",
) -> str:
    """Generate LaTeX table of pairwise statistical comparisons.

    Args:
        names: Condition names.
        p_values: Matrix of p-values (upper triangle).
        effect_sizes: Matrix of effect sizes (lower triangle).
        caption: Table caption.
        label: LaTeX label.

    Returns:
        LaTeX table string.
    """
    n = len(names)
    col_spec = "l" + "c" * n

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
    ]

    # Header
    header = " & ".join([""] + [name.replace("_", r"\_")[:12] for name in names])
    lines.append(header + r" \\")
    lines.append(r"\midrule")

    for i in range(n):
        row_name = names[i].replace("_", r"\_")[:12]
        cells = [row_name]
        for j in range(n):
            if i == j:
                cells.append("---")
            elif j > i:
                # Upper triangle: p-values
                p = p_values[i][j]
                sig = "*" if p < 0.05 else ""
                sig = "**" if p < 0.01 else sig
                sig = "***" if p < 0.001 else sig
                cells.append(f"{p:.3f}{sig}")
            else:
                # Lower triangle: effect sizes
                d = effect_sizes[i][j]
                cells.append(f"{d:.2f}")
        lines.append(" & ".join(cells) + r" \\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )

    return "\n".join(lines)
