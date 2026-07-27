"""Publication-quality visualization for experiment results.

All plots use the canonical atlas-commons thesis style. Every plotting function
returns a matplotlib Figure and optionally saves it to disk via
`atlas_commons.save_figure` (writes both PDF and PNG).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from atlas_commons import (
    CONFIDENCE_ALPHA,
    CONFIDENCE_FILL,
    THESIS_COLORS,
    apply_thesis_style,
    column,
    custom,
    get_color_cycle,
    save_figure,
    sequential_cmap,
)

from .convergence import fitness_trajectory, gene_convergence, population_diversity

apply_thesis_style()

# Default figure size for single-column thesis figures.
_FIGSIZE: Tuple[float, float] = column(0.62)


def _save_and_return(fig: plt.Figure, output_path: Optional[Path]) -> plt.Figure:
    """Save figure as PDF + PNG via atlas-commons, then return it."""
    if output_path is not None:
        save_figure(fig, Path(output_path), close=False)
    return fig


# ── Bar comparison ──────────────────────────────────────────────────────────


def plot_bar_comparison(
    method_results: Dict[str, List[float]],
    metric_name: str = "Best Fitness",
    output_path: Optional[Path] = None,
    figsize: Tuple[float, float] = _FIGSIZE,
) -> plt.Figure:
    """Bar chart comparing methods with error bars."""
    fig, ax = plt.subplots(figsize=figsize)

    names = list(method_results.keys())
    means = [np.mean(v) for v in method_results.values()]
    stds = [np.std(v, ddof=1) if len(v) > 1 else 0.0 for v in method_results.values()]

    colors = get_color_cycle(len(names))
    ax.bar(
        names,
        means,
        yerr=stds,
        capsize=4,
        color=colors,
        edgecolor=THESIS_COLORS["grey"],
        linewidth=0.8,
    )

    # Overlay individual data points
    rng = np.random.default_rng(42)
    for i, values in enumerate(method_results.values()):
        jitter = rng.uniform(-0.15, 0.15, size=len(values))
        ax.scatter(
            [i + j for j in jitter],
            values,
            color="#0f172a",
            s=14,
            alpha=0.6,
            zorder=3,
        )

    ax.set_ylabel(metric_name)
    ax.set_title(f"{metric_name} by Method")
    fig.tight_layout()

    return _save_and_return(fig, output_path)


# ── Convergence curve ───────────────────────────────────────────────────────


def plot_convergence_curve(
    generation_stats: List[Dict[str, Any]],
    output_path: Optional[Path] = None,
    show_fill: bool = True,
    figsize: Tuple[float, float] = _FIGSIZE,
) -> plt.Figure:
    """Fitness convergence over generations (best, avg +/- std)."""
    fig, ax = plt.subplots(figsize=figsize)

    traj = fitness_trajectory(generation_stats)
    gens = list(range(len(traj["best"])))
    std_values = [float(gs["std_fitness"]) for gs in generation_stats]

    ax.plot(gens, traj["best"], label="Best", linewidth=1.6, color=THESIS_COLORS["blue"])
    ax.plot(
        gens,
        traj["avg"],
        label="Average",
        linewidth=1.2,
        linestyle="--",
        color=THESIS_COLORS["red"],
    )

    if show_fill:
        avg = np.array(traj["avg"])
        std = np.array(std_values)
        ax.fill_between(
            gens,
            avg - std,
            avg + std,
            alpha=CONFIDENCE_ALPHA,
            color=THESIS_COLORS["red"],
            label="Avg +/- Std",
        )

    ax.set_xlabel("Generation")
    ax.set_ylabel("Fitness")
    ax.set_title("Fitness Convergence")
    ax.legend(loc="lower right")
    fig.tight_layout()

    return _save_and_return(fig, output_path)


# ── Multi-seed convergence ──────────────────────────────────────────────────


def plot_multi_seed_convergence(
    seed_stats: Dict[int, List[Dict[str, Any]]],
    output_path: Optional[Path] = None,
    figsize: Tuple[float, float] = _FIGSIZE,
) -> plt.Figure:
    """Convergence curves for multiple seeds with overlaid mean."""
    fig, ax = plt.subplots(figsize=figsize)

    colors = get_color_cycle(len(seed_stats))
    all_best = []

    for idx, (seed, stats_list) in enumerate(sorted(seed_stats.items())):
        traj = fitness_trajectory(stats_list)
        best = traj["best"]
        gens = list(range(len(best)))
        ax.plot(
            gens,
            best,
            alpha=0.5,
            linewidth=0.9,
            color=colors[idx],
            label=f"Seed {seed}",
        )
        all_best.append(best)

    if all_best:
        max_len = max(len(b) for b in all_best)
        padded = np.array(
            [b + [b[-1]] * (max_len - len(b)) if len(b) < max_len else b for b in all_best]
        )
        mean_best = np.mean(padded, axis=0)
        std_best = np.std(padded, axis=0)
        gens_mean = list(range(max_len))

        ax.plot(gens_mean, mean_best, linewidth=1.8, color="#0f172a", label="Mean")
        ax.fill_between(
            gens_mean,
            mean_best - std_best,
            mean_best + std_best,
            alpha=CONFIDENCE_ALPHA,
            color=CONFIDENCE_FILL,
        )

    ax.set_xlabel("Generation")
    ax.set_ylabel("Best Fitness")
    ax.set_title("Multi-Seed Convergence")
    ax.legend(loc="lower right", ncol=2)
    fig.tight_layout()

    return _save_and_return(fig, output_path)


# ── Gene evolution ──────────────────────────────────────────────────────────


def plot_gene_evolution(
    generation_stats: List[Dict[str, Any]],
    output_path: Optional[Path] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> plt.Figure:
    """Gene values of best chromosome over generations (subplots)."""
    genes = gene_convergence(generation_stats)
    n_genes = len(genes)

    if n_genes == 0:
        fig, ax = plt.subplots(figsize=figsize or _FIGSIZE)
        ax.text(0.5, 0.5, "No gene data", ha="center", va="center", transform=ax.transAxes)
        return _save_and_return(fig, output_path)

    if figsize is None:
        # Stack genes vertically; keep width = textwidth, scale height with n_genes.
        figsize = custom(4.2, 0.42 * n_genes)

    fig, axes = plt.subplots(n_genes, 1, figsize=figsize, sharex=True)
    if n_genes == 1:
        axes = [axes]

    colors = get_color_cycle(n_genes)
    gens = list(range(len(generation_stats)))

    for idx, (gene_name, values) in enumerate(genes.items()):
        ax = axes[idx]
        ax.plot(gens, values, linewidth=1.4, color=colors[idx])
        ax.set_ylabel(gene_name.replace("_", " ").title())

    axes[-1].set_xlabel("Generation")
    fig.suptitle("Gene Evolution (Best Chromosome)", y=1.0)
    fig.tight_layout()

    return _save_and_return(fig, output_path)


# ── Radar / spider chart ───────────────────────────────────────────────────


def plot_weight_radar(
    weights_dict: Dict[str, Dict[str, float]],
    output_path: Optional[Path] = None,
    figsize: Tuple[float, float] = (4.2, 4.2),
) -> plt.Figure:
    """Radar / spider chart comparing weight profiles across methods."""
    first_profile = next(iter(weights_dict.values()))
    gene_names = list(first_profile.keys())
    n_genes = len(gene_names)

    angles = np.linspace(0, 2 * np.pi, n_genes, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=figsize, subplot_kw={"projection": "polar"})
    colors = get_color_cycle(len(weights_dict))

    for idx, (method_name, weights) in enumerate(weights_dict.items()):
        values = [weights.get(g, 0.0) for g in gene_names]
        values += values[:1]
        ax.plot(angles, values, linewidth=1.4, label=method_name, color=colors[idx])
        ax.fill(angles, values, alpha=0.10, color=colors[idx])

    labels = [name.replace("_", "\n") for name in gene_names]
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_title("Reward Weight Profiles", pad=14)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.08))

    fig.tight_layout()
    return _save_and_return(fig, output_path)


# ── Sensitivity heatmap ────────────────────────────────────────────────────


def plot_sensitivity_heatmap(
    results: Dict[str, Dict[str, float]],
    output_path: Optional[Path] = None,
    figsize: Tuple[float, float] = _FIGSIZE,
) -> plt.Figure:
    """Gene × metric sensitivity heatmap (cyan sequential colormap)."""
    gene_names = list(results.keys())
    if not gene_names:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        return _save_and_return(fig, output_path)

    metric_names = list(next(iter(results.values())).keys())
    data = np.array([[results[g].get(m, 0.0) for m in metric_names] for g in gene_names])

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        data,
        xticklabels=[m.replace("_", " ").title() for m in metric_names],
        yticklabels=[g.replace("_", " ").title() for g in gene_names],
        annot=True,
        fmt=".3f",
        cmap=sequential_cmap(),
        linewidths=0.5,
        linecolor="white",
        ax=ax,
    )
    ax.set_title("Gene Sensitivity Analysis")
    fig.tight_layout()

    return _save_and_return(fig, output_path)


# ── Compute scaling ────────────────────────────────────────────────────────


def plot_compute_scaling(
    scaling_results: Dict[str, Dict[int, List[float]]],
    output_path: Optional[Path] = None,
    figsize: Tuple[float, float] = _FIGSIZE,
) -> plt.Figure:
    """Performance vs compute budget curves for multiple methods."""
    fig, ax = plt.subplots(figsize=figsize)

    colors = get_color_cycle(len(scaling_results))

    for idx, (method, budget_data) in enumerate(scaling_results.items()):
        budgets = sorted(budget_data.keys())
        means = [np.mean(budget_data[b]) for b in budgets]
        stds = [np.std(budget_data[b], ddof=1) if len(budget_data[b]) > 1 else 0.0 for b in budgets]
        means_arr = np.array(means)
        stds_arr = np.array(stds)

        ax.plot(budgets, means, marker="o", linewidth=1.4, label=method, color=colors[idx])
        ax.fill_between(
            budgets,
            means_arr - stds_arr,
            means_arr + stds_arr,
            alpha=CONFIDENCE_ALPHA,
            color=colors[idx],
        )

    ax.set_xlabel("Compute Budget (evaluations)")
    ax.set_ylabel("Best Fitness")
    ax.set_title("Performance vs Compute Budget")
    ax.legend()
    fig.tight_layout()

    return _save_and_return(fig, output_path)


# ── Diversity curve ─────────────────────────────────────────────────────────


def plot_diversity_curve(
    generation_stats: List[Dict[str, Any]],
    output_path: Optional[Path] = None,
    figsize: Tuple[float, float] = _FIGSIZE,
) -> plt.Figure:
    """Population diversity over generations."""
    fig, ax = plt.subplots(figsize=figsize)

    diversity = population_diversity(generation_stats)
    gens = list(range(len(diversity)))

    ax.plot(gens, diversity, linewidth=1.6, color=THESIS_COLORS["green"])
    ax.fill_between(
        gens,
        0,
        diversity,
        alpha=CONFIDENCE_ALPHA,
        color=THESIS_COLORS["green"],
    )

    ax.set_xlabel("Generation")
    ax.set_ylabel("Population Diversity")
    ax.set_title("Population Diversity Over Generations")
    fig.tight_layout()

    return _save_and_return(fig, output_path)
