"""Publication-quality visualization functions.

All plots use the canonical atlas-commons thesis style.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
from atlas_commons import (  # noqa: E402
    CONFIDENCE_ALPHA,
    THESIS_COLORS,
    apply_thesis_style,
    column,
    diverging_cmap,
    get_color_cycle,
    save_figure,
)

apply_thesis_style()

_FIGSIZE = column(0.62)


def plot_bar_comparison(
    results: List[Dict],
    metric: str = "eval_success_mean",
    std_key: str = "eval_success_std",
    output_path: Optional[str] = None,
    title: str = "Condition Comparison",
    ylabel: str = "Success Rate",
    figsize: tuple = _FIGSIZE,
) -> plt.Figure:
    """Bar chart comparing conditions with error bars."""
    fig, ax = plt.subplots(figsize=figsize)

    names = [r["condition"] for r in results]
    values = [r[metric] for r in results]
    errors = [r.get(std_key, 0.0) for r in results]

    colors = get_color_cycle(len(names))
    ax.bar(
        range(len(names)),
        values,
        yerr=errors,
        capsize=2.5,
        color=colors,
        edgecolor=THESIS_COLORS["grey"],
        linewidth=0.5,
    )

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    fig.tight_layout()

    if output_path:
        save_figure(fig, Path(output_path).with_suffix(""), close=False)

    return fig


def plot_learning_curves(
    condition_curves: Dict[str, tuple],
    output_path: Optional[str] = None,
    title: str = "Learning Curves",
    ylabel: str = "Success Rate",
    figsize: tuple = _FIGSIZE,
) -> plt.Figure:
    """Learning curves with optional shaded CI regions."""
    fig, ax = plt.subplots(figsize=figsize)

    colors = get_color_cycle(len(condition_curves))

    for (name, curve_data), color in zip(condition_curves.items(), colors):
        timesteps = curve_data[0]
        means = curve_data[1]
        ax.plot(timesteps, means, label=name, color=color, linewidth=1.4)

        if len(curve_data) >= 4:
            lower, upper = curve_data[2], curve_data[3]
            ax.fill_between(timesteps, lower, upper, alpha=CONFIDENCE_ALPHA, color=color)

    ax.set_xlabel("Training Timesteps")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best")

    fig.tight_layout()

    if output_path:
        save_figure(fig, Path(output_path).with_suffix(""), close=False)

    return fig


def plot_swarm(
    results: List[Dict],
    metric_key: str = "eval_success_rate",
    output_path: Optional[str] = None,
    title: str = "Per-Seed Results",
    ylabel: str = "Success Rate",
    figsize: tuple = _FIGSIZE,
) -> plt.Figure:
    """Strip plot showing individual seed results."""
    fig, ax = plt.subplots(figsize=figsize)

    all_data: List[float] = []
    all_conditions: List[str] = []

    for r in results:
        name = r["condition"]
        for sr in r.get("seed_results", []):
            all_data.append(sr.get(metric_key, 0.0))
            all_conditions.append(name)

    if all_data:
        import pandas as pd

        df = pd.DataFrame({"Condition": all_conditions, ylabel: all_data})
        # Use a categorical palette indexed off the unique conditions.
        unique_conds = list(dict.fromkeys(all_conditions))
        palette = dict(zip(unique_conds, get_color_cycle(len(unique_conds))))
        sns.stripplot(
            data=df,
            x="Condition",
            y=ylabel,
            ax=ax,
            jitter=True,
            alpha=0.7,
            size=5,
            palette=palette,
            hue="Condition",
            legend=False,
        )

    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_title(title)

    fig.tight_layout()

    if output_path:
        save_figure(fig, Path(output_path).with_suffix(""), close=False)

    return fig


def plot_schedule_visualization(
    schedule: Any,
    output_path: Optional[str] = None,
    title: str = "Sensory Schedule",
    figsize: tuple = _FIGSIZE,
) -> plt.Figure:
    """Plot fidelity vs training progress for each sensory dimension."""
    fig, ax = plt.subplots(figsize=figsize)

    progress = np.linspace(0, 1, 200)
    dims = {"Blur (sigma)": [], "Resolution": [], "FOV": [], "Color (alpha)": []}

    for p in progress:
        f = schedule.get_fidelity(p)
        dims["Blur (sigma)"].append(f["blur_sigma"])
        dims["Resolution"].append(f["resolution"])
        dims["FOV"].append(f["fov_pct"])
        dims["Color (alpha)"].append(f["color_alpha"])

    colors = get_color_cycle(len(dims))
    for (name, values), color in zip(dims.items(), colors):
        ax.plot(progress, values, label=name, color=color, linewidth=1.4)

    ax.set_xlabel("Training Progress")
    ax.set_ylabel("Fidelity Value")
    ax.set_title(title)
    ax.legend(loc="best")

    fig.tight_layout()

    if output_path:
        save_figure(fig, Path(output_path).with_suffix(""), close=False)

    return fig


def plot_heatmap(
    matrix: np.ndarray,
    row_labels: List[str],
    col_labels: List[str],
    output_path: Optional[str] = None,
    title: str = "Heatmap",
    cmap: Optional[Any] = None,
    fmt: str = ".2f",
    figsize: tuple = _FIGSIZE,
) -> plt.Figure:
    """Heatmap for ablation/sensitivity results.

    `cmap` defaults to the diverging atlas-commons colormap (red→white→green).
    Pass `sequential_cmap()` (cyan family) for non-diverging data.
    """
    fig, ax = plt.subplots(figsize=figsize)

    sns.heatmap(
        matrix,
        annot=True,
        fmt=fmt,
        cmap=cmap if cmap is not None else diverging_cmap(),
        xticklabels=col_labels,
        yticklabels=row_labels,
        ax=ax,
        linewidths=0.5,
        linecolor="white",
    )

    ax.set_title(title)
    fig.tight_layout()

    if output_path:
        save_figure(fig, Path(output_path).with_suffix(""), close=False)

    return fig
