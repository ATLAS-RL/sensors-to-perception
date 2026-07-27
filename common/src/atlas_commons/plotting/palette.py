"""Canonical Paul Tol categorical palette for the atlas-rl thesis project.

Mirrors `project/resources/color-palette.md` and `thesis/preamble/colors.tex`.
Hex values defined here are authoritative — change here, bump the package
version, then update the LaTeX mirror to match.
"""

from __future__ import annotations

THESIS_COLORS: dict[str, str] = {
    "blue": "#4477aa",  # series 1 / DQN agent / Strand B1
    "red": "#ee6677",  # series 2 / death penalty / Strand A
    "green": "#228833",  # series 3 / skill completion
    "yellow": "#ccbb44",  # series 4 / exploration
    "purple": "#aa3377",  # series 5 / GA / Strand C
    "cyan": "#66ccee",  # series 6 / curiosity / Strand B2
    "grey": "#bbbbbb",  # baseline / reference
    "orange": "#ee8866",  # action entropy / secondary
}

LINE_CYCLE: list[str] = [
    THESIS_COLORS[k] for k in ("blue", "red", "green", "yellow", "purple", "cyan")
]

STRAND_COLORS: dict[str, str] = {
    # Mirrors thesis/theme.md §4.2 (Layer-2 strand tokens). The visual distance
    # between strands reflects conceptual distance: B1/B2 adjacent (foveation),
    # A vs B4 maximally separated (red vs purple, unrelated axes), C between
    # the two (orange, an interaction). Thread T is a warm neutral (yellow).
    "A": THESIS_COLORS["red"],  # reward design
    "B1": THESIS_COLORS["blue"],  # prescribed foveation
    "B2": THESIS_COLORS["cyan"],  # emergent foveation
    "B3": THESIS_COLORS["green"],  # pixel-domain sensory curricula
    "B4": THESIS_COLORS["purple"],  # cortical frequency scaffolding
    "C": THESIS_COLORS["orange"],  # reward × sensory coevolution
    "T": THESIS_COLORS["yellow"],  # winner's-curse reeval protocol
}

SEQUENTIAL_CYAN: list[str] = ["#e0f7fa", "#80deea", "#26c6da", "#0097a7", "#00575b"]
DIVERGING: list[str] = ["#d73027", "#fc8d59", "#ffffbf", "#91cf60", "#1a9850"]

REFERENCE_LINE = "#9ca3af"
KEY_POINT = "#f43f5e"
CONFIDENCE_FILL = THESIS_COLORS["cyan"]
CONFIDENCE_ALPHA = 0.20


def get_color_cycle(n: int) -> list[str]:
    """Return n colors from LINE_CYCLE, repeating if n > 6."""
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    return [LINE_CYCLE[i % len(LINE_CYCLE)] for i in range(n)]


def sequential_cmap(name: str = "thesis_cyan"):
    """Build a matplotlib LinearSegmentedColormap from SEQUENTIAL_CYAN.

    Use for heatmaps, fitness landscapes, training-progress visualizations.
    """
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(name, SEQUENTIAL_CYAN)


def diverging_cmap(name: str = "thesis_diverging"):
    """Build a matplotlib LinearSegmentedColormap from DIVERGING."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(name, DIVERGING)
