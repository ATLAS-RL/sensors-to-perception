"""Plotting style and palette for the atlas-rl thesis project."""

from .figsize import TEXTWIDTH_IN, WIDE_IN, column, custom, wide
from .palette import (
    CONFIDENCE_ALPHA,
    CONFIDENCE_FILL,
    DIVERGING,
    KEY_POINT,
    LINE_CYCLE,
    REFERENCE_LINE,
    SEQUENTIAL_CYAN,
    STRAND_COLORS,
    THESIS_COLORS,
    diverging_cmap,
    get_color_cycle,
    sequential_cmap,
)
from .savefig import save_figure
from .style import THESIS_RCPARAMS, apply_thesis_style

__all__ = [
    "apply_thesis_style",
    "THESIS_RCPARAMS",
    "THESIS_COLORS",
    "LINE_CYCLE",
    "STRAND_COLORS",
    "SEQUENTIAL_CYAN",
    "DIVERGING",
    "REFERENCE_LINE",
    "KEY_POINT",
    "CONFIDENCE_FILL",
    "CONFIDENCE_ALPHA",
    "get_color_cycle",
    "sequential_cmap",
    "diverging_cmap",
    "column",
    "wide",
    "custom",
    "TEXTWIDTH_IN",
    "WIDE_IN",
    "save_figure",
]
