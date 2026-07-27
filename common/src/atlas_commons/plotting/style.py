"""Canonical matplotlib rcParams for the atlas-rl thesis project.

Calibrated for figures authored at 4.2 in wide and included at `\\textwidth`
in a 12 pt UoM thesis (Times Roman serif). Tick labels at 8 pt render at
roughly 7.8 pt next to 12 pt body — readable but not overpowering.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from cycler import cycler

from .palette import LINE_CYCLE

THESIS_RCPARAMS: dict = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.titlesize": 11,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#0f172a",
    "axes.titlecolor": "#0f172a",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "axes.grid": True,
    "axes.grid.which": "major",
    "axes.axisbelow": True,
    "lines.linewidth": 1.4,
    "lines.markersize": 4,
    "legend.frameon": True,
    "legend.framealpha": 0.85,
    "legend.edgecolor": "#cbd5e1",
    "legend.facecolor": "white",
    "legend.borderpad": 0.4,
    "legend.borderaxespad": 0.5,
    "axes.prop_cycle": cycler(color=LINE_CYCLE),
    "figure.dpi": 150,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,  # TrueType embedding (required: thesis embeds fonts)
    "ps.fonttype": 42,
}


def apply_thesis_style() -> None:
    """Apply the canonical thesis matplotlib style. Idempotent.

    Call once at the top of any plot-generating script (or once at module
    import time inside a plotting helper module).
    """
    plt.rcParams.update(THESIS_RCPARAMS)
