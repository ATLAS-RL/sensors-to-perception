"""Save-figure helper that emits both PDF (vector, embedded fonts) and PNG.

The PDF is what the thesis includes; the PNG is for quick previews and
auxiliary docs (run.md, defense-prep notes, etc.).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def save_figure(
    fig,
    path: str | Path,
    *,
    also_png: bool = True,
    close: bool = True,
) -> Path:
    """Save `fig` as `path.pdf` (and optionally `path.png`).

    Any extension on `path` is ignored; this function always writes `.pdf` and
    optionally `.png`. DPI / bbox come from rcParams — call `apply_thesis_style()`
    first.

    Parameters
    ----------
    fig
        A matplotlib Figure.
    path
        Output path without extension (or with one — it will be replaced).
    also_png
        If True (default), additionally write a PNG at the same DPI for previews.
    close
        If True (default), close the figure after saving to free memory.

    Returns
    -------
    Path
        The PDF path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = path.with_suffix(".pdf")
    fig.savefig(pdf_path)
    if also_png:
        fig.savefig(path.with_suffix(".png"))
    if close:
        plt.close(fig)
    return pdf_path
