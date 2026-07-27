"""Server-side SVG sparkline helpers.

No JS, no CDN — every chart is a single ``<svg>`` returned as part of the
HTMX-over-the-wire HTML. Thin enough to inline in templates as needed.
"""

from __future__ import annotations

import html as _html
from typing import Sequence

# Default styling. Templates can override via the ``stroke`` keyword.
_DEFAULT_STROKE = "currentColor"
_DEFAULT_STROKE_WIDTH = 1.5


def render_sparkline(
    values: Sequence[float | None],
    *,
    width: int = 600,
    height: int = 80,
    stroke: str = _DEFAULT_STROKE,
    stroke_width: float = _DEFAULT_STROKE_WIDTH,
    label: str | None = None,
) -> str:
    """Return one ``<svg>`` element tracing ``values`` as a polyline.

    ``None`` entries are dropped silently — gaps in the data series
    collapse to a continuous line. The y-axis auto-scales to the
    min/max of present values; a single-value series renders as a
    horizontal line at the centre of the SVG.

    ``label``, if provided, is rendered as ``<title>`` for hover tooltips
    and as the SVG's ``aria-label`` for screen readers.
    """
    valid = [(i, v) for i, v in enumerate(values) if v is not None]
    if not valid:
        return _empty_svg(width, height, label)
    xs = [pair[0] for pair in valid]
    vs = [pair[1] for pair in valid]
    vmin, vmax = min(vs), max(vs)
    vrange = vmax - vmin
    n = len(values)
    pts: list[str] = []
    for i, v in valid:
        x = (i / max(n - 1, 1)) * width
        if vrange == 0:
            y = height / 2
        else:
            y = height - ((v - vmin) / vrange) * height
        pts.append(f"{x:.1f},{y:.1f}")
    polyline = (
        f'<polyline fill="none" stroke="{_attr(stroke)}" '
        f'stroke-width="{stroke_width}" points="{" ".join(pts)}"/>'
    )
    aria = f' aria-label="{_attr(label)}"' if label else ""
    title_el = f"<title>{_html.escape(label)}</title>" if label else ""
    del xs  # silence unused warning if any
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}"'
        f' preserveAspectRatio="none"{aria}>{title_el}{polyline}</svg>'
    )


def _empty_svg(width: int, height: int, label: str | None) -> str:
    aria = f' aria-label="{_attr(label)} (no data)"' if label else ""
    return f'<svg width="{width}" height="{height}"{aria}></svg>'


def _attr(value: str | None) -> str:
    """HTML-attribute-escape ``value`` (None → empty string)."""
    return _html.escape(value or "", quote=True)
