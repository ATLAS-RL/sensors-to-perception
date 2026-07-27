"""Figure-size helpers calibrated to thesis geometry.

The thesis uses the `uomthesis` LaTeX class with `\\textwidth` ≈ 105 mm = 4.134 in.
We author single-column figures at 4.2 in (~1.6 % wider than \\textwidth, giving
LaTeX a touch of slack) so `\\includegraphics[width=\\textwidth]{...}` produces
a near-identity scale. Tick label sizes set in matplotlib survive into the
final PDF nearly verbatim.

Use `wide()` only for landscape / multi-panel figures that genuinely need the
extra horizontal real estate. Wide figures will be downscaled to ~70 % when
included at \\textwidth, so their tick labels render smaller.
"""

from __future__ import annotations

TEXTWIDTH_IN: float = 4.2  # ≈ \textwidth (4.134 in) + 1.6% slack
WIDE_IN: float = 6.0


def column(h_ratio: float = 0.62) -> tuple[float, float]:
    """Single-column figure (default aspect ≈ golden ratio inverse).

    Parameters
    ----------
    h_ratio
        height / width. 0.62 ≈ 1/φ; use ~0.5 for short-and-wide curves,
        ~0.8 for taller figures.
    """
    return (TEXTWIDTH_IN, TEXTWIDTH_IN * h_ratio)


def wide(h_ratio: float = 0.45) -> tuple[float, float]:
    """Wide / landscape figure for multi-panel layouts.

    Will be downscaled by LaTeX to fit \\textwidth — tick labels and legends
    render at ~70 % of their authored point size.
    """
    return (WIDE_IN, WIDE_IN * h_ratio)


def custom(width_in: float, h_ratio: float) -> tuple[float, float]:
    """Arbitrary width × (width × h_ratio). Use sparingly — prefer column/wide."""
    return (width_in, width_in * h_ratio)
