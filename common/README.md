# atlas-commons

Shared utilities for the [ATLAS-RL](https://github.com/ATLAS-RL) thesis project.
Currently only ships a plotting submodule; expand as cross-experiment helpers
emerge.

## Install

In each consumer repo's `pyproject.toml`:

```toml
dependencies = [
    "atlas-commons @ git+https://github.com/ATLAS-RL/atlas-commons.git@v0.1.0",
]
```

Then `uv sync` (or `pip install -e .`) inside the consumer's venv.

## Plotting

```python
from atlas_commons import (
    apply_thesis_style,
    THESIS_COLORS, LINE_CYCLE, STRAND_COLORS,
    get_color_cycle,
    column, wide,
    save_figure,
)
import matplotlib.pyplot as plt

apply_thesis_style()

fig, ax = plt.subplots(figsize=column(0.62))
ax.plot(xs, ys, color=THESIS_COLORS["blue"], label="series")
ax.set(xlabel="x", ylabel="y")
ax.legend()
save_figure(fig, "out/plot")     # writes plot.pdf and plot.png
```

### What's in the box

| Symbol | What |
| --- | --- |
| `apply_thesis_style()` | Set rcParams (Times serif, 9 pt body / 8 pt ticks, grey grid, embedded TrueType). Idempotent. |
| `THESIS_COLORS` | Paul Tol categorical palette (blue/red/green/yellow/purple/cyan/grey/orange) — matches `project/resources/color-palette.md` and `thesis/preamble/colors.tex`. |
| `LINE_CYCLE` | Default 6-color cycle (also installed as the matplotlib prop_cycle by `apply_thesis_style()`). |
| `STRAND_COLORS` | Thesis strand identity (A=red reward, B1=blue prescribed-foveation, B2=cyan emergent / frequency, B3=green sensory, C=purple coevolution, T=grey methodological thread). |
| `SEQUENTIAL_CYAN`, `DIVERGING` | Heatmap / fitness-delta colormaps. |
| `get_color_cycle(n)` | n colors from `LINE_CYCLE`, repeating if n > 6. |
| `column(h_ratio)` | `(4.2, 4.2 * h_ratio)` — figsize for `width=\textwidth` inclusion in the thesis. |
| `wide(h_ratio)` | `(6.0, 6.0 * h_ratio)` — landscape / multipanel figures. |
| `save_figure(fig, path)` | Save `path.pdf` (vector, embedded TrueType) and `path.png` (raster). |

### Why these defaults

The thesis textwidth is 105 mm ≈ 4.134 in. Authoring at 4.2 in means
`\includegraphics[width=\textwidth]{...}` produces a ~98 % scale and tick-label
font sizes survive nearly verbatim. Author at 6.0 in only when you genuinely
need the extra horizontal real estate for a panel grid — the figure will
downscale ~70 % in the thesis, so its tick labels render smaller.

## Versioning

Pin a tag in each consumer (`@v0.1.0`), not `main`. Bump the tag whenever the
palette or rcParams change, then re-`uv sync` the consumers and regenerate
figures.
