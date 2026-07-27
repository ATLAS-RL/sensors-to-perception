"""Regenerate thesis figure: exp3_foveation_geometry.{pdf,png}.

Rebuild of the figure included by `chapters/methodology/02-strand-b1-prescribed-foveation.tex`.
Replaces an Apr-17 baked PDF whose source script was never checked in.

Layout: two rows. Row 1: panel (a) centered over the boundary between (b)
and (c), occupying the middle half of the width. Row 2: (b) and (c)
side-by-side, each spanning half the figure width.
  (a) per-pixel sigma(d) profile for Recipe A and Recipe B, with the fovea
      interior shaded and the legend pulled below the axes.
  (b) Recipe-A foveation applied to a synthetic 63x63 frame, gaze on the agent.
  (c) Recipe-B foveation applied to the same frame.

Panel labels are reduced to "(a)/(b)/(c)" only; the load-bearing prose lives
in the LaTeX caption per writing-style.md.

Run:
    cd exp-3-foveated-vision
    uv run python scripts/make_thesis_foveation_geometry.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from atlas_commons import apply_thesis_style, custom, save_figure
from atlas_commons.plotting.palette import THESIS_COLORS
from matplotlib.patches import Circle

from exp3.environments.dummy_env import DummyEnv
from exp3.sensory.foveated_wrapper import FoveaHP, FoveatedObservationWrapper

# ---------------------------------------------------------------------------
# Recipe definitions (from runs/2026-04-17_12-30_004-phase3-reeval/).
# ---------------------------------------------------------------------------

RECIPE_A = FoveaHP(
    fovea_radius=13.58,
    base_blur=0.442,
    peripheral_blur=4.50,
    blur_falloff=0.3,
    num_blur_levels=5,
)
RECIPE_B = FoveaHP(
    fovea_radius=15.9,
    base_blur=0.13,
    peripheral_blur=5.9,
    blur_falloff=0.3,
    num_blur_levels=5,
)

COLOR_A = THESIS_COLORS["orange"]  # winner (warm) — flip to "blue" for strand-B1 canonical hue
COLOR_B = THESIS_COLORS["purple"]  # collapsed under reeval (matches original figure)

# Output target — thesis includegraphics path resolves under figures/screenshots/
# (mixed raster/vector matplotlib output that can't be reduced to a pure CSV +
# pgfplots standalone, so it's grouped with the screenshot-class figures).
THESIS_FIG_DIR = Path(__file__).resolve().parents[2] / "thesis" / "figures" / "screenshots"
OUT_STEM = THESIS_FIG_DIR / "exp3_foveation_geometry"

# Two-row layout: (a) on top, (b) and (c) below side-by-side.
# Source canvas dimensions = on-page dimensions for bare \includegraphics{...}:
# 0.75 × \textwidth ≈ 3.101 in wide, original 5.5:4.8 aspect preserved.
# Fonts come from the thesis baseline via apply_thesis_style() — no overrides.
FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN = custom(3.101, 4.8 / 5.5)


# ---------------------------------------------------------------------------
# Synthetic test frame.
# ---------------------------------------------------------------------------
#
# TODO(you): pick the test frame for panels (b)/(c). This is a real design
# choice — the visual story those panels tell depends on what blocks are
# scattered across the periphery. Three options:
#
#   1. Keep the synthetic placeholder below (deterministic, reproducible,
#      no Craftax dependency in the figure-build path). Adjust block colors
#      / positions until you like the look.
#   2. Load a real Craftax frame: import the env, reset with a fixed seed,
#      step a few times, and pull `obs` (HxWx3 uint8). Most rigorous, but
#      ties figure regeneration to a working JAX install.
#   3. Read a saved frame: dump one .npy from a training run and load it
#      here with `np.load(...)`. Compromise: reproducible without JAX.
#
# Below is option (1). Replace the body of `make_synthetic_frame()` if you
# pick (2) or (3).


def load_craftax_frame(seed: int = 7, n_warmup_steps: int = 8) -> np.ndarray:
    """Return a 63x63x3 uint8 RGB frame from a real Craftax-Classic env.

    Falls back to ``make_synthetic_frame()`` if Craftax is not importable.
    """
    try:
        from exp3.environments.craftax_wrapper import (
            CRAFTAX_AVAILABLE,
            make_craftax_env,
        )
    except ImportError:
        return make_synthetic_frame()
    if not CRAFTAX_AVAILABLE:
        return make_synthetic_frame()
    env = make_craftax_env(variant="classic", normalize_obs=False, seed=seed)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(n_warmup_steps):
        action = int(rng.integers(0, 17))
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    return np.asarray(obs, dtype=np.uint8)


def make_synthetic_frame() -> np.ndarray:
    """Return a 63x63x3 uint8 RGB frame approximating a Craftax observation.

    Centred on the agent (red 7x7 tile at the geometric centre), with a few
    coloured tiles scattered through the 9x9 grid to make peripheral blur
    visually salient.
    """
    H = W = 63
    T = 7
    frame = np.full((H, W, 3), 90, dtype=np.uint8)  # base: muted dark

    palette = {
        "grass": (60, 140, 60),
        "sand": (220, 200, 120),
        "water": (60, 110, 200),
        "stone": (140, 140, 150),
        "wood": (140, 95, 50),
        "tree": (40, 100, 50),
        "iron": (180, 180, 200),
        "coal": (40, 40, 50),
        "agent": (220, 60, 60),
    }

    # (row, col, color) — 0..8 in each axis, (4,4) is the centre tile.
    layout = [
        (4, 4, "agent"),
        (3, 4, "grass"),
        (4, 3, "grass"),
        (4, 5, "grass"),
        (5, 4, "grass"),
        (3, 3, "stone"),
        (3, 5, "wood"),
        (5, 3, "tree"),
        (5, 5, "sand"),
        (1, 1, "water"),
        (1, 7, "water"),
        (7, 1, "water"),
        (7, 7, "iron"),
        (0, 4, "tree"),
        (8, 4, "stone"),
        (4, 0, "sand"),
        (4, 8, "coal"),
        (2, 6, "wood"),
        (6, 2, "grass"),
    ]
    for r, c, name in layout:
        y0, x0 = r * T, c * T
        frame[y0 : y0 + T, x0 : x0 + T] = palette[name]
    return frame


# ---------------------------------------------------------------------------
# Foveation helpers.
# ---------------------------------------------------------------------------


def sigma_profile(distance_px: np.ndarray, hp: FoveaHP) -> np.ndarray:
    """Continuous per-pixel sigma as a function of distance from gaze centre."""
    beyond = np.maximum(0.0, distance_px - hp.fovea_radius)
    return np.minimum(hp.peripheral_blur, hp.base_blur + hp.blur_falloff * beyond)


def apply_fovea(frame: np.ndarray, hp: FoveaHP, gaze_idx: int = 40) -> np.ndarray:
    """Run the production wrapper on a single frame so visualisation == agent input."""
    env = DummyEnv(max_steps=1)
    wrapper = FoveatedObservationWrapper(env, hp=hp)
    wrapper.set_gaze(gaze_idx)
    return wrapper.observation(frame)


# ---------------------------------------------------------------------------
# Panel renderers.
# ---------------------------------------------------------------------------


def panel_sigma_profile(ax: plt.Axes) -> None:
    d = np.linspace(0, 35, 400)
    sigma_a = sigma_profile(d, RECIPE_A)
    sigma_b = sigma_profile(d, RECIPE_B)

    # Shade fovea-A interior (helps the eye find the breakpoint).
    ax.axvspan(0, RECIPE_A.fovea_radius, color=COLOR_A, alpha=0.10, zorder=0)

    label_a = (
        f"Recipe A (trial 9):\n"
        f"r={RECIPE_A.fovea_radius:.1f}, "
        f"bb={RECIPE_A.base_blur:.2f}, "
        f"pb={RECIPE_A.peripheral_blur:.1f}"
    )
    label_b = (
        f"Recipe B (trial 18):\n"
        f"r={RECIPE_B.fovea_radius:.1f}, "
        f"bb={RECIPE_B.base_blur:.2f}, "
        f"pb={RECIPE_B.peripheral_blur:.1f}"
    )
    ax.plot(d, sigma_a, color=COLOR_A, linewidth=2.0, label=label_a)
    ax.plot(d, sigma_b, color=COLOR_B, linewidth=2.0, linestyle="--", label=label_b)

    ax.set_xlim(0, 35)
    ax.set_ylim(0, max(RECIPE_A.peripheral_blur, RECIPE_B.peripheral_blur) * 1.10)
    ax.set_xlabel("Pixel distance from gaze centre")
    ax.set_ylabel(r"Gaussian blur $\sigma$")
    ax.set_title("(a) Per-pixel sigma profile")


def panel_foveated_frame(
    ax: plt.Axes,
    frame: np.ndarray,
    hp: FoveaHP,
    color: str,
    label: str,
    line_style: str = "-",
) -> None:
    foveated = apply_fovea(frame, hp, gaze_idx=40)
    ax.imshow(foveated, interpolation="nearest")

    # Fovea boundary circle, centred on tile-40 pixel centre (31.5, 31.5).
    cy = cx = 4 * 7 + 7 / 2.0  # 31.5
    circle = Circle(
        (cx, cy),
        hp.fovea_radius,
        edgecolor=color,
        facecolor="none",
        linewidth=1.6,
        linestyle=line_style,
    )
    ax.add_patch(circle)

    ax.set_title(label)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


# ---------------------------------------------------------------------------
# Entry point.
# ---------------------------------------------------------------------------


def main() -> None:
    apply_thesis_style()

    frame = load_craftax_frame(seed=7, n_warmup_steps=8)

    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.9], wspace=0.05)

    ax_a = fig.add_subplot(gs[0, 0:3])
    ax_legend = fig.add_subplot(gs[0, 3])
    ax_b = fig.add_subplot(gs[1, 0:2])
    ax_c = fig.add_subplot(gs[1, 2:4])

    panel_sigma_profile(ax_a)
    panel_foveated_frame(
        ax_b,
        frame,
        RECIPE_A,
        COLOR_A,
        "(b) Recipe A foveation\n(robust winner, +19.5pp)",
        line_style="-",
    )
    panel_foveated_frame(
        ax_c,
        frame,
        RECIPE_B,
        COLOR_B,
        "(c) Recipe B foveation\n(BO top pick; collapsed under reeval)",
        line_style="--",
    )

    ax_legend.axis("off")
    handles, labels = ax_a.get_legend_handles_labels()
    ax_legend.legend(
        handles,
        labels,
        loc="center",
        frameon=True,
        handlelength=2.0,
        borderpad=0.5,
        labelspacing=0.6,
    )

    out = save_figure(fig, OUT_STEM)
    print(f"wrote {out}")
    print(f"wrote {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
