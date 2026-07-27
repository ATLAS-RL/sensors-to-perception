"""
Experimental condition definitions.

Each function returns a tuple of (SensorySchedule, progress_mode) where
progress_mode is one of:
  - "fixed_1.0": progress is always 1.0 (no degradation)
  - "fixed_0.0": progress is always 0.0 (maximum degradation)
  - "linear": progress = global_step / total_timesteps
  - "inverse": progress = 1.0 - global_step / total_timesteps
"""

from typing import Tuple

from .schedule import SensorySchedule

# Type alias for condition return type
Condition = Tuple[SensorySchedule, str]


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


def full_perception() -> Condition:
    """No degradation at all. Baseline condition."""
    return (
        SensorySchedule(
            blur_start_sigma=0.0,
            blur_end_sigma=0.0,
            blur_midpoint=0.5,
            resolution_start=63.0,
            resolution_end=63.0,
            resolution_midpoint=0.5,
            fov_start=1.0,
            fov_end=1.0,
            fov_midpoint=0.5,
            color_start_alpha=1.0,
            color_end_alpha=1.0,
            color_midpoint=0.5,
            sigmoid_k=10.0,
        ),
        "fixed_1.0",
    )


def fixed_mild() -> Condition:
    """Constant 50% fidelity throughout training."""
    return (
        SensorySchedule(
            blur_start_sigma=1.0,
            blur_end_sigma=1.0,
            blur_midpoint=0.5,
            resolution_start=55.0,
            resolution_end=55.0,
            resolution_midpoint=0.5,
            fov_start=0.85,
            fov_end=0.85,
            fov_midpoint=0.5,
            color_start_alpha=0.75,
            color_end_alpha=0.75,
            color_midpoint=0.5,
            sigmoid_k=10.0,
        ),
        "fixed_0.0",
    )


def fixed_heavy() -> Condition:
    """Constant 25% fidelity throughout training."""
    return (
        SensorySchedule(
            blur_start_sigma=3.0,
            blur_end_sigma=3.0,
            blur_midpoint=0.5,
            resolution_start=40.0,
            resolution_end=40.0,
            resolution_midpoint=0.5,
            fov_start=0.6,
            fov_end=0.6,
            fov_midpoint=0.5,
            color_start_alpha=0.3,
            color_end_alpha=0.3,
            color_midpoint=0.5,
            sigmoid_k=10.0,
        ),
        "fixed_0.0",
    )


def linear_development() -> Condition:
    """All 4 dimensions improve linearly from degraded to full, clear by 50%."""
    return (
        SensorySchedule(
            blur_start_sigma=2.0,
            blur_end_sigma=0.0,
            blur_midpoint=0.25,
            resolution_start=48.0,
            resolution_end=63.0,
            resolution_midpoint=0.25,
            fov_start=0.7,
            fov_end=1.0,
            fov_midpoint=0.25,
            color_start_alpha=0.5,
            color_end_alpha=1.0,
            color_midpoint=0.25,
            sigmoid_k=10.0,
        ),
        "linear",
    )


def inverse_development() -> Condition:
    """Anti-curriculum: start full, progressively degrade."""
    return (
        SensorySchedule(
            blur_start_sigma=0.0,
            blur_end_sigma=2.0,
            blur_midpoint=0.5,
            resolution_start=63.0,
            resolution_end=48.0,
            resolution_midpoint=0.5,
            fov_start=1.0,
            fov_end=0.7,
            fov_midpoint=0.5,
            color_start_alpha=1.0,
            color_end_alpha=0.5,
            color_midpoint=0.5,
            sigmoid_k=10.0,
        ),
        "linear",
    )


# ---------------------------------------------------------------------------
# Timing variants (Exp 1 & Exp 4)
# ---------------------------------------------------------------------------


def early_clearing(clear_by: float = 0.20) -> Condition:
    """Bio-inspired ordering, all dimensions clear by given fraction.

    Args:
        clear_by: Fraction of training by which all degradation clears.
    """
    # Bio-inspired midpoints: FOV first, then resolution, blur, color last
    scale = clear_by
    return (
        SensorySchedule(
            blur_start_sigma=2.0,
            blur_end_sigma=0.0,
            blur_midpoint=scale * 0.65,
            resolution_start=48.0,
            resolution_end=63.0,
            resolution_midpoint=scale * 0.45,
            fov_start=0.7,
            fov_end=1.0,
            fov_midpoint=scale * 0.25,
            color_start_alpha=0.5,
            color_end_alpha=1.0,
            color_midpoint=scale * 0.85,
            sigmoid_k=15.0,
        ),
        "linear",
    )


def mid_clearing(clear_by: float = 0.50) -> Condition:
    """Same as early_clearing but clear by 50%."""
    return early_clearing(clear_by=clear_by)


def late_clearing(clear_by: float = 0.80) -> Condition:
    """Same as early_clearing but clear by 80%."""
    return early_clearing(clear_by=clear_by)


# ---------------------------------------------------------------------------
# Single-dimension ablation (Exp 2)
# ---------------------------------------------------------------------------


def blur_only(clear_by: float = 0.20) -> Condition:
    """Only blur develops; other dimensions at full fidelity."""
    return (
        SensorySchedule(
            blur_start_sigma=2.0,
            blur_end_sigma=0.0,
            blur_midpoint=clear_by * 0.5,
            resolution_start=63.0,
            resolution_end=63.0,
            resolution_midpoint=0.5,
            fov_start=1.0,
            fov_end=1.0,
            fov_midpoint=0.5,
            color_start_alpha=1.0,
            color_end_alpha=1.0,
            color_midpoint=0.5,
            sigmoid_k=12.0,
        ),
        "linear",
    )


def resolution_only(clear_by: float = 0.20) -> Condition:
    """Only resolution develops; other dimensions at full fidelity."""
    return (
        SensorySchedule(
            blur_start_sigma=0.0,
            blur_end_sigma=0.0,
            blur_midpoint=0.5,
            resolution_start=48.0,
            resolution_end=63.0,
            resolution_midpoint=clear_by * 0.5,
            fov_start=1.0,
            fov_end=1.0,
            fov_midpoint=0.5,
            color_start_alpha=1.0,
            color_end_alpha=1.0,
            color_midpoint=0.5,
            sigmoid_k=12.0,
        ),
        "linear",
    )


def fov_only(clear_by: float = 0.20) -> Condition:
    """Only FOV develops; other dimensions at full fidelity."""
    return (
        SensorySchedule(
            blur_start_sigma=0.0,
            blur_end_sigma=0.0,
            blur_midpoint=0.5,
            resolution_start=63.0,
            resolution_end=63.0,
            resolution_midpoint=0.5,
            fov_start=0.7,
            fov_end=1.0,
            fov_midpoint=clear_by * 0.5,
            color_start_alpha=1.0,
            color_end_alpha=1.0,
            color_midpoint=0.5,
            sigmoid_k=12.0,
        ),
        "linear",
    )


def color_only(clear_by: float = 0.20) -> Condition:
    """Only color develops; other dimensions at full fidelity."""
    return (
        SensorySchedule(
            blur_start_sigma=0.0,
            blur_end_sigma=0.0,
            blur_midpoint=0.5,
            resolution_start=63.0,
            resolution_end=63.0,
            resolution_midpoint=0.5,
            fov_start=1.0,
            fov_end=1.0,
            fov_midpoint=0.5,
            color_start_alpha=0.5,
            color_end_alpha=1.0,
            color_midpoint=clear_by * 0.5,
            sigmoid_k=12.0,
        ),
        "linear",
    )


# ---------------------------------------------------------------------------
# Ordering variants (Exp 3)
# ---------------------------------------------------------------------------


def bio_order() -> Condition:
    """Bio-inspired ordering: FOV -> Resolution -> Blur -> Color.

    Midpoints spread across [0.08, 0.30], all clear by ~40%.
    """
    return (
        SensorySchedule(
            blur_start_sigma=2.0,
            blur_end_sigma=0.0,
            blur_midpoint=0.22,
            resolution_start=48.0,
            resolution_end=63.0,
            resolution_midpoint=0.15,
            fov_start=0.7,
            fov_end=1.0,
            fov_midpoint=0.08,
            color_start_alpha=0.5,
            color_end_alpha=1.0,
            color_midpoint=0.30,
            sigmoid_k=10.0,
        ),
        "linear",
    )


def anti_bio_order() -> Condition:
    """Reverse bio ordering: Color -> Blur -> Resolution -> FOV."""
    return (
        SensorySchedule(
            blur_start_sigma=2.0,
            blur_end_sigma=0.0,
            blur_midpoint=0.15,
            resolution_start=48.0,
            resolution_end=63.0,
            resolution_midpoint=0.22,
            fov_start=0.7,
            fov_end=1.0,
            fov_midpoint=0.30,
            color_start_alpha=0.5,
            color_end_alpha=1.0,
            color_midpoint=0.08,
            sigmoid_k=10.0,
        ),
        "linear",
    )


def simultaneous() -> Condition:
    """All dimensions develop at the same rate (same midpoint)."""
    return (
        SensorySchedule(
            blur_start_sigma=2.0,
            blur_end_sigma=0.0,
            blur_midpoint=0.15,
            resolution_start=48.0,
            resolution_end=63.0,
            resolution_midpoint=0.15,
            fov_start=0.7,
            fov_end=1.0,
            fov_midpoint=0.15,
            color_start_alpha=0.5,
            color_end_alpha=1.0,
            color_midpoint=0.15,
            sigmoid_k=10.0,
        ),
        "linear",
    )


def blur_first() -> Condition:
    """Blur develops first, then FOV, Color, Resolution."""
    return (
        SensorySchedule(
            blur_start_sigma=2.0,
            blur_end_sigma=0.0,
            blur_midpoint=0.08,
            resolution_start=48.0,
            resolution_end=63.0,
            resolution_midpoint=0.30,
            fov_start=0.7,
            fov_end=1.0,
            fov_midpoint=0.15,
            color_start_alpha=0.5,
            color_end_alpha=1.0,
            color_midpoint=0.22,
            sigmoid_k=10.0,
        ),
        "linear",
    )


def random_order(seed: int = 42) -> Condition:
    """Randomly permute the four midpoints {0.08, 0.15, 0.22, 0.30}."""
    import numpy as np

    rng = np.random.default_rng(seed)
    midpoints = [0.08, 0.15, 0.22, 0.30]
    rng.shuffle(midpoints)

    return (
        SensorySchedule(
            blur_start_sigma=2.0,
            blur_end_sigma=0.0,
            blur_midpoint=midpoints[0],
            resolution_start=48.0,
            resolution_end=63.0,
            resolution_midpoint=midpoints[1],
            fov_start=0.7,
            fov_end=1.0,
            fov_midpoint=midpoints[2],
            color_start_alpha=0.5,
            color_end_alpha=1.0,
            color_midpoint=midpoints[3],
            sigmoid_k=10.0,
        ),
        "linear",
    )


# ---------------------------------------------------------------------------
# Intensity variants (Exp 7)
# ---------------------------------------------------------------------------


def minimal_degradation() -> Condition:
    """~85% initial fidelity (very mild degradation). Early clearing."""
    return (
        SensorySchedule(
            blur_start_sigma=0.5,
            blur_end_sigma=0.0,
            blur_midpoint=0.10,
            resolution_start=60.0,
            resolution_end=63.0,
            resolution_midpoint=0.10,
            fov_start=0.95,
            fov_end=1.0,
            fov_midpoint=0.10,
            color_start_alpha=0.9,
            color_end_alpha=1.0,
            color_midpoint=0.10,
            sigmoid_k=15.0,
        ),
        "linear",
    )


def mild_degradation() -> Condition:
    """~65% initial fidelity. Early clearing."""
    return (
        SensorySchedule(
            blur_start_sigma=1.5,
            blur_end_sigma=0.0,
            blur_midpoint=0.10,
            resolution_start=55.0,
            resolution_end=63.0,
            resolution_midpoint=0.10,
            fov_start=0.85,
            fov_end=1.0,
            fov_midpoint=0.10,
            color_start_alpha=0.7,
            color_end_alpha=1.0,
            color_midpoint=0.10,
            sigmoid_k=15.0,
        ),
        "linear",
    )


def moderate_degradation() -> Condition:
    """~50% initial fidelity. Early clearing."""
    return (
        SensorySchedule(
            blur_start_sigma=2.0,
            blur_end_sigma=0.0,
            blur_midpoint=0.10,
            resolution_start=48.0,
            resolution_end=63.0,
            resolution_midpoint=0.10,
            fov_start=0.7,
            fov_end=1.0,
            fov_midpoint=0.10,
            color_start_alpha=0.5,
            color_end_alpha=1.0,
            color_midpoint=0.10,
            sigmoid_k=15.0,
        ),
        "linear",
    )


def heavy_degradation() -> Condition:
    """~30% initial fidelity. Early clearing."""
    return (
        SensorySchedule(
            blur_start_sigma=4.0,
            blur_end_sigma=0.0,
            blur_midpoint=0.10,
            resolution_start=35.0,
            resolution_end=63.0,
            resolution_midpoint=0.10,
            fov_start=0.5,
            fov_end=1.0,
            fov_midpoint=0.10,
            color_start_alpha=0.3,
            color_end_alpha=1.0,
            color_midpoint=0.10,
            sigmoid_k=15.0,
        ),
        "linear",
    )


def severe_degradation() -> Condition:
    """~15% initial fidelity. Early clearing."""
    return (
        SensorySchedule(
            blur_start_sigma=6.0,
            blur_end_sigma=0.0,
            blur_midpoint=0.10,
            resolution_start=24.0,
            resolution_end=63.0,
            resolution_midpoint=0.10,
            fov_start=0.35,
            fov_end=1.0,
            fov_midpoint=0.10,
            color_start_alpha=0.15,
            color_end_alpha=1.0,
            color_midpoint=0.10,
            sigmoid_k=15.0,
        ),
        "linear",
    )


# ---------------------------------------------------------------------------
# Configurable intensity + bio-inspired ordering (PLAN2 diagnostics)
# ---------------------------------------------------------------------------


def step_function_clearing(clear_by: float) -> Condition:
    """Instant switch from degraded to full perception at clearing point.

    Uses sigmoid_k=100 for near-step-function behavior. All dimensions
    switch simultaneously at clear_by * 0.5.
    """
    mid = clear_by * 0.5
    return (
        SensorySchedule(
            blur_start_sigma=2.0,
            blur_end_sigma=0.0,
            blur_midpoint=mid,
            resolution_start=48.0,
            resolution_end=63.0,
            resolution_midpoint=mid,
            fov_start=0.7,
            fov_end=1.0,
            fov_midpoint=mid,
            color_start_alpha=0.5,
            color_end_alpha=1.0,
            color_midpoint=mid,
            sigmoid_k=100.0,
        ),
        "linear",
    )


def steep_clearing(clear_by: float) -> Condition:
    """Sharper sigmoid transition (k=25) with bio-inspired ordering.

    Same staggered midpoints as early_clearing() but steeper transitions.
    """
    scale = clear_by
    return (
        SensorySchedule(
            blur_start_sigma=2.0,
            blur_end_sigma=0.0,
            blur_midpoint=scale * 0.65,
            resolution_start=48.0,
            resolution_end=63.0,
            resolution_midpoint=scale * 0.45,
            fov_start=0.7,
            fov_end=1.0,
            fov_midpoint=scale * 0.25,
            color_start_alpha=0.5,
            color_end_alpha=1.0,
            color_midpoint=scale * 0.85,
            sigmoid_k=25.0,
        ),
        "linear",
    )


def epsilon_aligned_clearing() -> Condition:
    """Clear by step 10000 — aligned with epsilon decay floor.

    Uses early_clearing(0.10) so last dimension clears around step 8500
    and all are fully clear by step ~10000 at 100k total timesteps.
    """
    return early_clearing(0.10)


def clearing_with_intensity(clear_by: float, intensity: str = "standard") -> Condition:
    """Bio-inspired clearing with configurable degradation intensity.

    Combines the staggered midpoint ordering from early_clearing()
    (FOV -> Resolution -> Blur -> Color) with intensity levels from
    the existing degradation functions.

    Args:
        clear_by: Fraction of training by which all degradation clears.
        intensity: One of "minimal" (~85%), "mild" (~65%),
                   "standard" (~50%), "heavy" (~30%), or
                   "severe" (~15%) initial fidelity.
    """
    params = {
        "minimal": (0.5, 60.0, 0.95, 0.9),  # ~85% fidelity
        "mild": (1.5, 55.0, 0.85, 0.7),  # ~65% fidelity
        "standard": (2.0, 48.0, 0.7, 0.5),  # ~50% fidelity
        "heavy": (4.0, 35.0, 0.5, 0.3),  # ~30% fidelity
        "severe": (6.0, 24.0, 0.35, 0.15),  # ~15% fidelity
    }
    blur_s, res_s, fov_s, color_s = params[intensity]
    scale = clear_by
    return (
        SensorySchedule(
            blur_start_sigma=blur_s,
            blur_end_sigma=0.0,
            blur_midpoint=scale * 0.65,
            resolution_start=res_s,
            resolution_end=63.0,
            resolution_midpoint=scale * 0.45,
            fov_start=fov_s,
            fov_end=1.0,
            fov_midpoint=scale * 0.25,
            color_start_alpha=color_s,
            color_end_alpha=1.0,
            color_midpoint=scale * 0.85,
            sigmoid_k=15.0,
        ),
        "linear",
    )


def absolute_clearing(
    clearing_step: int, total_timesteps: int, intensity: str = "standard"
) -> Condition:
    """Bio-inspired clearing at a fixed absolute step count.

    Converts an absolute clearing step to a fraction of total_timesteps,
    ensuring clearing happens at the same training step regardless of
    total training length. This fixes the issue where relative clearing
    fractions interact badly with fixed-length epsilon decay.

    Args:
        clearing_step: Absolute step at which degradation fully clears.
        total_timesteps: Total training steps (used to compute the fraction).
        intensity: Degradation intensity level (see clearing_with_intensity).
    """
    clear_by = clearing_step / total_timesteps
    return clearing_with_intensity(clear_by, intensity)


# ---------------------------------------------------------------------------
# Single-dimension absolute clearing helpers (for clean transition experiments)
# ---------------------------------------------------------------------------


def blur_only_absolute(
    clearing_step: int, total_timesteps: int, blur_sigma: float = 1.5
) -> Condition:
    """Blur-only degradation with absolute clearing step.

    Only blur is degraded; all other dimensions stay at full fidelity.
    Uses steep sigmoid (k=100) for near-instant transition.
    """
    mid = (clearing_step / total_timesteps) * 0.5
    return (
        SensorySchedule(
            blur_start_sigma=blur_sigma,
            blur_end_sigma=0.0,
            blur_midpoint=mid,
            resolution_start=63.0,
            resolution_end=63.0,
            resolution_midpoint=0.5,
            fov_start=1.0,
            fov_end=1.0,
            fov_midpoint=0.5,
            color_start_alpha=1.0,
            color_end_alpha=1.0,
            color_midpoint=0.5,
            sigmoid_k=100.0,
        ),
        "linear",
    )


def color_only_absolute(
    clearing_step: int, total_timesteps: int, color_alpha: float = 0.7
) -> Condition:
    """Color-only degradation with absolute clearing step.

    Only color is degraded; all other dimensions stay at full fidelity.
    Uses steep sigmoid (k=100) for near-instant transition.
    """
    mid = (clearing_step / total_timesteps) * 0.5
    return (
        SensorySchedule(
            blur_start_sigma=0.0,
            blur_end_sigma=0.0,
            blur_midpoint=0.5,
            resolution_start=63.0,
            resolution_end=63.0,
            resolution_midpoint=0.5,
            fov_start=1.0,
            fov_end=1.0,
            fov_midpoint=0.5,
            color_start_alpha=color_alpha,
            color_end_alpha=1.0,
            color_midpoint=mid,
            sigmoid_k=100.0,
        ),
        "linear",
    )


def blur_color_absolute(
    clearing_step: int,
    total_timesteps: int,
    blur_sigma: float = 1.5,
    color_alpha: float = 0.7,
) -> Condition:
    """Blur + color degradation with absolute clearing step.

    Both blur and color are degraded; resolution and FOV at full fidelity.
    Uses steep sigmoid (k=100) for near-instant transition.
    """
    mid = (clearing_step / total_timesteps) * 0.5
    return (
        SensorySchedule(
            blur_start_sigma=blur_sigma,
            blur_end_sigma=0.0,
            blur_midpoint=mid,
            resolution_start=63.0,
            resolution_end=63.0,
            resolution_midpoint=0.5,
            fov_start=1.0,
            fov_end=1.0,
            fov_midpoint=0.5,
            color_start_alpha=color_alpha,
            color_end_alpha=1.0,
            color_midpoint=mid,
            sigmoid_k=100.0,
        ),
        "linear",
    )
