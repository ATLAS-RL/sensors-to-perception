"""
Alternative schedule shape functions for sensory development.

Each function maps training progress to a fidelity value using different
mathematical forms. All transition from `start` to `end` value, completing
the transition by the `clear_by` fraction of training.
"""

import numpy as np


def sigmoid_schedule(p: float, start: float, end: float, midpoint: float, k: float = 10.0) -> float:
    """Sigmoidal interpolation (default schedule shape).

    Args:
        p: Training progress in [0, 1].
        start: Initial value (at p=0).
        end: Final value (at p=1).
        midpoint: Progress at which transition is 50% complete.
        k: Steepness of the sigmoid.
    """
    exponent = -k * (p - midpoint)
    exponent = max(-50.0, min(50.0, exponent))
    return start + (end - start) / (1.0 + np.exp(exponent))


def linear_schedule(p: float, start: float, end: float, clear_by: float) -> float:
    """Linear ramp from start to end over [0, clear_by].

    Args:
        p: Training progress in [0, 1].
        start: Initial value.
        end: Final value (reached at clear_by).
        clear_by: Fraction of training at which end is reached.
    """
    if clear_by <= 0:
        return end
    t = min(p / clear_by, 1.0)
    return start + (end - start) * t


def step_schedule(p: float, start: float, end: float, switch_at: float) -> float:
    """Binary step function: start before switch_at, end after.

    Args:
        p: Training progress in [0, 1].
        start: Value before switch point.
        end: Value after switch point.
        switch_at: Progress fraction at which to switch.
    """
    return end if p >= switch_at else start


def cosine_schedule(p: float, start: float, end: float, clear_by: float) -> float:
    """Cosine annealing from start to end over [0, clear_by].

    Smooth transition that starts and ends slowly with faster change in middle.

    Args:
        p: Training progress in [0, 1].
        start: Initial value.
        end: Final value (reached at clear_by).
        clear_by: Fraction of training at which end is reached.
    """
    if clear_by <= 0:
        return end
    t = min(p / clear_by, 1.0)
    # Cosine annealing: 0.5 * (1 - cos(pi * t))
    alpha = 0.5 * (1.0 - np.cos(np.pi * t))
    return start + (end - start) * alpha


def exponential_schedule(
    p: float, start: float, end: float, clear_by: float, decay_rate: float = 5.0
) -> float:
    """Exponential decay of degradation from start to end.

    Fast initial change that asymptotically approaches end value.

    Args:
        p: Training progress in [0, 1].
        start: Initial value.
        end: Final value.
        clear_by: Fraction of training by which ~95% of transition is complete.
        decay_rate: Controls how fast the exponential decays.
    """
    if clear_by <= 0:
        return end
    t = min(p / clear_by, 1.0)
    # Exponential: 1 - exp(-decay_rate * t) normalized to [0, 1]
    alpha = 1.0 - np.exp(-decay_rate * t)
    # Normalize so alpha=1 at t=1
    alpha_max = 1.0 - np.exp(-decay_rate)
    if alpha_max > 0:
        alpha = alpha / alpha_max
    return start + (end - start) * alpha
