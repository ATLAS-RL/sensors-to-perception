"""Fixed-point encodings for named baselines on the joint (or reward-only) design space.

Each function returns a normalized `x ∈ [0, 1]^d` vector, where `d` is the space's
dimensionality. The helpers delegate to `RewardWeightSpace.encode` and
`SensoryScheduleSpace.encode` where available, so bound changes in those spaces
propagate without code changes here.
"""

from __future__ import annotations

import numpy as np

from exp5.design_spaces.joint import JointDesignSpace
from exp5.design_spaces.reward_weights import RewardWeightSpace
from exp5.design_spaces.sensory_schedules import SensoryScheduleSpace
from exp5.sensory.conditions import fixed_mild, full_perception


def _reward_only_fixed(space: RewardWeightSpace, label: str) -> np.ndarray:
    # Reward space is normalized [0, 1]^5 natively — the chromosome's .to_array()
    # is already the encoded vector.
    if label == "extrinsic_only":
        return np.zeros(space.dimensionality)
    if label == "uniform":
        return np.full(space.dimensionality, 0.5)
    if label == "hand_tuned":
        # curiosity=1.0/2.0, exploration=0.5/1.0, skill=2.0/5.0, death=5.0/10.0, entropy=0.05/0.1
        return np.array([0.5, 0.5, 0.4, 0.5, 0.5], dtype=float)
    raise ValueError(f"unknown reward-only fixed label: {label}")


def extrinsic_only_joint_x(space) -> np.ndarray:
    """Zeros in the reward half, full_perception encoding in the sensory half (if present)."""
    if isinstance(space, JointDesignSpace):
        r = np.zeros(space.reward_space.dimensionality)
        schedule, _mode = full_perception()
        s = space.sensory_space.encode(schedule)
        return np.concatenate([r, s])
    if isinstance(space, RewardWeightSpace):
        return _reward_only_fixed(space, "extrinsic_only")
    if isinstance(space, SensoryScheduleSpace):
        schedule, _mode = full_perception()
        return space.encode(schedule)
    # Generic fallback: zeros, clipped to bounds.
    lo, hi = space.bounds()
    return np.clip(np.zeros(int(space.dimensionality)), lo, hi)


def hand_tuned_joint_x(space) -> np.ndarray:
    """Hand-tuned reward + fixed_mild sensor schedule (joint) or reasonable equivalent."""
    if isinstance(space, JointDesignSpace):
        r = _reward_only_fixed(space.reward_space, "hand_tuned")
        schedule, _mode = fixed_mild()
        s = space.sensory_space.encode(schedule)
        return np.concatenate([r, s])
    if isinstance(space, RewardWeightSpace):
        return _reward_only_fixed(space, "hand_tuned")
    if isinstance(space, SensoryScheduleSpace):
        schedule, _mode = fixed_mild()
        return space.encode(schedule)
    lo, hi = space.bounds()
    return np.clip(np.full(int(space.dimensionality), 0.5), lo, hi)
