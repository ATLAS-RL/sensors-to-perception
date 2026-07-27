"""design_spaces package."""

from exp5.design_spaces.base import DesignSpace
from exp5.design_spaces.joint import JointDesignSpace
from exp5.design_spaces.reward_weights import RewardWeightSpace
from exp5.design_spaces.sensory_schedules import SensoryScheduleSpace

__all__ = [
    "DesignSpace",
    "JointDesignSpace",
    "RewardWeightSpace",
    "SensoryScheduleSpace",
]
