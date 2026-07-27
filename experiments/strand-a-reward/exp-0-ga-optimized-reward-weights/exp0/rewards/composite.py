"""
Composite Reward System.

Combines extrinsic (task) rewards with weighted intrinsic rewards.
Formula: total = extrinsic + Σ(weight_i × intrinsic_i)
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .intrinsic import IntrinsicRewardManager


@dataclass
class RewardWeights:
    """Weights for combining intrinsic rewards."""

    curiosity_weight: float = 1.0
    exploration_bonus: float = 0.5
    skill_completion_bonus: float = 2.0
    death_penalty_scale: float = 5.0
    action_entropy_weight: float = 0.05

    def to_dict(self) -> Dict[str, float]:
        return {
            "curiosity_weight": self.curiosity_weight,
            "exploration_bonus": self.exploration_bonus,
            "skill_completion_bonus": self.skill_completion_bonus,
            "death_penalty_scale": self.death_penalty_scale,
            "action_entropy_weight": self.action_entropy_weight,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, float]) -> "RewardWeights":
        return cls(
            curiosity_weight=d.get("curiosity_weight", 1.0),
            exploration_bonus=d.get("exploration_bonus", 0.5),
            skill_completion_bonus=d.get("skill_completion_bonus", 2.0),
            death_penalty_scale=d.get("death_penalty_scale", 5.0),
            action_entropy_weight=d.get("action_entropy_weight", 0.05),
        )


@dataclass
class RewardInfo:
    """Detailed breakdown of reward components."""

    total: float
    extrinsic: float
    intrinsic_total: float
    intrinsic_breakdown: Dict[str, float] = field(default_factory=dict)
    weighted_breakdown: Dict[str, float] = field(default_factory=dict)


class CompositeReward:
    """Combines extrinsic task rewards with weighted intrinsic rewards."""

    def __init__(
        self,
        intrinsic_manager: IntrinsicRewardManager,
        weights: Optional[RewardWeights] = None,
        normalize_total: bool = False,
        clip_range: Optional[Tuple[float, float]] = None,
    ):
        self.intrinsic_manager = intrinsic_manager
        self.weights = weights or RewardWeights()
        self.normalize_total = normalize_total
        self.clip_range = clip_range
        self._reward_history = deque(maxlen=1000)
        self._extrinsic_history = deque(maxlen=1000)
        self._intrinsic_history = deque(maxlen=1000)
        self._mean = 0.0
        self._var = 1.0
        self._count = 1e-8

    def set_weights(self, weights: RewardWeights) -> None:
        self.weights = weights

    def set_weights_from_dict(self, weights_dict: Dict[str, float]) -> None:
        self.weights = RewardWeights.from_dict(weights_dict)

    def compute(
        self,
        obs: np.ndarray,
        action: int,
        next_obs: np.ndarray,
        extrinsic_reward: float,
        info: Dict[str, Any],
    ) -> RewardInfo:
        intrinsic_rewards = self.intrinsic_manager.compute_all(obs, action, next_obs, info)

        weighted_rewards = {}
        weight_mapping = {
            "curiosity": self.weights.curiosity_weight,
            "exploration": self.weights.exploration_bonus,
            "skill_completion": self.weights.skill_completion_bonus,
            "death_penalty": self.weights.death_penalty_scale,
            "action_entropy": self.weights.action_entropy_weight,
        }

        intrinsic_total = 0.0
        for name, raw_reward in intrinsic_rewards.items():
            weight = weight_mapping.get(name, 1.0)
            weighted = raw_reward * weight
            weighted_rewards[name] = weighted
            intrinsic_total += weighted

        total = extrinsic_reward + intrinsic_total

        if self.normalize_total and len(self._reward_history) > 10:
            total = self._normalize(total)

        if self.clip_range is not None:
            total = np.clip(total, self.clip_range[0], self.clip_range[1])

        self._reward_history.append(total)
        self._extrinsic_history.append(extrinsic_reward)
        self._intrinsic_history.append(intrinsic_total)

        return RewardInfo(
            total=float(total),
            extrinsic=float(extrinsic_reward),
            intrinsic_total=float(intrinsic_total),
            intrinsic_breakdown=intrinsic_rewards,
            weighted_breakdown=weighted_rewards,
        )

    def update(
        self, obs: np.ndarray, action: int, next_obs: np.ndarray, info: Dict[str, Any]
    ) -> None:
        self.intrinsic_manager.update_all(obs, action, next_obs, info)

    def reset(self) -> None:
        self.intrinsic_manager.reset_all()

    def _normalize(self, reward: float) -> float:
        delta = reward - self._mean
        self._count += 1
        self._mean += delta / self._count
        delta2 = reward - self._mean
        self._var += (delta * delta2 - self._var) / self._count
        std = np.sqrt(self._var + 1e-8)
        return (reward - self._mean) / std

    def get_stats(self) -> Dict[str, float]:
        stats = {
            "reward/total_mean": np.mean(self._reward_history) if self._reward_history else 0.0,
            "reward/total_std": np.std(self._reward_history) if self._reward_history else 0.0,
            "reward/extrinsic_mean": (
                np.mean(self._extrinsic_history) if self._extrinsic_history else 0.0
            ),
            "reward/intrinsic_mean": (
                np.mean(self._intrinsic_history) if self._intrinsic_history else 0.0
            ),
        }
        stats.update(self.intrinsic_manager.get_all_stats())
        for name, value in self.weights.to_dict().items():
            stats[f"weights/{name}"] = value
        return stats


class CompositeRewardFactory:
    """Factory for creating composite reward calculators."""

    def __init__(
        self,
        obs_shape: Tuple[int, ...],
        num_actions: int,
        intrinsic_config: Dict[str, Any],
        device: str = "cpu",
    ):
        self.obs_shape = obs_shape
        self.num_actions = num_actions
        self.intrinsic_config = intrinsic_config
        self.device = device

    def create(
        self,
        weights: Optional[RewardWeights] = None,
        normalize_total: bool = False,
        clip_range: Optional[Tuple[float, float]] = None,
    ) -> CompositeReward:
        intrinsic_manager = IntrinsicRewardManager.from_config(
            self.intrinsic_config,
            self.obs_shape,
            self.num_actions,
            self.device,
        )
        return CompositeReward(
            intrinsic_manager=intrinsic_manager,
            weights=weights,
            normalize_total=normalize_total,
            clip_range=clip_range,
        )

    def create_from_chromosome(
        self,
        chromosome_weights: Dict[str, float],
        normalize_total: bool = False,
        clip_range: Optional[Tuple[float, float]] = None,
    ) -> CompositeReward:
        weights = RewardWeights.from_dict(chromosome_weights)
        return self.create(weights, normalize_total, clip_range)
