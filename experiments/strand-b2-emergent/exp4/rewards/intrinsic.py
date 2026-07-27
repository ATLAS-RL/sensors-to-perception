"""
Intrinsic Reward Functions for exploration and skill learning.

This module implements various intrinsic motivation signals:
- CuriosityReward: RND-style prediction error
- ExplorationBonus: Count-based state visitation bonus
- SkillCompletionBonus: Reward for inventory gains
- DeathPenalty: Scaled penalty on agent death
- ActionEntropyReward: Bonus for action diversity
"""

from abc import ABC, abstractmethod
from collections import deque
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RunningMeanStd:
    """Tracks running mean and standard deviation for normalization."""

    def __init__(self, shape: Tuple[int, ...] = (), epsilon: float = 1e-8):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray) -> None:
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0] if x.ndim > 0 else 1
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        new_var = M2 / tot_count
        self.mean = new_mean
        self.var = new_var
        self.count = tot_count

    def normalize(self, x: np.ndarray, clip: float = 5.0) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -clip, clip)


class IntrinsicReward(ABC):
    """Base class for intrinsic reward signals."""

    @abstractmethod
    def compute(
        self, obs: np.ndarray, action: int, next_obs: np.ndarray, info: Dict[str, Any]
    ) -> float:
        pass

    @abstractmethod
    def update(
        self, obs: np.ndarray, action: int, next_obs: np.ndarray, info: Dict[str, Any]
    ) -> None:
        pass

    def reset(self) -> None:
        pass

    def reset_full(self) -> None:
        """Re-initialize all learned state (not just per-episode state like reset()).

        Override in subclasses that accumulate state across episodes
        (e.g. RND networks, count tables, running statistics).
        """
        self.reset()

    def get_stats(self) -> Dict[str, float]:
        return {}


class RNDNetwork(nn.Module):
    """Random Network Distillation network."""

    def __init__(self, input_dim: int, hidden_dims: List[int], output_dim: int):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(prev_dim, hidden_dim), nn.ReLU()])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class CuriosityReward(IntrinsicReward):
    """RND-based curiosity reward."""

    def __init__(
        self,
        obs_shape,
        predictor_hidden_dims=[256, 256],
        target_hidden_dims=[256],
        feature_dim=128,
        learning_rate=1e-4,
        normalize=True,
        clip=5.0,
        update_frequency=16,
        device="cpu",
    ):
        self.obs_shape = obs_shape
        self.predictor_hidden_dims = predictor_hidden_dims
        self.target_hidden_dims = target_hidden_dims
        self.feature_dim = feature_dim
        self.learning_rate = learning_rate
        self.device = torch.device(device)
        self.normalize = normalize
        self.clip = clip
        self.update_frequency = update_frequency
        input_dim = int(np.prod(obs_shape))
        self.target_network = RNDNetwork(input_dim, target_hidden_dims, feature_dim).to(self.device)
        for param in self.target_network.parameters():
            param.requires_grad = False
        self.predictor_network = RNDNetwork(input_dim, predictor_hidden_dims, feature_dim).to(
            self.device
        )
        self.optimizer = torch.optim.Adam(self.predictor_network.parameters(), lr=learning_rate)
        self.obs_rms = RunningMeanStd(shape=(input_dim,))
        self.reward_rms = RunningMeanStd(shape=())
        self._total_updates = 0
        self._recent_rewards = deque(maxlen=100)
        self._update_buffer: List[np.ndarray] = []

    def _preprocess(self, obs):
        obs_flat = obs.flatten().astype(np.float32)
        if self.normalize:
            obs_flat = self.obs_rms.normalize(obs_flat, self.clip)
        return torch.FloatTensor(obs_flat).unsqueeze(0).to(self.device)

    def compute(self, obs, action, next_obs, info):
        with torch.no_grad():
            next_obs_tensor = self._preprocess(next_obs)
            target_features = self.target_network(next_obs_tensor)
            predicted_features = self.predictor_network(next_obs_tensor)
            prediction_error = F.mse_loss(predicted_features, target_features, reduction="none")
            reward = prediction_error.mean().item()
        if self.normalize and self._total_updates > 0:
            reward = self.reward_rms.normalize(np.array([reward]), self.clip)[0]
        self._recent_rewards.append(reward)
        return float(reward)

    def update(self, obs, action, next_obs, info):
        obs_flat = next_obs.flatten().astype(np.float32)
        self.obs_rms.update(obs_flat.reshape(1, -1))
        self._update_buffer.append(obs_flat)
        if len(self._update_buffer) >= self.update_frequency:
            self._flush_buffer()

    def _flush_buffer(self):
        if not self._update_buffer:
            return
        batch = np.stack(self._update_buffer)
        self._update_buffer.clear()
        if self.normalize:
            batch = self.obs_rms.normalize(batch, self.clip)
        batch_tensor = torch.from_numpy(batch).float().to(self.device)
        with torch.no_grad():
            target_features = self.target_network(batch_tensor)
        predicted_features = self.predictor_network(batch_tensor)
        loss = F.mse_loss(predicted_features, target_features)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.reward_rms.update(np.array([loss.item()]))
        self._total_updates += 1

    def reset(self):
        self._flush_buffer()

    def reset_full(self):
        """Re-initialize all RND state: networks, optimizer, running stats, counters."""
        input_dim = int(np.prod(self.obs_shape))
        self.target_network = RNDNetwork(input_dim, self.target_hidden_dims, self.feature_dim).to(
            self.device
        )
        for param in self.target_network.parameters():
            param.requires_grad = False
        self.predictor_network = RNDNetwork(
            input_dim, self.predictor_hidden_dims, self.feature_dim
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.predictor_network.parameters(), lr=self.learning_rate
        )
        self.obs_rms = RunningMeanStd(shape=(input_dim,))
        self.reward_rms = RunningMeanStd(shape=())
        self._total_updates = 0
        self._recent_rewards = deque(maxlen=100)
        self._update_buffer.clear()

    def get_stats(self):
        return {
            "curiosity_mean": np.mean(self._recent_rewards) if self._recent_rewards else 0.0,
            "curiosity_std": np.std(self._recent_rewards) if self._recent_rewards else 0.0,
        }


class ExplorationBonus(IntrinsicReward):
    """Count-based exploration bonus using state hashing."""

    def __init__(self, hash_dim=32, decay_rate=0.99, bonus_scale=1.0):
        self.hash_dim = hash_dim
        self.decay_rate = decay_rate
        self.bonus_scale = bonus_scale
        self._projection = None
        self._counts: Dict[int, float] = {}
        self._total_visits = 0
        self._recent_bonuses = deque(maxlen=100)

    def _hash_state(self, obs):
        obs_flat = obs.flatten().astype(np.float32)
        if self._projection is None:
            self._projection = np.random.randn(obs_flat.shape[0], self.hash_dim).astype(np.float32)
        projected = obs_flat @ self._projection
        discretized = tuple((projected > 0).astype(int))
        return hash(discretized)

    def compute(self, obs, action, next_obs, info):
        state_hash = self._hash_state(next_obs)
        count = self._counts.get(state_hash, 0.0)
        bonus = self.bonus_scale / np.sqrt(count + 1)
        self._recent_bonuses.append(bonus)
        return float(bonus)

    def update(self, obs, action, next_obs, info):
        state_hash = self._hash_state(next_obs)
        self._counts[state_hash] = self._counts.get(state_hash, 0.0) + 1
        self._total_visits += 1
        if self._total_visits % 1000 == 0:
            for key in self._counts:
                self._counts[key] *= self.decay_rate

    def reset(self):
        pass

    def reset_full(self):
        """Re-initialize projection, counts, and visit tracking."""
        self._projection = None
        self._counts.clear()
        self._total_visits = 0
        self._recent_bonuses.clear()

    def get_stats(self):
        return {
            "exploration_bonus_mean": (
                np.mean(self._recent_bonuses) if self._recent_bonuses else 0.0
            ),
            "unique_states": len(self._counts),
            "total_visits": self._total_visits,
        }


class SkillCompletionBonus(IntrinsicReward):
    """Reward for acquiring new items or completing sub-skills."""

    def __init__(
        self,
        tracked_items=None,
        bonus_per_item=1.0,
        diminishing_returns=True,
        diminishing_factor=0.5,
    ):
        self.tracked_items = tracked_items or [
            "collect_wood",
            "collect_stone",
            "collect_iron",
            "collect_diamond",
            "collect_sapling",
        ]
        self.bonus_per_item = bonus_per_item
        self.diminishing_returns = diminishing_returns
        self.diminishing_factor = diminishing_factor
        self._inventory_counts: Dict[str, int] = {}
        self._total_bonus = 0.0
        self._recent_bonuses = deque(maxlen=100)

    def _get_inventory(self, info):
        inventory = info.get("inventory", {})
        return inventory if isinstance(inventory, dict) else {}

    def compute(self, obs, action, next_obs, info):
        current_inventory = self._get_inventory(info)
        bonus = 0.0
        for item in self.tracked_items:
            current_count = current_inventory.get(item, 0)
            prev_count = self._inventory_counts.get(item, 0)
            if current_count > prev_count:
                gained = current_count - prev_count
                item_bonus = self.bonus_per_item * gained
                if self.diminishing_returns:
                    total_collected = sum(self._inventory_counts.values())
                    item_bonus *= self.diminishing_factor**total_collected
                bonus += item_bonus
        self._recent_bonuses.append(bonus)
        return float(bonus)

    def update(self, obs, action, next_obs, info):
        current_inventory = self._get_inventory(info)
        for item in self.tracked_items:
            self._inventory_counts[item] = current_inventory.get(item, 0)
        bonus = self._recent_bonuses[-1] if self._recent_bonuses else 0.0
        self._total_bonus += bonus

    def reset(self):
        self._inventory_counts.clear()

    def reset_full(self):
        """Clear all inventory tracking and bonus accumulation."""
        self._inventory_counts.clear()
        self._total_bonus = 0.0
        self._recent_bonuses.clear()

    def get_stats(self):
        return {
            "skill_bonus_total": self._total_bonus,
            "items_collected": sum(self._inventory_counts.values()),
        }


class DeathPenalty(IntrinsicReward):
    """Penalty applied when the agent dies."""

    def __init__(self, base_penalty=-1.0, scale_by_progress=True, max_steps=500):
        self.base_penalty = base_penalty
        self.scale_by_progress = scale_by_progress
        self.max_steps = max_steps
        self._step_count = 0
        self._death_count = 0

    def compute(self, obs, action, next_obs, info):
        is_dead = info.get("is_dead", False) or info.get("death", False)
        if not is_dead:
            return 0.0
        penalty = self.base_penalty
        if self.scale_by_progress:
            progress = self._step_count / self.max_steps
            penalty *= 1.0 - 0.5 * progress
        return float(penalty)

    def update(self, obs, action, next_obs, info):
        self._step_count += 1
        is_dead = info.get("is_dead", False) or info.get("death", False)
        if is_dead:
            self._death_count += 1

    def reset(self):
        self._step_count = 0

    def reset_full(self):
        """Reset all death tracking counters."""
        self._step_count = 0
        self._death_count = 0

    def get_stats(self):
        return {"death_count": self._death_count}


class ActionEntropyReward(IntrinsicReward):
    """Bonus for maintaining action diversity."""

    def __init__(self, num_actions=17, window_size=100, target_entropy=0.7):
        self.num_actions = num_actions
        self.window_size = window_size
        self.target_entropy = target_entropy
        self._action_history = deque(maxlen=window_size)
        self._recent_rewards = deque(maxlen=100)

    def _compute_entropy(self):
        if len(self._action_history) < 10:
            return 1.0
        counts = np.zeros(self.num_actions)
        for action in self._action_history:
            if 0 <= action < self.num_actions:
                counts[action] += 1
        probs = counts / counts.sum()
        probs = probs[probs > 0]
        entropy = -np.sum(probs * np.log(probs + 1e-10))
        max_entropy = np.log(self.num_actions)
        return entropy / max_entropy

    def compute(self, obs, action, next_obs, info):
        self._action_history.append(action)
        current_entropy = self._compute_entropy()
        deviation = abs(current_entropy - self.target_entropy)
        reward = max(0, 1.0 - deviation)
        self._recent_rewards.append(reward)
        return float(reward)

    def update(self, obs, action, next_obs, info):
        pass

    def reset(self):
        self._action_history.clear()

    def reset_full(self):
        """Clear action history and reward tracking."""
        self._action_history.clear()
        self._recent_rewards.clear()

    def get_stats(self):
        return {
            "action_entropy": self._compute_entropy(),
            "action_entropy_reward_mean": (
                np.mean(self._recent_rewards) if self._recent_rewards else 0.0
            ),
        }


class IntrinsicRewardManager:
    """Manages multiple intrinsic reward sources."""

    def __init__(self, device: str = "cpu"):
        self.rewards: Dict[str, IntrinsicReward] = {}
        self.device = device

    def add_reward(self, name, reward):
        self.rewards[name] = reward

    def remove_reward(self, name):
        if name in self.rewards:
            del self.rewards[name]

    def compute_all(self, obs, action, next_obs, info):
        return {
            name: reward.compute(obs, action, next_obs, info)
            for name, reward in self.rewards.items()
        }

    def update_all(self, obs, action, next_obs, info):
        for reward in self.rewards.values():
            reward.update(obs, action, next_obs, info)

    def reset_all(self):
        for reward in self.rewards.values():
            reward.reset()

    def reset_all_full(self):
        """Call reset_full() on every managed reward module."""
        for reward in self.rewards.values():
            reward.reset_full()

    def get_all_stats(self):
        stats = {}
        for name, reward in self.rewards.items():
            for key, value in reward.get_stats().items():
                stats[f"{name}/{key}"] = value
        return stats

    @classmethod
    def from_config(cls, config, obs_shape, num_actions, device="cpu"):
        manager = cls(device=device)
        if config.get("curiosity", {}).get("enabled", True):
            cfg = config.get("curiosity", {})
            manager.add_reward(
                "curiosity",
                CuriosityReward(
                    obs_shape=obs_shape,
                    predictor_hidden_dims=cfg.get("predictor_hidden_dims", [256, 256]),
                    target_hidden_dims=cfg.get("target_hidden_dims", [256]),
                    feature_dim=cfg.get("feature_dim", 128),
                    learning_rate=cfg.get("learning_rate", 1e-4),
                    normalize=cfg.get("normalize", True),
                    clip=cfg.get("running_mean_std_clip", 5.0),
                    update_frequency=cfg.get("update_frequency", 16),
                    device=device,
                ),
            )
        if config.get("exploration", {}).get("enabled", True):
            cfg = config.get("exploration", {})
            manager.add_reward(
                "exploration",
                ExplorationBonus(
                    hash_dim=cfg.get("hash_dim", 32),
                    decay_rate=cfg.get("decay_rate", 0.99),
                    bonus_scale=cfg.get("bonus_scale", 1.0),
                ),
            )
        if config.get("skill_completion", {}).get("enabled", True):
            cfg = config.get("skill_completion", {})
            manager.add_reward(
                "skill_completion",
                SkillCompletionBonus(
                    tracked_items=cfg.get(
                        "tracked_items",
                        [
                            "collect_wood",
                            "collect_stone",
                            "collect_iron",
                            "collect_diamond",
                            "collect_sapling",
                        ],
                    ),
                    bonus_per_item=cfg.get("bonus_per_item", 1.0),
                    diminishing_returns=cfg.get("diminishing_returns", True),
                    diminishing_factor=cfg.get("diminishing_factor", 0.5),
                ),
            )
        if config.get("death_penalty", {}).get("enabled", True):
            cfg = config.get("death_penalty", {})
            manager.add_reward(
                "death_penalty",
                DeathPenalty(
                    base_penalty=cfg.get("base_penalty", -1.0),
                    scale_by_progress=cfg.get("scale_by_progress", True),
                ),
            )
        if config.get("action_entropy", {}).get("enabled", True):
            cfg = config.get("action_entropy", {})
            manager.add_reward(
                "action_entropy",
                ActionEntropyReward(
                    num_actions=num_actions,
                    window_size=cfg.get("window_size", 100),
                    target_entropy=cfg.get("target_entropy", 0.7),
                ),
            )
        return manager
