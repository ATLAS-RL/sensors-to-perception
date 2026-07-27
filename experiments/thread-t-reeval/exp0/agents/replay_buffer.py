"""
Experience Replay Buffer for DQN.

Stores transitions in preallocated numpy arrays with circular indexing
for memory efficiency and fast sampling.
"""

from typing import Optional, Tuple

import numpy as np
import torch


class ReplayBuffer:
    """Replay buffer with preallocated numpy array storage and uniform random sampling."""

    def __init__(self, capacity: int = 50000, seed: Optional[int] = None):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self._obs: Optional[np.ndarray] = None
        self._next_obs: Optional[np.ndarray] = None
        self._actions: Optional[np.ndarray] = None
        self._rewards: Optional[np.ndarray] = None
        self._dones: Optional[np.ndarray] = None
        self._pos = 0
        self._size = 0

    def _init_storage(self, obs: np.ndarray) -> None:
        obs_shape = obs.shape
        obs_dtype = obs.dtype
        self._obs = np.zeros((self.capacity, *obs_shape), dtype=obs_dtype)
        self._next_obs = np.zeros((self.capacity, *obs_shape), dtype=obs_dtype)
        self._actions = np.zeros(self.capacity, dtype=np.int64)
        self._rewards = np.zeros(self.capacity, dtype=np.float32)
        self._dones = np.zeros(self.capacity, dtype=np.float32)

    def push(
        self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, done: bool
    ) -> None:
        if self._obs is None:
            self._init_storage(obs)
        self._obs[self._pos] = obs
        self._next_obs[self._pos] = next_obs
        self._actions[self._pos] = action
        self._rewards[self._pos] = reward
        self._dones[self._pos] = float(done)
        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(
        self, batch_size: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        indices = self.rng.choice(self._size, size=batch_size, replace=False)
        return (
            self._obs[indices],
            self._actions[indices],
            self._rewards[indices],
            self._next_obs[indices],
            self._dones[indices],
        )

    def sample_torch(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        obs, actions, rewards, next_obs, dones = self.sample(batch_size)
        return (
            torch.from_numpy(obs).float().to(device),
            torch.from_numpy(actions).long().to(device),
            torch.from_numpy(rewards).float().to(device),
            torch.from_numpy(next_obs).float().to(device),
            torch.from_numpy(dones).float().to(device),
        )

    def clear(self) -> None:
        self._pos = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def is_ready(self, batch_size: int) -> bool:
        return self._size >= batch_size


class PrioritizedReplayBuffer:
    """Prioritized Experience Replay buffer with preallocated array storage."""

    def __init__(
        self,
        capacity: int = 50000,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_end: float = 1.0,
        beta_annealing_steps: int = 100000,
        epsilon: float = 1e-6,
        seed: Optional[int] = None,
    ):
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_annealing_steps = beta_annealing_steps
        self.epsilon = epsilon
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self._pos = 0
        self._size = 0
        self.total_steps = 0
        self.rng = np.random.default_rng(seed)
        self._obs: Optional[np.ndarray] = None
        self._next_obs: Optional[np.ndarray] = None
        self._actions: Optional[np.ndarray] = None
        self._rewards: Optional[np.ndarray] = None
        self._dones: Optional[np.ndarray] = None

    def _init_storage(self, obs: np.ndarray) -> None:
        obs_shape = obs.shape
        obs_dtype = obs.dtype
        self._obs = np.zeros((self.capacity, *obs_shape), dtype=obs_dtype)
        self._next_obs = np.zeros((self.capacity, *obs_shape), dtype=obs_dtype)
        self._actions = np.zeros(self.capacity, dtype=np.int64)
        self._rewards = np.zeros(self.capacity, dtype=np.float32)
        self._dones = np.zeros(self.capacity, dtype=np.float32)

    @property
    def beta(self) -> float:
        fraction = min(1.0, self.total_steps / self.beta_annealing_steps)
        return self.beta_start + fraction * (self.beta_end - self.beta_start)

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        priority: Optional[float] = None,
    ) -> None:
        if self._obs is None:
            self._init_storage(obs)
        if priority is None:
            priority = self.priorities[: self._size].max() if self._size > 0 else 1.0
        self._obs[self._pos] = obs
        self._next_obs[self._pos] = next_obs
        self._actions[self._pos] = action
        self._rewards[self._pos] = reward
        self._dones[self._pos] = float(done)
        self.priorities[self._pos] = priority
        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(
        self, batch_size: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = self._size
        priorities = self.priorities[:n]
        probs = priorities**self.alpha
        probs /= probs.sum()
        indices = self.rng.choice(n, size=batch_size, replace=False, p=probs)
        weights = (n * probs[indices]) ** (-self.beta)
        weights /= weights.max()
        self.total_steps += 1
        return (
            self._obs[indices],
            self._actions[indices],
            self._rewards[indices],
            self._next_obs[indices],
            self._dones[indices],
            weights.astype(np.float32),
            indices,
        )

    def sample_torch(self, batch_size: int, device: torch.device) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        np.ndarray,
    ]:
        obs, actions, rewards, next_obs, dones, weights, indices = self.sample(batch_size)
        return (
            torch.from_numpy(obs).float().to(device),
            torch.from_numpy(actions).long().to(device),
            torch.from_numpy(rewards).float().to(device),
            torch.from_numpy(next_obs).float().to(device),
            torch.from_numpy(dones).float().to(device),
            torch.from_numpy(weights).float().to(device),
            indices,
        )

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        self.priorities[indices] = priorities + self.epsilon

    def clear(self) -> None:
        self._pos = 0
        self._size = 0
        self.total_steps = 0

    def __len__(self) -> int:
        return self._size

    def is_ready(self, batch_size: int) -> bool:
        return self._size >= batch_size
