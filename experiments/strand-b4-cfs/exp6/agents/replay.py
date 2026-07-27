"""Simple uniform-sampling experience replay buffer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch


@dataclass
class Transition:
    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    done: bool


class ReplayBuffer:
    def __init__(self, capacity: int, obs_shape: Tuple[int, ...]):
        self.capacity = int(capacity)
        self.obs_shape = obs_shape
        self._size = 0
        self._idx = 0

        self.obs = np.zeros((capacity,) + obs_shape, dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity,) + obs_shape, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)

    def push(self, t: Transition) -> None:
        i = self._idx
        self.obs[i] = t.obs
        self.actions[i] = int(t.action)
        self.rewards[i] = float(t.reward)
        self.next_obs[i] = t.next_obs
        self.dones[i] = 1.0 if t.done else 0.0
        self._idx = (i + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def __len__(self) -> int:
        return self._size

    def sample(self, batch_size: int, device: torch.device) -> dict:
        idx = np.random.randint(0, self._size, size=batch_size)
        return {
            "obs": torch.from_numpy(self.obs[idx]).to(device, non_blocking=True),
            "actions": torch.from_numpy(self.actions[idx]).to(device),
            "rewards": torch.from_numpy(self.rewards[idx]).to(device),
            "next_obs": torch.from_numpy(self.next_obs[idx]).to(device, non_blocking=True),
            "dones": torch.from_numpy(self.dones[idx]).to(device),
        }
