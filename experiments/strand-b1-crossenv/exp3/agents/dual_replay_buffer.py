"""
Dual Replay Buffer for distillation experiments.

Stores both pixel and symbolic observations for knowledge distillation,
auxiliary prediction, and progressive withdrawal training modes.
"""

from typing import Optional, Tuple

import numpy as np
import torch

from .replay_buffer import ReplayBuffer


class DualReplayBuffer(ReplayBuffer):
    """
    Replay buffer that stores both pixel and symbolic observations.

    Extends ReplayBuffer with optional symbolic obs storage.
    Standard sample_torch() still works for baselines (returns 5-tuple).
    """

    def __init__(self, capacity: int = 50000, seed: Optional[int] = None):
        super().__init__(capacity=capacity, seed=seed)
        self._symbolic_obs: Optional[np.ndarray] = None
        self._symbolic_next_obs: Optional[np.ndarray] = None
        self._has_symbolic = False

    def _init_symbolic_storage(self, symbolic_obs: np.ndarray) -> None:
        """Allocate storage for symbolic observations."""
        shape = symbolic_obs.shape
        dtype = symbolic_obs.dtype
        self._symbolic_obs = np.zeros((self.capacity, *shape), dtype=dtype)
        self._symbolic_next_obs = np.zeros((self.capacity, *shape), dtype=dtype)
        self._has_symbolic = True

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        symbolic_obs: Optional[np.ndarray] = None,
        symbolic_next_obs: Optional[np.ndarray] = None,
    ) -> None:
        """Add a transition with optional symbolic observations."""
        # Initialize primary storage on first push (via parent)
        if self._obs is None:
            self._init_storage(obs)

        # Initialize symbolic storage on first symbolic push
        if symbolic_obs is not None and not self._has_symbolic:
            self._init_symbolic_storage(symbolic_obs)

        # Store primary transition data at current position
        pos = self._pos  # capture before we increment

        self._obs[pos] = obs
        self._next_obs[pos] = next_obs
        self._actions[pos] = action
        self._rewards[pos] = reward
        self._dones[pos] = float(done)

        if symbolic_obs is not None and self._has_symbolic:
            self._symbolic_obs[pos] = symbolic_obs
        if symbolic_next_obs is not None and self._has_symbolic:
            self._symbolic_next_obs[pos] = symbolic_next_obs

        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample_dual(
        self, batch_size: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Sample a batch including symbolic observations.

        Returns:
            (obs, actions, rewards, next_obs, dones, symbolic_obs, symbolic_next_obs)
        """
        indices = self.rng.choice(self._size, size=batch_size, replace=False)
        return (
            self._obs[indices],
            self._actions[indices],
            self._rewards[indices],
            self._next_obs[indices],
            self._dones[indices],
            self._symbolic_obs[indices],
            self._symbolic_next_obs[indices],
        )

    def sample_torch_dual(self, batch_size: int, device: torch.device) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Sample a batch with symbolic obs and convert to PyTorch tensors."""
        data = self.sample_dual(batch_size)
        return (
            torch.from_numpy(data[0]).float().to(device),
            torch.from_numpy(data[1]).long().to(device),
            torch.from_numpy(data[2]).float().to(device),
            torch.from_numpy(data[3]).float().to(device),
            torch.from_numpy(data[4]).float().to(device),
            torch.from_numpy(data[5]).float().to(device),
            torch.from_numpy(data[6]).float().to(device),
        )

    def clear(self) -> None:
        """Reset buffer including symbolic storage."""
        super().clear()
        # Don't deallocate, just reset position/size (parent handles that)
