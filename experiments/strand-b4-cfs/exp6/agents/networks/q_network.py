"""Dueling Q-network on top of the CFSEncoder."""

from __future__ import annotations

import torch
import torch.nn as nn

from .cnn_encoder import CNNEncoder


class DuelingQNetwork(nn.Module):
    def __init__(
        self,
        encoder: CNNEncoder,
        num_actions: int,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.encoder = encoder
        self.num_actions = num_actions
        feat = encoder.get_output_dim()
        self.value = nn.Sequential(
            nn.Linear(feat, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.advantage = nn.Sequential(
            nn.Linear(feat, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        v = self.value(h)
        a = self.advantage(h)
        return v + (a - a.mean(dim=1, keepdim=True))

    def set_rf_progress(self, p: float, schedule) -> None:
        """Push schedule-derived fidelity into the encoder."""
        if self.encoder.use_kernel_mask:
            self.encoder.set_kernel_mask_radius(schedule.get_kernel_radius(p))
        if self.encoder.use_cbs:
            self.encoder.set_cbs_sigma(schedule.get_cbs_sigma(p))
