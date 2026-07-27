"""
MLP Encoder for processing symbolic (flat vector) observations.

Converts 1345-dim symbolic observations into feature vectors for the Q-network.
"""

from typing import List

import numpy as np
import torch
import torch.nn as nn


class MLPEncoder(nn.Module):
    """
    MLP encoder for flat vector observations (e.g., Craftax symbolic obs).

    Same interface as CNNEncoder: forward(x), get_output_dim().
    """

    def __init__(
        self,
        input_dim: int = 1345,
        hidden_dims: List[int] = [512, 512],
        feature_dim: int = 512,
        activation: str = "relu",
    ):
        super().__init__()
        self.input_dim = input_dim
        self.feature_dim = feature_dim

        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(self._get_activation(activation))
            prev_dim = hidden_dim

        # Final projection to feature_dim if needed
        if prev_dim != feature_dim:
            layers.append(nn.Linear(prev_dim, feature_dim))
            layers.append(self._get_activation(activation))

        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _get_activation(self, name: str) -> nn.Module:
        if name == "relu":
            return nn.ReLU(inplace=True)
        elif name == "elu":
            return nn.ELU(inplace=True)
        elif name == "leaky_relu":
            return nn.LeakyReLU(0.1, inplace=True)
        else:
            raise ValueError(f"Unknown activation: {name}")

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Handle batched and unbatched input
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return self.net(x)

    def get_output_dim(self) -> int:
        return self.feature_dim
