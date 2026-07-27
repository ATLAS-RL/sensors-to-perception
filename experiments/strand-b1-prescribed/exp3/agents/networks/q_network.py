"""
Q-Network architectures for DQN.

Includes standard Q-network and Dueling Q-network variants.
"""

from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cnn_encoder import create_encoder


class NoisyLinear(nn.Module):
    """Noisy Linear layer for exploration (NoisyNet)."""

    def __init__(self, in_features: int, out_features: int, std_init: float = 0.5):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init

        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.register_buffer("weight_epsilon", torch.empty(out_features, in_features))

        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer("bias_epsilon", torch.empty(out_features))

        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self) -> None:
        mu_range = 1 / np.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init / np.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / np.sqrt(self.out_features))

    def _scale_noise(self, size: int) -> torch.Tensor:
        x = torch.randn(size, device=self.weight_mu.device)
        return x.sign().mul_(x.abs().sqrt_())

    def reset_noise(self) -> None:
        epsilon_in = self._scale_noise(self.in_features)
        epsilon_out = self._scale_noise(self.out_features)
        self.weight_epsilon.copy_(epsilon_out.outer(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        return F.linear(x, weight, bias)


class QNetwork(nn.Module):
    """Standard Q-Network that outputs Q-values for each action."""

    def __init__(
        self,
        input_channels: int = 3,
        input_height: int = 64,
        input_width: int = 64,
        num_actions: int = 12,
        encoder_feature_dim: int = 512,
        hidden_dims: List[int] = [512, 256],
        noisy: bool = False,
        encoder_type: str = "cnn",
        input_dim: Optional[int] = None,
        **encoder_kwargs,
    ):
        super().__init__()

        self.num_actions = num_actions
        self.noisy = noisy

        if input_dim is not None:
            encoder_kwargs["input_dim"] = input_dim

        self.encoder = create_encoder(
            encoder_type=encoder_type,
            input_channels=input_channels,
            input_height=input_height,
            input_width=input_width,
            feature_dim=encoder_feature_dim,
            **encoder_kwargs,
        )

        linear_cls = NoisyLinear if noisy else nn.Linear

        layers = []
        prev_dim = encoder_feature_dim

        for hidden_dim in hidden_dims:
            layers.append(linear_cls(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim

        layers.append(linear_cls(prev_dim, num_actions))
        self.q_head = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.q_head.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        q_values = self.q_head(features)
        return q_values

    def reset_noise(self) -> None:
        if self.noisy:
            for module in self.modules():
                if isinstance(module, NoisyLinear):
                    module.reset_noise()


class DuelingQNetwork(nn.Module):
    """
    Dueling Q-Network architecture with optional gaze head (exp-3).

    Q(s,a) = V(s) + A(s,a) - mean(A(s,:))

    When `gaze_num_tiles > 0`, a third head produces tile-attention logits
    from the shared encoder features. forward() returns `(q_values, gaze_logits)`
    when `return_gaze=True`, else `q_values` alone (preserves backward-compat
    for target-network paths that don't need gaze).
    """

    def __init__(
        self,
        input_channels: int = 3,
        input_height: int = 64,
        input_width: int = 64,
        num_actions: int = 12,
        encoder_feature_dim: int = 512,
        hidden_dims: List[int] = [512, 256],
        noisy: bool = False,
        encoder_type: str = "cnn",
        input_dim: Optional[int] = None,
        gaze_num_tiles: int = 0,
        gaze_head_hidden: int = 256,
        **encoder_kwargs,
    ):
        super().__init__()

        self.num_actions = num_actions
        self.noisy = noisy
        self.gaze_num_tiles = gaze_num_tiles

        if input_dim is not None:
            encoder_kwargs["input_dim"] = input_dim

        self.encoder = create_encoder(
            encoder_type=encoder_type,
            input_channels=input_channels,
            input_height=input_height,
            input_width=input_width,
            feature_dim=encoder_feature_dim,
            **encoder_kwargs,
        )

        linear_cls = NoisyLinear if noisy else nn.Linear

        # Value stream
        value_layers = []
        prev_dim = encoder_feature_dim
        for hidden_dim in hidden_dims:
            value_layers.append(linear_cls(prev_dim, hidden_dim))
            value_layers.append(nn.ReLU())
            prev_dim = hidden_dim
        value_layers.append(linear_cls(prev_dim, 1))
        self.value_stream = nn.Sequential(*value_layers)

        # Advantage stream
        advantage_layers = []
        prev_dim = encoder_feature_dim
        for hidden_dim in hidden_dims:
            advantage_layers.append(linear_cls(prev_dim, hidden_dim))
            advantage_layers.append(nn.ReLU())
            prev_dim = hidden_dim
        advantage_layers.append(linear_cls(prev_dim, num_actions))
        self.advantage_stream = nn.Sequential(*advantage_layers)

        # Gaze head (exp-3): third branch from shared encoder features.
        # Kept as plain nn.Linear (not NoisyLinear) — gaze uses REINFORCE with entropy,
        # which is its own exploration mechanism.
        if gaze_num_tiles > 0:
            self.gaze_head = nn.Sequential(
                nn.Linear(encoder_feature_dim, gaze_head_hidden),
                nn.ReLU(),
                nn.Linear(gaze_head_hidden, gaze_num_tiles),
            )
        else:
            self.gaze_head = None

        self._init_weights()

    def _init_weights(self) -> None:
        modules = list(self.value_stream.modules()) + list(self.advantage_stream.modules())
        if self.gaze_head is not None:
            modules += list(self.gaze_head.modules())
        for module in modules:
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor, return_gaze: bool = False):
        features = self.encoder(x)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)

        if return_gaze:
            gaze_logits = (
                self.gaze_head(features)
                if self.gaze_head is not None
                else torch.zeros(q_values.shape[0], 0, device=q_values.device)
            )
            return q_values, gaze_logits
        return q_values

    def reset_noise(self) -> None:
        if self.noisy:
            for module in self.modules():
                if isinstance(module, NoisyLinear):
                    module.reset_noise()


def create_q_network(
    input_channels: int = 3,
    input_height: int = 64,
    input_width: int = 64,
    num_actions: int = 12,
    encoder_feature_dim: int = 512,
    hidden_dims: List[int] = [512, 256],
    dueling: bool = True,
    noisy: bool = False,
    encoder_type: str = "cnn",
    input_dim: Optional[int] = None,
    gaze_num_tiles: int = 0,
    gaze_head_hidden: int = 256,
    **kwargs,
) -> nn.Module:
    """Factory function to create Q-networks.

    Args:
        gaze_num_tiles: If > 0 and dueling, attaches a gaze head to the dueling
                        network that outputs tile-attention logits alongside Q-values.
        gaze_head_hidden: Hidden dim of the gaze MLP.
    """
    if dueling:
        return DuelingQNetwork(
            input_channels=input_channels,
            input_height=input_height,
            input_width=input_width,
            num_actions=num_actions,
            encoder_feature_dim=encoder_feature_dim,
            hidden_dims=hidden_dims,
            noisy=noisy,
            encoder_type=encoder_type,
            input_dim=input_dim,
            gaze_num_tiles=gaze_num_tiles,
            gaze_head_hidden=gaze_head_hidden,
            **kwargs,
        )
    return QNetwork(
        input_channels=input_channels,
        input_height=input_height,
        input_width=input_width,
        num_actions=num_actions,
        encoder_feature_dim=encoder_feature_dim,
        hidden_dims=hidden_dims,
        noisy=noisy,
        encoder_type=encoder_type,
        input_dim=input_dim,
        **kwargs,
    )
