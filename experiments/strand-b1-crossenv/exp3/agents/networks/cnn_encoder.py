"""
CNN Encoder for processing visual observations.

Converts RGB image observations into feature vectors for the Q-network.
"""

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def calculate_conv_output_size(
    input_size: Tuple[int, int],
    kernel_sizes: List[int],
    strides: List[int],
    paddings: Optional[List[int]] = None,
) -> Tuple[int, int]:
    """Calculate the output size after convolutional layers."""
    h, w = input_size
    if paddings is None:
        paddings = [0] * len(kernel_sizes)

    for kernel, stride, padding in zip(kernel_sizes, strides, paddings):
        h = (h + 2 * padding - kernel) // stride + 1
        w = (w + 2 * padding - kernel) // stride + 1

    return h, w


class CNNEncoder(nn.Module):
    """
    Convolutional Neural Network encoder for visual observations.

    Architecture follows Nature DQN style with customizable layers.
    """

    def __init__(
        self,
        input_channels: int = 3,
        input_height: int = 64,
        input_width: int = 64,
        conv_channels: List[int] = [32, 64, 64],
        kernel_sizes: List[int] = [8, 4, 3],
        strides: List[int] = [4, 2, 1],
        feature_dim: int = 512,
        activation: str = "relu",
        use_batch_norm: bool = False,
    ):
        super().__init__()

        self.input_channels = input_channels
        self.input_height = input_height
        self.input_width = input_width
        self.feature_dim = feature_dim

        # Build convolutional layers
        conv_layers = []
        in_channels = input_channels

        for out_channels, kernel, stride in zip(conv_channels, kernel_sizes, strides):
            conv_layers.append(
                nn.Conv2d(in_channels, out_channels, kernel_size=kernel, stride=stride)
            )
            if use_batch_norm:
                conv_layers.append(nn.BatchNorm2d(out_channels))
            conv_layers.append(self._get_activation(activation))
            in_channels = out_channels

        self.conv = nn.Sequential(*conv_layers)

        # Calculate flattened size
        conv_output_size = calculate_conv_output_size(
            (input_height, input_width), kernel_sizes, strides
        )
        self.flat_size = conv_channels[-1] * conv_output_size[0] * conv_output_size[1]

        # Fully connected layer to feature vector
        self.fc = nn.Sequential(
            nn.Linear(self.flat_size, feature_dim),
            self._get_activation(activation),
        )

        # Initialize weights
        self._init_weights()

    def _get_activation(self, name: str) -> nn.Module:
        """Get activation function by name."""
        if name == "relu":
            return nn.ReLU(inplace=True)
        elif name == "elu":
            return nn.ELU(inplace=True)
        elif name == "leaky_relu":
            return nn.LeakyReLU(0.1, inplace=True)
        else:
            raise ValueError(f"Unknown activation: {name}")

    def _init_weights(self) -> None:
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Handle HWC input format
        if x.dim() == 4 and x.shape[-1] == self.input_channels:
            x = x.permute(0, 3, 1, 2).contiguous()
        elif x.dim() == 3 and x.shape[-1] == self.input_channels:
            x = x.permute(2, 0, 1).unsqueeze(0).contiguous()

        # Normalize to [0, 1] if input is uint8
        if x.dtype == torch.uint8:
            x = x.float() / 255.0

        # Convolutional layers
        conv_out = self.conv(x)

        # Flatten and fully connected
        flat = conv_out.reshape(conv_out.size(0), -1)
        features = self.fc(flat)

        return features

    def get_output_dim(self) -> int:
        """Return the output feature dimension."""
        return self.feature_dim


class ResidualBlock(nn.Module):
    """Residual block for deeper encoders."""

    def __init__(self, channels: int, activation: str = "relu"):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

        if activation == "relu":
            self.activation = nn.ReLU(inplace=True)
        elif activation == "elu":
            self.activation = nn.ELU(inplace=True)
        else:
            self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.activation(self.conv1(x))
        out = self.conv2(out)
        out += residual
        out = self.activation(out)
        return out


class ImpalaEncoder(nn.Module):
    """IMPALA-style CNN encoder with residual blocks."""

    def __init__(
        self,
        input_channels: int = 3,
        input_height: int = 64,
        input_width: int = 64,
        channels: List[int] = [16, 32, 32],
        feature_dim: int = 512,
    ):
        super().__init__()

        self.input_channels = input_channels
        self.input_height = input_height
        self.input_width = input_width
        self.feature_dim = feature_dim

        blocks = []
        in_channels = input_channels

        for out_channels in channels:
            blocks.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
            blocks.append(nn.MaxPool2d(kernel_size=3, stride=2, padding=1))
            blocks.append(ResidualBlock(out_channels))
            blocks.append(ResidualBlock(out_channels))
            in_channels = out_channels

        self.conv = nn.Sequential(*blocks)

        h = input_height // (2 ** len(channels))
        w = input_width // (2 ** len(channels))
        self.flat_size = channels[-1] * h * w

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.ReLU(),
            nn.Linear(self.flat_size, feature_dim),
            nn.ReLU(),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4 and x.shape[-1] == self.input_channels:
            x = x.permute(0, 3, 1, 2)

        if x.dtype == torch.uint8:
            x = x.float() / 255.0

        conv_out = self.conv(x)
        features = self.fc(conv_out)

        return features

    def get_output_dim(self) -> int:
        return self.feature_dim


def create_encoder(
    encoder_type: str = "cnn",
    input_channels: int = 3,
    input_height: int = 64,
    input_width: int = 64,
    feature_dim: int = 512,
    **kwargs,
) -> nn.Module:
    """Factory function to create encoder networks."""
    if encoder_type == "cnn":
        return CNNEncoder(
            input_channels=input_channels,
            input_height=input_height,
            input_width=input_width,
            feature_dim=feature_dim,
            **kwargs,
        )
    elif encoder_type == "impala":
        return ImpalaEncoder(
            input_channels=input_channels,
            input_height=input_height,
            input_width=input_width,
            feature_dim=feature_dim,
            **kwargs,
        )
    elif encoder_type == "mlp":
        from .mlp_encoder import MLPEncoder

        return MLPEncoder(
            input_dim=kwargs.get("input_dim", input_channels),
            feature_dim=feature_dim,
        )
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")
