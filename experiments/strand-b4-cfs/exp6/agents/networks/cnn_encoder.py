"""
CFS-aware CNN encoder.

Extends the exp-2 Nature-style 3-conv dueling CNN encoder with:

1. A multiplicative kernel mask on the first conv layer whose accessible-weight
   radius grows on a prescribed schedule. Output shape is unchanged; only the
   accessible first-conv weights grow. Intended as a network-side receptive-field
   curriculum (dendritic arborisation analogue).

2. A CBS-style Gaussian smoothing of post-activation feature maps with a
   schedule-driven sigma (Curriculum By Smoothing, Sinha et al. NeurIPS 2020 —
   used as the reviewer-hedge baseline condition).

Both mechanisms are controlled via `set_rf_progress(p)`.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_out(size: int, kernel: int, stride: int, padding: int = 0) -> int:
    return (size + 2 * padding - kernel) // stride + 1


def _build_kernel_mask(kernel_size: int, radius: float) -> torch.Tensor:
    """Build a radial kernel mask that grows with `radius` (in kernel-px).

    Uses a soft 1-pixel-wide ramp at the boundary so the schedule is
    differentiable in `radius` without jarring step changes in the effective
    kernel at crossover points.

    Args:
        kernel_size: K (e.g. 8 for the first conv).
        radius: central-disc radius in kernel-pixels.

    Returns:
        (1, 1, K, K) float32 tensor with values in [0, 1].
    """
    idx = torch.arange(kernel_size, dtype=torch.float32)
    cy = cx = (kernel_size - 1) / 2.0
    yy, xx = torch.meshgrid(idx, idx, indexing="ij")
    dist = torch.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    mask = torch.clamp(radius - dist + 0.5, min=0.0, max=1.0)
    return mask.unsqueeze(0).unsqueeze(0)


def _gaussian_kernel_1d(sigma: float, radius: int) -> torch.Tensor:
    """Return a 1-D Gaussian kernel of length 2*radius+1, normalised."""
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k = torch.exp(-(x**2) / (2.0 * sigma * sigma))
    return k / k.sum()


class CNNEncoder(nn.Module):
    """63×63×3 -> feature_dim encoder with optional CFS modulation."""

    def __init__(
        self,
        input_channels: int = 3,
        input_height: int = 63,
        input_width: int = 63,
        conv_channels: Optional[List[int]] = None,
        kernel_sizes: Optional[List[int]] = None,
        strides: Optional[List[int]] = None,
        feature_dim: int = 512,
        use_kernel_mask: bool = False,
        use_cbs: bool = False,
    ):
        super().__init__()
        conv_channels = conv_channels or [32, 64, 64]
        kernel_sizes = kernel_sizes or [8, 4, 3]
        strides = strides or [4, 2, 1]

        self.input_channels = input_channels
        self.input_height = input_height
        self.input_width = input_width
        self.feature_dim = feature_dim
        self.use_kernel_mask = use_kernel_mask
        self.use_cbs = use_cbs
        self.first_kernel = kernel_sizes[0]

        convs = []
        in_c = input_channels
        for out_c, k, s in zip(conv_channels, kernel_sizes, strides):
            convs.append(nn.Conv2d(in_c, out_c, kernel_size=k, stride=s))
            in_c = out_c
        self.convs = nn.ModuleList(convs)

        h, w = input_height, input_width
        for k, s in zip(kernel_sizes, strides):
            h = _conv_out(h, k, s)
            w = _conv_out(w, k, s)
        self.flat_size = conv_channels[-1] * h * w

        self.fc = nn.Linear(self.flat_size, feature_dim)

        # Register a mutable mask buffer for the first conv kernel
        # (initialised to all-ones so identity-mode encoders behave like a
        # vanilla CNN until set_rf_progress is called).
        self.register_buffer(
            "kernel_mask",
            torch.ones(1, 1, self.first_kernel, self.first_kernel),
            persistent=False,
        )

        # CBS state
        self.register_buffer(
            "cbs_sigma",
            torch.tensor(0.0, dtype=torch.float32),
            persistent=False,
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    # Schedule hooks
    # ------------------------------------------------------------------
    def set_kernel_mask_radius(self, radius: float) -> None:
        """Update the first-conv kernel mask to a new radius (pixels)."""
        if not self.use_kernel_mask:
            return
        mask = _build_kernel_mask(self.first_kernel, float(radius))
        self.kernel_mask.copy_(mask.to(self.kernel_mask))

    def set_cbs_sigma(self, sigma: float) -> None:
        """Update the CBS feature-smoothing sigma."""
        if not self.use_cbs:
            return
        self.cbs_sigma.fill_(float(max(0.0, sigma)))

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def _cbs_smooth(self, x: torch.Tensor) -> torch.Tensor:
        """Depthwise separable Gaussian blur across H,W with self.cbs_sigma."""
        sigma = float(self.cbs_sigma.item())
        if sigma <= 0.05:
            return x
        radius = max(1, int(round(3.0 * sigma)))
        k = _gaussian_kernel_1d(sigma, radius).to(x.device, x.dtype)
        ksize = k.numel()
        c = x.shape[1]
        kx = k.view(1, 1, 1, ksize).expand(c, 1, 1, ksize)
        ky = k.view(1, 1, ksize, 1).expand(c, 1, ksize, 1)
        x = F.conv2d(x, kx, padding=(0, radius), groups=c)
        x = F.conv2d(x, ky, padding=(radius, 0), groups=c)
        return x

    def _first_conv(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.convs[0]
        weight = conv.weight
        if self.use_kernel_mask:
            weight = weight * self.kernel_mask
        return F.conv2d(x, weight, conv.bias, stride=conv.stride, padding=conv.padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4 and x.shape[-1] == self.input_channels:
            x = x.permute(0, 3, 1, 2).contiguous()
        elif x.dim() == 3 and x.shape[-1] == self.input_channels:
            x = x.permute(2, 0, 1).unsqueeze(0).contiguous()
        if x.dtype == torch.uint8:
            x = x.float() / 255.0

        x = self._first_conv(x)
        x = F.relu(x, inplace=True)
        if self.use_cbs:
            x = self._cbs_smooth(x)

        for conv in self.convs[1:]:
            x = F.relu(conv(x), inplace=True)
            if self.use_cbs:
                x = self._cbs_smooth(x)

        flat = x.reshape(x.size(0), -1)
        return F.relu(self.fc(flat), inplace=True)

    def get_output_dim(self) -> int:
        return self.feature_dim
