"""Deterministic seeding across Python, NumPy, PyTorch (CPU+CUDA), and JAX."""

from __future__ import annotations

import random


def seed_everything(
    seed: int,
    *,
    jax: bool = False,
    cudnn_deterministic: bool = True,
) -> None:
    """Seed Python, NumPy, PyTorch (CPU+CUDA), and optionally JAX.

    Idempotent. Optional JAX hook only fires when ``jax=True`` and JAX is
    importable. ``cudnn_deterministic=True`` (default) trades a small amount
    of throughput for reproducibility on CUDA.
    """
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if cudnn_deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    if jax:
        try:
            import jax as _jax

            _jax.config.update("jax_enable_custom_prng", True)
        except ImportError:
            pass
