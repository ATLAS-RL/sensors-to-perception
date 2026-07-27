"""Deterministic-training regime for the slice-01 paired-vs-contiguous ablation.

The 2026-05-31 audit found ~5.3 pp run-to-run non-determinism at fixed seed (no
torch.use_deterministic_algorithms, no cuBLAS workspace pin), which dominated the
n=6 paired-vs-contiguous contest and forced its retraction. These controls make a
fixed seed reproducible so the ablation's two arms are genuinely comparable.

CUBLAS_WORKSPACE_CONFIG is set at import time because it must precede the first
torch CUDA initialisation to take effect; import this module before any CUDA op.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import random  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402


def enable_determinism(seed: int) -> None:
    """Seed every RNG and switch torch into its deterministic regime."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
