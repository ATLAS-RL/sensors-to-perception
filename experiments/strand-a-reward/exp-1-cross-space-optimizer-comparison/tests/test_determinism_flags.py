"""Slice-01 ablation: the reeval runner must enforce a deterministic regime.

The 2026-05-31 audit found ~5.3 pp run-to-run non-determinism at fixed seed
(no torch.use_deterministic_algorithms / cuBLAS workspace). These checks pin the
determinism controls that the pre-registered ablation depends on. The logic lives
in exp1.utils.determinism so it is testable without the reeval runner's heavy
trainer imports.
"""

import importlib
import os


def test_cublas_env_set_at_import():
    # CUBLAS_WORKSPACE_CONFIG must be set at import, before any torch CUDA init.
    importlib.import_module("exp1.utils.determinism")
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"


def test_enable_determinism_sets_flags():
    import torch

    det = importlib.import_module("exp1.utils.determinism")
    det.enable_determinism(123)
    assert torch.are_deterministic_algorithms_enabled() is True
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False
