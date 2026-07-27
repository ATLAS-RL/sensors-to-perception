"""Device-selection helper.

Resolves an ``"auto"`` / ``"cuda"`` / ``"cuda:N"`` / ``"cpu"`` / ``"mps"``
spec to a concrete ``torch.device``. Encodes the workspace-wide rule that
exp-2's ``aux_w*`` distillation conditions deadlock on CUDA past
``learning_starts=1000`` and must run on CPU.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)

# Conditions that must run on CPU regardless of the requested spec.
# Mirrors odysseus's `constraints.device: cpu` rule for these patterns.
_CUDA_DEADLOCK_PATTERNS = [
    re.compile(r"^aux_w\d+"),  # exp-2 DistillationDQNAgent aux conditions
]


def _condition_blocks_cuda(condition: Optional[str]) -> bool:
    if condition is None:
        return False
    return any(p.match(condition) for p in _CUDA_DEADLOCK_PATTERNS)


def pick_device(spec: str = "auto", *, condition: Optional[str] = None):
    """Resolve a device spec to a ``torch.device``.

    ``spec``:
      * ``"auto"``  — CUDA if available, else MPS if available, else CPU
      * ``"cuda"``  — first CUDA device, falls back to CPU with warning
      * ``"cuda:N"`` — explicit CUDA index, falls back to CPU with warning
      * ``"mps"``   — Apple Metal, falls back to CPU with warning
      * ``"cpu"``   — CPU

    If ``condition`` matches a known CUDA-deadlock pattern (e.g. exp-2's
    ``aux_w*``), forces CPU and logs a warning, regardless of ``spec``.
    Pass ``spec="cuda"`` *and* a non-blocked condition to demand CUDA.
    """
    import torch

    if _condition_blocks_cuda(condition):
        logger.warning(
            "pick_device: condition %r matches the CUDA-deadlock pattern; "
            "forcing CPU. (Override by adjusting _CUDA_DEADLOCK_PATTERNS.)",
            condition,
        )
        return torch.device("cpu")

    spec = (spec or "auto").lower().strip()

    if spec == "cpu":
        return torch.device("cpu")

    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if spec.startswith("cuda"):
        if torch.cuda.is_available():
            return torch.device(spec)
        logger.warning("pick_device: CUDA requested but not available; using CPU")
        return torch.device("cpu")

    if spec == "mps":
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        logger.warning("pick_device: MPS requested but not available; using CPU")
        return torch.device("cpu")

    raise ValueError(f"pick_device: unknown device spec {spec!r}")
