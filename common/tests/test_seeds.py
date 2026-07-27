"""Tests for atlas_commons.runtime.seeds."""

from __future__ import annotations

import random

import numpy as np

from atlas_commons.runtime.seeds import seed_everything


def test_seed_everything_python_numpy_deterministic() -> None:
    seed_everything(42)
    a = (random.random(), float(np.random.rand()))
    seed_everything(42)
    b = (random.random(), float(np.random.rand()))
    assert a == b


def test_seed_everything_torch_deterministic() -> None:
    try:
        import torch
    except ImportError:
        return
    seed_everything(123)
    a = torch.rand(4).tolist()
    seed_everything(123)
    b = torch.rand(4).tolist()
    assert a == b


def test_seed_everything_idempotent() -> None:
    seed_everything(7)
    seed_everything(7)
    seed_everything(7)
    assert random.random() == random.Random(7).random()
