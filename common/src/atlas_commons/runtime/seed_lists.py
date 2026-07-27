"""Canonical experiment seed lists shared across the atlas-rl sub-projects.

``BASE_SEEDS`` (n=10) matches the exp-1 / exp-5 Phase 1 list for cross-study
comparability. ``PHASE1_SEEDS`` extends it deterministically to n=30 via a
fixed LCG seeded from the first ten, so larger sweeps stay reproducible yet
not co-linear with the base block.

Origin: ``exp6/utils/seeds.py`` (identical copy in ``exp7/utils/seeds.py``);
consolidated here in v0.4.0. Both repos keep thin re-export shims so their
public import paths are unchanged.
"""

from __future__ import annotations

from typing import List

BASE_SEEDS: List[int] = [42, 123, 456, 789, 1337, 2026, 7, 99, 314, 1618]


def _extend(base: List[int], n_extra: int) -> List[int]:
    seeds = list(base)
    # Linear-congruential-ish deterministic fill
    state = sum(base) & 0xFFFFFFFF
    for _ in range(n_extra):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        seeds.append(state)
    return seeds


PHASE1_SEEDS: List[int] = _extend(BASE_SEEDS, n_extra=20)


def seed_list(n: int) -> List[int]:
    """Return the first n canonical seeds (n <= 30)."""
    if n < 1:
        return []
    if n <= len(PHASE1_SEEDS):
        return list(PHASE1_SEEDS[:n])
    return _extend(PHASE1_SEEDS, n - len(PHASE1_SEEDS))
