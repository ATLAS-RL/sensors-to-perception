"""Seed-scheme guards for the seed-bump runners.

The prescribed-vs-learned power run (Salvage Option 2,
runs/PREREGISTRATION-2026-07-12-prescribed-vs-learned-power.md) enlarges two
arms that must stay in globally-disjoint RNG-seed bands so a seed can never alias
another pool. These tests pin the learned-gaze runner's offset grid and assert
its seeds are disjoint from the prescribed continuation we dispatch alongside it.
"""

import importlib.util
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _load(module_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(module_name, SCRIPTS / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_learned_offset_grid_exact():
    """The learned bump maps bump_index -> the +500k base-triple x offset grid."""
    rsl = _load("run_seedbump_learned", "run_seedbump_learned.py")
    assert rsl.FIRST_NEW_OFFSET == 500_000
    assert rsl.training_seed(0) == 500_042
    assert rsl.training_seed(1) == 500_123
    assert rsl.training_seed(2) == 500_456
    assert rsl.training_seed(3) == 510_042  # next offset band
    assert rsl.training_seed(109) == 860_123  # last seed of the +110 dispatch


def test_learned_seeds_unique_and_unreserved():
    """The +110 learned seeds are distinct and never re-emit a raw Phase-1 seed."""
    rsl = _load("run_seedbump_learned", "run_seedbump_learned.py")
    seeds = [rsl.training_seed(i) for i in range(110)]
    assert len(set(seeds)) == 110
    assert not (set(seeds) & rsl.RESERVED_SEEDS)
    assert min(seeds) >= 500_000  # above every other occupied band


def test_learned_disjoint_from_prescribed_continuation():
    """Learned (bump 0-109) and prescribed trial9 (bump 30-119) never collide."""
    rsl = _load("run_seedbump_learned", "run_seedbump_learned.py")
    rst = _load("run_seedbump_trial9", "run_seedbump_trial9.py")
    learned = {rsl.training_seed(i) for i in range(110)}
    prescribed = {rst.training_seed(i) for i in range(30, 120)}
    assert learned.isdisjoint(prescribed)
    # The prescribed continuation stays strictly below the learned anchor.
    assert max(prescribed) < rsl.FIRST_NEW_OFFSET
