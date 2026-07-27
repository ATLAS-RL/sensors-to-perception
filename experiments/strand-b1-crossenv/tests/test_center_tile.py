"""Regression tests for the centre-tile geometry (audit F3).

Until 2026-07-12 the centre tile was computed as ``num_tiles // 2``, which is
only the geometric centre for odd square grids (9x9 -> 40). On Crafter's even
8x8 grid it yields 32 = (row 4, col 0), the LEFT EDGE, so the ``fixed_centre``
arm of the 2026-06-20 campaign foveated the wrong location. These tests pin
the corrected formula and keep the config / agent defaults in lock-step with it.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from exp3.agents.dqn_agent import DQNConfig
from exp3.sensory.crafter_fovea import FoveaHP, _FoveationCore, crafter_fovea_hp

REPO_ROOT = Path(__file__).resolve().parents[1]


def _centre_of(grid_size: int, native_size: int) -> int:
    core = _FoveationCore(FoveaHP(native_size=native_size, grid_size=grid_size))
    return core.center_tile


def test_centre_tile_8x8_is_true_centre():
    # (row 4, col 4) = 36 on the 8x8 Crafter grid; the buggy num_tiles // 2 gave 32.
    assert _centre_of(grid_size=8, native_size=64) == 36


def test_centre_tile_9x9_preserved():
    # The odd-grid (Craftax 9x9) behaviour must not change: 40 = (4, 4).
    assert _centre_of(grid_size=9, native_size=63) == 40


def test_centre_tile_is_row_and_column_centre():
    for gs, native in ((8, 64), (9, 63)):
        tile = _centre_of(grid_size=gs, native_size=native)
        row, col = divmod(tile, gs)
        assert row == gs // 2
        assert col == gs // 2


def test_config_fixed_tile_matches_core_centre():
    # configs/default.yaml drives the fixed_center arm per step (via the agent);
    # it must agree with the env wrapper's _FoveationCore.center_tile.
    with open(REPO_ROOT / "configs" / "default.yaml") as f:
        cfg = yaml.safe_load(f)
    core = _FoveationCore(crafter_fovea_hp())
    assert int(cfg["gaze"]["fixed_tile_idx"]) == core.center_tile
    assert int(cfg["fovea"]["grid_size"]) == core.hp.grid_size


def test_agent_default_matches_core_centre():
    # The dataclass default is a fallback only, but a wrong fallback is how the
    # left-edge bug survived; keep it aligned with the 8x8 core.
    assert DQNConfig().gaze_fixed_tile_idx == _FoveationCore(crafter_fovea_hp()).center_tile
