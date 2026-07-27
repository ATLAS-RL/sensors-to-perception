"""Tests for atlas_commons.runtime.logging."""

from __future__ import annotations

import logging
from pathlib import Path

from atlas_commons.runtime import logging as al


def test_setup_logging_idempotent() -> None:
    al.setup_logging("INFO")
    n1 = len(logging.getLogger().handlers)
    al.setup_logging("INFO")
    n2 = len(logging.getLogger().handlers)
    assert n1 == n2 == 1


def test_log_to_seed_dir_tees(tmp_path: Path) -> None:
    al.setup_logging("INFO")
    seed_dir = tmp_path / "seeds" / "cond_seed_0001"
    seed_dir.mkdir(parents=True)
    log = logging.getLogger("test_log_to_seed_dir")
    with al.log_to_seed_dir(seed_dir):
        log.info("hello-from-test")
    text = (seed_dir / "logs" / "train.log").read_text()
    assert "hello-from-test" in text


def test_log_to_seed_dir_removes_handler(tmp_path: Path) -> None:
    al.setup_logging("INFO")
    seed_dir = tmp_path / "x"
    seed_dir.mkdir()
    before = len(logging.getLogger().handlers)
    with al.log_to_seed_dir(seed_dir):
        during = len(logging.getLogger().handlers)
    after = len(logging.getLogger().handlers)
    assert during == before + 1
    assert after == before


def test_metric_tracker_basics() -> None:
    mt = al.MetricTracker(window_size=3)
    mt.update("loss", 1.0)
    mt.update("loss", 2.0)
    mt.update("loss", 3.0)
    mt.update("loss", 4.0)  # window of 3 → drops 1.0
    assert mt.get_average("loss") == (2.0 + 3.0 + 4.0) / 3
    assert mt.get_total_average("loss") == (1.0 + 2.0 + 3.0 + 4.0) / 4
    assert mt.get_latest("loss") == 4.0
    assert "loss" in mt.get_all_averages()
    mt.reset()
    assert mt.get_average("loss") == 0.0
