"""Tests for atlas_commons.runtime.progress.

The ProgressWriter contract:

* writes valid JSON with the documented schema fields
* throttles disk writes to one per ``throttle_s`` window
* ``force=True`` bypasses the throttle
* ``output_dir=None`` is a silent no-op (callers can construct unconditionally)
* mkdir failures degrade silently (training must not crash on disk-full)
* writes are atomic — readers never see a half-written file
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from atlas_commons.runtime.progress import SCHEMA_VERSION, SIDECAR_FILENAME, ProgressWriter


def _read_sidecar(out_dir: Path) -> dict:
    return json.loads((out_dir / SIDECAR_FILENAME).read_text())


def test_first_call_writes_immediately(tmp_path: Path) -> None:
    pw = ProgressWriter(tmp_path, total=1000, throttle_s=10.0)
    pw.update(step=42)
    payload = _read_sidecar(tmp_path)
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["step"] == 42
    assert payload["total"] == 1000
    assert "updated_at" in payload
    assert "runtime_s" in payload
    assert isinstance(payload["runtime_s"], (int, float))
    assert payload["runtime_s"] >= 0


def test_update_within_throttle_is_dropped(tmp_path: Path) -> None:
    pw = ProgressWriter(tmp_path, total=1000, throttle_s=10.0)
    pw.update(step=10)
    pw.update(step=20)
    pw.update(step=30)
    payload = _read_sidecar(tmp_path)
    assert payload["step"] == 10  # later writes throttled


def test_force_bypasses_throttle(tmp_path: Path) -> None:
    pw = ProgressWriter(tmp_path, total=1000, throttle_s=10.0)
    pw.update(step=10)
    pw.update(step=999, force=True)
    assert _read_sidecar(tmp_path)["step"] == 999


def test_total_override_per_call(tmp_path: Path) -> None:
    pw = ProgressWriter(tmp_path, total=1000, throttle_s=10.0)
    pw.update(step=42, total=2000)
    assert _read_sidecar(tmp_path)["total"] == 2000


def test_throttle_release_after_window(tmp_path: Path) -> None:
    # throttle_s=0 makes every call write
    pw = ProgressWriter(tmp_path, total=1000, throttle_s=0.0)
    pw.update(step=1)
    time.sleep(0.001)
    pw.update(step=2)
    assert _read_sidecar(tmp_path)["step"] == 2


def test_disabled_when_output_dir_is_none(tmp_path: Path) -> None:
    pw = ProgressWriter(None, total=1000)
    pw.update(step=1)  # must not raise
    assert pw.path is None


def test_creates_missing_output_dir(tmp_path: Path) -> None:
    nested = tmp_path / "deeply" / "nested" / "seed_0001"
    pw = ProgressWriter(nested, total=1000, throttle_s=0.0)
    pw.update(step=1)
    assert nested.is_dir()
    assert (nested / SIDECAR_FILENAME).exists()


def test_atomic_write_no_partial_on_disk(tmp_path: Path) -> None:
    """No leftover ``.odysseus_progress.*.tmp`` files after writes."""
    pw = ProgressWriter(tmp_path, total=1000, throttle_s=0.0)
    for i in range(20):
        pw.update(step=i)
    leftovers = [p for p in tmp_path.iterdir() if p.name != SIDECAR_FILENAME]
    assert leftovers == []


def test_path_property_exposes_target(tmp_path: Path) -> None:
    pw = ProgressWriter(tmp_path, total=10)
    assert pw.path == tmp_path / SIDECAR_FILENAME


def test_disabled_writer_keeps_path_none(tmp_path: Path) -> None:
    """When mkdir fails (output_dir=None), path stays None and update is no-op."""
    pw = ProgressWriter(None, total=10)
    pw.update(step=5, force=True)  # must not raise even with force=True
    assert pw.path is None
