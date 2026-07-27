"""Tests for the disk-space admission gate (min_disk_free_gb)."""

from __future__ import annotations

import shutil
from collections import namedtuple
from pathlib import Path

from odysseus import config as cfg
from odysseus.daemon import Daemon
from odysseus.models import Task
from odysseus.queue import Queue

_DiskUsage = namedtuple("_DiskUsage", "total used free")

_GB = 1024**3


def _make_daemon(tmp_path: Path, monkeypatch, *, threshold_gb: float = 0.0):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    config = cfg.load_config()
    config.daemon.min_disk_free_gb = threshold_gb
    q = Queue(cfg.queue_root())
    return Daemon(config, q), q


def test_disk_gate_disabled_admits_when_threshold_zero(tmp_path, monkeypatch):
    daemon, _ = _make_daemon(tmp_path, monkeypatch, threshold_gb=0.0)
    # Even with disk_usage returning "empty" disk, gate should be open.
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _DiskUsage(100, 99, 1))
    assert daemon._disk_gate_open() is True
    assert daemon._disk_gate_closed is False


def test_disk_gate_closes_when_below_threshold(tmp_path, monkeypatch):
    daemon, _ = _make_daemon(tmp_path, monkeypatch, threshold_gb=10.0)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _DiskUsage(100 * _GB, 95 * _GB, 5 * _GB))
    assert daemon._disk_gate_open() is False
    assert daemon._disk_gate_closed is True


def test_disk_gate_reopens_when_above_threshold(tmp_path, monkeypatch):
    daemon, _ = _make_daemon(tmp_path, monkeypatch, threshold_gb=10.0)
    # Close it first.
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _DiskUsage(100 * _GB, 95 * _GB, 5 * _GB))
    daemon._disk_gate_open()
    assert daemon._disk_gate_closed is True
    # Then recover.
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _DiskUsage(100 * _GB, 40 * _GB, 60 * _GB))
    assert daemon._disk_gate_open() is True
    assert daemon._disk_gate_closed is False


def test_disk_gate_stat_failure_closes_gate_once(tmp_path, monkeypatch):
    daemon, _ = _make_daemon(tmp_path, monkeypatch, threshold_gb=10.0)

    def _boom(_p):
        raise OSError("volume missing")

    monkeypatch.setattr(shutil, "disk_usage", _boom)
    assert daemon._disk_gate_open() is False
    assert daemon._disk_gate_closed is True


def test_admit_is_noop_when_gate_closed(tmp_path, monkeypatch):
    daemon, q = _make_daemon(tmp_path, monkeypatch, threshold_gb=10.0)
    # Close the gate.
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _DiskUsage(100 * _GB, 99 * _GB, 1 * _GB))
    # Put a task in the queue and verify _admit doesn't touch it.
    t = Task.new(project="p", command="true", task_id="gated")
    q.enqueue(t)
    calls = []
    monkeypatch.setattr(daemon, "_start", lambda *a, **kw: calls.append(a))
    daemon._admit()
    assert calls == []
    assert q.where("gated").value == "queued"


def test_reload_picks_up_min_disk_free_gb(tmp_path, monkeypatch):
    import yaml

    daemon, _ = _make_daemon(tmp_path, monkeypatch, threshold_gb=0.0)
    new_daemon_cfg = dict(cfg.DEFAULT_CONFIG["daemon"])
    new_daemon_cfg["min_disk_free_gb"] = 25.0
    raw = dict(cfg.DEFAULT_CONFIG)
    raw["daemon"] = new_daemon_cfg
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
    summary = daemon.reload_config()
    assert daemon.cfg.daemon.min_disk_free_gb == 25.0
    assert any("min_disk_free_gb" in c for c in summary["changes"])
