"""Tests for the web-UI-as-separate-process split (Commit 4).

The split relies on three pre-existing seams and one new one:

* ``create_app(..., daemon=None)`` already has filesystem fallbacks for
  every GET route (queue state on disk, Watchman on refresh).
* ``save_notifications`` / ``save_worker_settings`` persist to
  ``config.yaml``; the in-process mirror onto ``daemon.cfg`` is an
  optimisation.
* The daemon's SIGHUP handler already hot-reloads the relevant fields.
* (new) ``_sighup_daemon`` sends SIGHUP via a pidfile at
  ``~/.odysseus/daemon.pid`` when the web process has no in-memory
  daemon reference.

This file unit-tests that helper's error-handling so the web-UI process
stays up even when the admission daemon is absent or stale.
"""

from __future__ import annotations

import os
import signal
from pathlib import Path
from unittest.mock import patch

from odysseus import config as cfg
from odysseus.api import _sighup_daemon


def test_sighup_daemon_noop_when_pidfile_missing(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    # No pidfile written — the helper must return cleanly.
    with patch("os.kill") as mock_kill:
        _sighup_daemon()
    assert not mock_kill.called


def test_sighup_daemon_noop_when_pidfile_unparseable(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    (cfg.home_dir() / "daemon.pid").write_text("not-a-pid\n")
    with patch("os.kill") as mock_kill:
        _sighup_daemon()
    assert not mock_kill.called


def test_sighup_daemon_noop_when_pid_is_stale(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    (cfg.home_dir() / "daemon.pid").write_text("99999999\n")  # unlikely-live
    # Helper must catch ProcessLookupError and return cleanly.
    _sighup_daemon()


def test_sighup_daemon_sends_signal_to_valid_pid(tmp_path: Path, monkeypatch):
    """Happy path: pidfile → os.kill(pid, SIGHUP). Uses this process's own
    PID with a monkeypatched os.kill so the test doesn't actually signal
    the test runner."""
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    (cfg.home_dir() / "daemon.pid").write_text(f"{os.getpid()}\n")

    calls = []

    def _fake_kill(pid, sig):
        calls.append((pid, sig))

    monkeypatch.setattr(os, "kill", _fake_kill)
    _sighup_daemon()
    assert calls == [(os.getpid(), signal.SIGHUP)]
