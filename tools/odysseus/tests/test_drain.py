"""Tests for graceful drain mode."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from odysseus import config as cfg
from odysseus.api import create_app
from odysseus.daemon import Daemon
from odysseus.models import Task
from odysseus.queue import Queue


def _setup(tmp_path: Path, monkeypatch) -> tuple[Daemon, Queue]:
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    config = cfg.load_config()
    q = Queue(cfg.queue_root())
    return Daemon(config, q), q


def test_drain_flag_toggles_draining_state(tmp_path, monkeypatch):
    daemon, _ = _setup(tmp_path, monkeypatch)
    assert daemon.draining() is False
    daemon.drain()
    assert daemon.draining() is True
    daemon.undrain()
    assert daemon.draining() is False


def test_admit_is_skipped_while_draining(tmp_path, monkeypatch):
    daemon, q = _setup(tmp_path, monkeypatch)
    t = Task.new(project="p", command="true", task_id="d1")
    q.enqueue(t)
    daemon.drain()
    # Run a stripped-down tick: fake the async probe + skip reap / orphan
    # steps so we can reach the "admit gate" branch directly.
    admit_calls = []
    complete_calls = []

    async def _empty_probe():
        return set()

    monkeypatch.setattr(daemon, "_refresh_running", lambda: None)
    monkeypatch.setattr(daemon, "_orphan_sweep", lambda: None)
    monkeypatch.setattr(daemon, "_probe", _empty_probe)
    monkeypatch.setattr(daemon, "_admit", lambda: admit_calls.append(1))
    monkeypatch.setattr(daemon, "_maybe_drain_complete", lambda: complete_calls.append(1))
    monkeypatch.setattr(daemon, "_maybe_archive", lambda: None)

    daemon.tick()
    assert admit_calls == [], "admit should not run while draining"
    assert complete_calls, "drain-complete check should fire while draining"
    assert q.where("d1").value == "queued"


def test_drain_complete_clears_flag_and_dispatches(tmp_path, monkeypatch):
    from odysseus import notifications

    daemon, _ = _setup(tmp_path, monkeypatch)
    daemon.cfg.notifications.enabled = True
    daemon.cfg.notifications.resend_api_key = "fake"
    daemon.cfg.notifications.recipients = ["dev@example.com"]
    daemon.cfg.notifications.events["drain_completed"] = True
    daemon.drain()
    calls = []
    with patch.object(notifications, "dispatch", side_effect=lambda *a, **kw: calls.append(a)):
        daemon._maybe_drain_complete()
    assert daemon.draining() is False, "flag should be cleared after completion"
    assert calls, "drain_completed notification should have fired"
    assert calls[0][0] == "drain_completed"


def test_drain_complete_noop_when_tasks_remain(tmp_path, monkeypatch):
    from odysseus import notifications

    daemon, q = _setup(tmp_path, monkeypatch)
    q.enqueue(Task.new(project="p", command="c", task_id="still_queued"))
    daemon.drain()
    calls = []
    with patch.object(notifications, "dispatch", side_effect=lambda *a, **kw: calls.append(a)):
        daemon._maybe_drain_complete()
    assert daemon.draining() is True, "flag must remain while work pending"
    assert calls == []


def test_api_drain_endpoint_sets_flag(tmp_path, monkeypatch):
    daemon, q = _setup(tmp_path, monkeypatch)
    app = create_app(q, daemon.cfg, daemon=daemon)
    client = TestClient(app)
    resp = client.post("/actions/drain", follow_redirects=False)
    assert resp.status_code == 303
    assert (cfg.home_dir() / "DRAINING").exists()
    resp = client.post("/actions/undrain", follow_redirects=False)
    assert resp.status_code == 303
    assert not (cfg.home_dir() / "DRAINING").exists()


def test_healthz_exposes_draining_state(tmp_path, monkeypatch):
    daemon, q = _setup(tmp_path, monkeypatch)
    app = create_app(q, daemon.cfg, daemon=daemon)
    client = TestClient(app)
    body = client.get("/healthz").json()
    assert body["draining"] is False
    (cfg.home_dir() / "DRAINING").touch()
    body = client.get("/healthz").json()
    assert body["draining"] is True
