"""Tests for notifications module and campaign-completion detection."""

from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from odysseus import config as cfg
from odysseus import notifications
from odysseus.config import NotificationsConfig
from odysseus.daemon import Daemon, _campaign_duration_seconds
from odysseus.models import Task
from odysseus.queue import Queue

# ---------------------------------------------------------------------------
# NotificationsConfig gating
# ---------------------------------------------------------------------------


def test_ready_requires_enabled_key_and_recipients():
    assert NotificationsConfig().ready() is False
    assert NotificationsConfig(enabled=True).ready() is False
    assert NotificationsConfig(enabled=True, resend_api_key="k").ready() is False
    assert (
        NotificationsConfig(enabled=True, resend_api_key="k", recipients=["a@b.c"]).ready() is True
    )


def test_event_enabled_defaults_false_and_honors_toggle():
    cfg_ = NotificationsConfig(events={"campaign_completed": True})
    assert cfg_.event_enabled("campaign_completed") is True
    assert cfg_.event_enabled("task_abandoned") is False
    assert cfg_.event_enabled("missing_event") is False


# ---------------------------------------------------------------------------
# dispatch() gating — should silently no-op in these cases
# ---------------------------------------------------------------------------


def test_dispatch_noop_when_disabled():
    disabled = NotificationsConfig(enabled=False, resend_api_key="k", recipients=["x@y.z"])
    with patch.object(notifications, "_send_email") as send:
        notifications.dispatch("campaign_completed", {}, disabled)
    send.assert_not_called()


def test_dispatch_noop_when_api_key_missing():
    no_key = NotificationsConfig(
        enabled=True,
        resend_api_key=None,
        recipients=["x@y.z"],
        events={"campaign_completed": True},
    )
    with patch.object(notifications, "_send_email") as send:
        notifications.dispatch("campaign_completed", {}, no_key)
    send.assert_not_called()


def test_dispatch_noop_when_event_toggle_off():
    off = NotificationsConfig(
        enabled=True,
        resend_api_key="k",
        recipients=["x@y.z"],
        events={"campaign_completed": False},
    )
    with patch.object(notifications, "_send_email") as send:
        notifications.dispatch("campaign_completed", {}, off)
    send.assert_not_called()


# ---------------------------------------------------------------------------
# dispatch() success + failure paths (threaded, synchronised via Event)
# ---------------------------------------------------------------------------


def _ready_cfg(**events) -> NotificationsConfig:
    default_events = {
        "campaign_completed": True,
        "task_abandoned": True,
        "worker_down": True,
        "daemon_error": True,
    }
    default_events.update(events)
    return NotificationsConfig(
        enabled=True,
        resend_api_key="test-key",
        recipients=["oshan@example.com"],
        from_address="odysseus@test.dev",
        events=default_events,
    )


def test_dispatch_sends_via_resend(monkeypatch):
    calls = {}
    done = threading.Event()

    class _FakeResp:
        def raise_for_status(self):
            return None

    class _FakeClient:
        def __init__(self, timeout):
            calls["timeout"] = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, url, headers, json):
            calls["url"] = url
            calls["headers"] = headers
            calls["json"] = json
            done.set()
            return _FakeResp()

    monkeypatch.setattr(notifications.httpx, "AsyncClient", _FakeClient)

    cfg_ = _ready_cfg()
    notifications.dispatch(
        "campaign_completed",
        {"campaign_id": "c1", "project": "p", "done": 3, "failed": 1, "duration_s": 300},
        cfg_,
    )
    assert done.wait(timeout=2.0), "dispatch thread did not call httpx in time"
    assert calls["url"] == "https://api.resend.com/emails"
    assert calls["headers"]["Authorization"] == "Bearer test-key"
    assert calls["json"]["from"] == "odysseus@test.dev"
    assert calls["json"]["to"] == ["oshan@example.com"]
    assert "c1" in calls["json"]["subject"]
    assert "3" in calls["json"]["text"]  # done count appears


def test_dispatch_swallows_http_errors(monkeypatch):
    done = threading.Event()

    class _FakeClient:
        def __init__(self, timeout):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, *args, **kwargs):
            done.set()
            raise httpx.ConnectError("simulated")

    monkeypatch.setattr(notifications.httpx, "AsyncClient", _FakeClient)
    cfg_ = _ready_cfg()
    # Must not raise.
    notifications.dispatch("worker_down", {"worker": "w0", "failed_probes": 3}, cfg_)
    assert done.wait(timeout=2.0)


def test_render_campaign_completed_shape():
    cfg_ = _ready_cfg()
    email = notifications._render_campaign_completed(
        {"campaign_id": "sweep-1", "project": "exp-5", "done": 10, "failed": 0, "duration_s": 3600},
        cfg_,
    )
    assert "sweep-1" in email.subject
    assert "completed" in email.subject
    assert "exp-5" in email.text
    assert "1.00h" in email.text or "3600" in email.text


def test_render_campaign_completed_with_failures_subject():
    cfg_ = _ready_cfg()
    email = notifications._render_campaign_completed(
        {"campaign_id": "sweep-2", "done": 3, "failed": 2}, cfg_
    )
    assert "with failures" in email.subject


# ---------------------------------------------------------------------------
# Daemon campaign-completion detection
# ---------------------------------------------------------------------------


@pytest.fixture
def daemon_harness(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    queue = Queue(cfg.queue_root())
    config = cfg.load_config()
    daemon = Daemon(config, queue)
    return daemon, queue


def _finish(queue: Queue, task: Task, exit_code: int = 0) -> None:
    queue.claim(task.id, "w0")
    queue.complete(task.id, exit_code)


def test_campaign_completion_notified_once(daemon_harness):
    daemon, queue = daemon_harness
    t1 = Task.new(project="p", command="echo 1", task_id="c_x_seed_0001", campaign_id="c_x")
    t2 = Task.new(project="p", command="echo 2", task_id="c_x_seed_0002", campaign_id="c_x")
    queue.enqueue(t1)
    queue.enqueue(t2)

    calls: list[tuple] = []
    with patch.object(notifications, "dispatch", side_effect=lambda *a, **kw: calls.append(a)):
        _finish(queue, t1, 0)
        daemon._maybe_notify_campaign_completion(t1.id)
        # One task still active -> no email yet.
        assert calls == []

        _finish(queue, t2, 0)
        daemon._maybe_notify_campaign_completion(t2.id)
        # Campaign fully drained -> exactly one email.
        assert len(calls) == 1
        event, payload, _ = calls[0]
        assert event == "campaign_completed"
        assert payload["campaign_id"] == "c_x"
        assert payload["done"] == 2
        assert payload["failed"] == 0

        # A duplicate trigger must not resend.
        daemon._maybe_notify_campaign_completion(t1.id)
        assert len(calls) == 1


def test_campaign_completion_skipped_when_no_campaign(daemon_harness):
    daemon, queue = daemon_harness
    t = Task.new(project="p", command="echo hi", task_id="standalone")
    queue.enqueue(t)
    _finish(queue, t, 0)

    with patch.object(notifications, "dispatch") as dispatch:
        daemon._maybe_notify_campaign_completion(t.id)
    dispatch.assert_not_called()


def test_campaign_completion_detects_seed_suffix_without_explicit_id(daemon_harness):
    """Seed-sweep tasks without --campaign still group via the id suffix."""
    daemon, queue = daemon_harness
    t1 = Task.new(project="p", command="c1", task_id="implicit_seed_0001")
    t2 = Task.new(project="p", command="c2", task_id="implicit_seed_0002")
    queue.enqueue(t1)
    queue.enqueue(t2)
    _finish(queue, t1, 0)
    _finish(queue, t2, 1)  # one failed, one done

    with patch.object(notifications, "dispatch") as dispatch:
        daemon._maybe_notify_campaign_completion(t2.id)
    assert dispatch.call_count == 1
    event, payload, _ = dispatch.call_args.args
    assert event == "campaign_completed"
    assert payload["campaign_id"] == "implicit"
    assert payload["done"] == 1
    assert payload["failed"] == 1


def test_tick_error_rate_limited(daemon_harness):
    daemon, _ = daemon_harness
    with patch.object(notifications, "dispatch") as dispatch:
        daemon._maybe_notify_tick_error()
        daemon._maybe_notify_tick_error()
        daemon._maybe_notify_tick_error()
    assert dispatch.call_count == 1


# ---------------------------------------------------------------------------
# Duration helper
# ---------------------------------------------------------------------------


def test_campaign_duration_seconds_returns_none_on_missing_timestamps():
    assert _campaign_duration_seconds([]) is None
    t = Task.new(project="p", command="c")
    t.finished_at = None
    assert _campaign_duration_seconds([t]) is None


def test_campaign_duration_seconds_spans_min_to_max():
    def _mk(created: str, finished: str) -> Task:
        return Task(id="x", project="p", command="c", created_at=created, finished_at=finished)

    tasks = [
        _mk("2025-01-01T00:00:00+00:00", "2025-01-01T00:00:30+00:00"),
        _mk("2025-01-01T00:00:10+00:00", "2025-01-01T00:01:00+00:00"),
    ]
    d = _campaign_duration_seconds(tasks)
    assert d == pytest.approx(60.0)
