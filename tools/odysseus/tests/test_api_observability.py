"""Smoke tests for the Phase-5 observability routes."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from odysseus import config as cfg
from odysseus import failure_patterns
from odysseus.api import create_app
from odysseus.failure_patterns import Alert
from odysseus.metrics_store import MetricsStore
from odysseus.models import Task, WorkerStatus
from odysseus.queue import Queue


@pytest.fixture
def app_client(tmp_path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    q = Queue(cfg.queue_root())
    app = create_app(q, cfg.load_config())
    return TestClient(app), q, tmp_path


def test_alerts_partial_empty_when_no_active_patterns(app_client):
    client, _, _ = app_client
    r = client.get("/partials/alerts")
    assert r.status_code == 200
    # No active alerts → no banner markup at all.
    assert "alerts-banner" not in r.text


def test_alerts_partial_renders_banner(app_client):
    client, _, home = app_client
    failure_patterns.write_alerts(
        home,
        [
            Alert(
                campaign_id="cmp-x",
                error_signature="cuda OOM",
                count=4,
                first_seen="2026-01-01T10:00:00+00:00",
                last_seen="2026-01-01T11:00:00+00:00",
                project="exp-x",
            )
        ],
    )
    r = client.get("/partials/alerts")
    assert r.status_code == 200
    assert "alerts-banner" in r.text
    assert "cuda OOM" in r.text
    assert "/campaigns/cmp-x" in r.text


def test_worker_history_renders_when_metrics_disabled(app_client):
    client, _, _ = app_client
    # Default config has metrics enabled, so the empty path is the
    # "no samples yet" branch, not the "metrics disabled" branch.
    r = client.get("/workers/ivantha-worker-0/history?hours=1")
    assert r.status_code == 200
    assert "ivantha-worker-0" in r.text


def test_worker_history_renders_sparklines_when_data_present(app_client):
    import time

    client, _, home = app_client
    now = int(time.time())
    store = MetricsStore(home / "metrics.sqlite")
    try:
        # Samples must fall inside the route's `now - hours*3600` window.
        for ts in range(now - 50, now + 1, 5):
            store.record_worker_sample(
                ts,
                WorkerStatus(
                    name="ivantha-worker-0",
                    reachable=True,
                    cpu_util=10.0,
                    cpu_temp=40.0,
                    cpu_power_w=20.0,
                    gpu_util=80.0,
                    gpu_temp=65.0,
                    gpu_power_w=200.0,
                ),
                running_task_count=1,
            )
    finally:
        store.close()
    r = client.get("/workers/ivantha-worker-0/history?hours=1")
    assert r.status_code == 200
    # SVG polylines from the sparkline helper.
    assert "<polyline" in r.text


def test_worker_history_404_for_unknown(app_client):
    client, _, _ = app_client
    r = client.get("/workers/no-such-worker/history")
    assert r.status_code == 404


def test_campaign_detail_renders_with_tasks(app_client):
    client, queue, _ = app_client
    for i in range(3):
        t = Task.new(project="exp-A", command="x", task_id=f"a_{i}", campaign_id="cmp-1")
        queue.enqueue(t)
        queue.claim(t.id, "w0")
        queue.complete(t.id, 0)
    r = client.get("/campaigns/cmp-1")
    assert r.status_code == 200
    assert "cmp-1" in r.text
    # The per-task table lists each task id as a /tasks/{id} link.
    assert "/tasks/a_0" in r.text


def test_campaign_detail_404_for_empty_campaign(app_client):
    client, _, _ = app_client
    r = client.get("/campaigns/no-such-campaign")
    assert r.status_code == 404


def test_cancel_campaign_removes_queued_tasks(app_client):
    client, queue, _ = app_client
    # Three queued tasks in the campaign.
    for i in range(3):
        queue.enqueue(Task.new(project="exp-A", command="x", task_id=f"q_{i}", campaign_id="cmp-1"))
    r = client.post("/actions/cancel-campaign/cmp-1", follow_redirects=False)
    # Should redirect to the campaign detail page.
    assert r.status_code in (302, 303)
    # All three queued tasks should be gone.
    remaining = queue.list_queued()
    assert all(t.campaign_id != "cmp-1" for t in remaining)


def test_task_detail_renders_sparkline_panel_when_samples_present(app_client):
    client, queue, home = app_client
    # Build a finished task on a known worker.
    t = Task.new(project="exp-A", command="x", task_id="resource-task")
    queue.enqueue(t)
    queue.claim("resource-task", "ivantha-worker-0")
    queue.complete("resource-task", 0)
    queue.update_task(
        "resource-task",
        claimed_at="2026-04-30T00:00:00+00:00",
        finished_at="2026-04-30T00:00:30+00:00",
    )
    # Seed samples in the SQLite store across that window.
    store = MetricsStore(home / "metrics.sqlite")
    try:
        from datetime import datetime

        t0 = int(datetime.fromisoformat("2026-04-30T00:00:00+00:00").timestamp())
        for i, ts in enumerate(range(t0, t0 + 30, 5)):
            store.record_worker_sample(
                ts,
                WorkerStatus(
                    name="ivantha-worker-0",
                    reachable=True,
                    gpu_util=50.0 + i * 2,
                    gpu_temp=60.0,
                    gpu_power_w=180.0,
                ),
                running_task_count=1,
            )
    finally:
        store.close()
    r = client.get("/tasks/resource-task")
    assert r.status_code == 200
    assert "worker resources during this task" in r.text
    assert "<polyline" in r.text
