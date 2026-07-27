import pytest
from fastapi.testclient import TestClient

from odysseus import config as cfg
from odysseus.api import create_app
from odysseus.models import Task
from odysseus.queue import Queue


@pytest.fixture
def app_client(tmp_path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    q = Queue(cfg.queue_root())
    app = create_app(q, cfg.load_config())
    return TestClient(app), q


def _enqueue(queue: Queue, task_id: str, project: str = "p", campaign: str | None = None) -> None:
    queue.enqueue(Task.new(project=project, command="x", task_id=task_id, campaign_id=campaign))


def test_queued_partial_filters_by_project(app_client):
    client, queue = app_client
    _enqueue(queue, "a1", project="exp-1")
    _enqueue(queue, "b1", project="exp-2")
    r = client.get("/partials/queued?project=exp-1")
    assert r.status_code == 200
    assert "a1" in r.text
    assert "b1" not in r.text


def test_queued_partial_filters_by_campaign(app_client):
    client, queue = app_client
    _enqueue(queue, "a1", campaign="camp-A")
    _enqueue(queue, "b1", campaign="camp-B")
    r = client.get("/partials/queued?campaign=camp-A")
    assert r.status_code == 200
    assert "a1" in r.text
    assert "b1" not in r.text


def test_bulk_bump_raises_priority(app_client):
    client, queue = app_client
    _enqueue(queue, "a1")
    _enqueue(queue, "a2")
    _enqueue(queue, "a3")
    r = client.post(
        "/actions/bulk/bump",
        data={"task_ids": ["a1", "a2"]},
        follow_redirects=False,
    )
    assert r.status_code == 303
    loaded = {t.id: t.priority for t in queue.list_queued()}
    assert loaded["a1"] == 5
    assert loaded["a2"] == 5
    assert loaded["a3"] == 0


def test_bulk_cancel_removes_selected(app_client):
    client, queue = app_client
    _enqueue(queue, "a1")
    _enqueue(queue, "a2")
    _enqueue(queue, "a3")
    r = client.post(
        "/actions/bulk/cancel",
        data={"task_ids": ["a1", "a3"]},
        follow_redirects=False,
    )
    assert r.status_code == 303
    ids = [t.id for t in queue.list_queued()]
    assert ids == ["a2"]


def test_bulk_requeue_moves_failed_back(app_client):
    client, queue = app_client
    _enqueue(queue, "a1")
    queue.claim("a1", worker="w")
    queue.complete("a1", 2)
    r = client.post(
        "/actions/bulk/requeue",
        data={"task_ids": ["a1"]},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert queue.stats().queued == 1
    assert queue.stats().failed == 0


def test_bulk_tolerates_missing_ids(app_client):
    client, queue = app_client
    _enqueue(queue, "a1")
    r = client.post(
        "/actions/bulk/cancel",
        data={"task_ids": ["a1", "nonexistent"]},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert queue.stats().queued == 0
