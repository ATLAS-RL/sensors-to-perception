from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from odysseus.models import Task, TaskState
from odysseus.queue import Queue


@pytest.fixture
def queue(tmp_path: Path) -> Queue:
    return Queue(tmp_path / "queue")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _offset_iso(seconds: float) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat(timespec="seconds")


def test_list_queued_eligible_skips_future_retries(queue: Queue):
    ready = Task.new(project="p", command="x", task_id="ready")
    waiting = Task.new(project="p", command="x", task_id="waiting")
    queue.enqueue(ready)
    queue.enqueue(waiting)
    # Stamp a future next_retry_at on `waiting` via the requeue path
    queue.requeue("waiting", next_retry_at=_offset_iso(300), last_error="ssh-drop")

    ids = [t.id for t in queue.list_queued_eligible(_now_iso())]
    assert "ready" in ids
    assert "waiting" not in ids


def test_list_queued_eligible_includes_past_retries(queue: Queue):
    t = Task.new(project="p", command="x", task_id="past")
    queue.enqueue(t)
    queue.requeue("past", next_retry_at=_offset_iso(-60), last_error="sigkill")

    ids = [t.id for t in queue.list_queued_eligible(_now_iso())]
    assert ids == ["past"]


def test_requeue_stamps_retry_fields(queue: Queue):
    t = Task.new(project="p", command="x", task_id="stamped")
    queue.enqueue(t)
    queue.claim("stamped", "w0")
    queue.complete("stamped", 1)  # -> failed/

    queue.requeue("stamped", next_retry_at="2099-01-01T00:00:00+00:00", last_error="cuda-oom")
    reloaded = Task.from_yaml_path(queue.queued / "stamped.yaml")
    assert reloaded.attempts == 1
    assert reloaded.next_retry_at == "2099-01-01T00:00:00+00:00"
    assert reloaded.last_error == "cuda-oom"
    assert reloaded.worker is None
    assert reloaded.exit_code is None


def test_list_by_campaign_aggregates_across_states(queue: Queue):
    a1 = Task.new(project="p", command="x", task_id="a1", campaign_id="camp-A")
    a2 = Task.new(project="p", command="x", task_id="a2", campaign_id="camp-A")
    b1 = Task.new(project="p", command="x", task_id="b1", campaign_id="camp-B")
    none = Task.new(project="p", command="x", task_id="n1")
    for t in (a1, a2, b1, none):
        queue.enqueue(t)
    queue.claim("a1", "w0")
    queue.complete("a1", 0)  # done
    queue.claim("a2", "w0")
    queue.complete("a2", 1)  # failed

    buckets = queue.list_by_campaign("camp-A")
    done_ids = {t.id for t in buckets[TaskState.DONE]}
    failed_ids = {t.id for t in buckets[TaskState.FAILED]}
    queued_ids = {t.id for t in buckets[TaskState.QUEUED]}
    assert done_ids == {"a1"}
    assert failed_ids == {"a2"}
    assert queued_ids == set()

    b_buckets = queue.list_by_campaign("camp-B")
    assert {t.id for t in b_buckets[TaskState.QUEUED]} == {"b1"}
