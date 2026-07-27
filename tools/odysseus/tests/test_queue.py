import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from odysseus.models import Constraints, Task, TaskState
from odysseus.queue import Queue


@pytest.fixture
def queue(tmp_path: Path) -> Queue:
    return Queue(tmp_path / "queue")


def _make(project="p", command="echo hi", priority=5, task_id=None) -> Task:
    return Task.new(project=project, command=command, priority=priority, task_id=task_id)


def test_enqueue_moves_file_into_queued(queue: Queue):
    t = _make()
    queue.enqueue(t)
    assert queue.where(t.id) == TaskState.QUEUED
    assert (queue.queued / f"{t.id}.yaml").exists()


def test_claim_transitions_queued_to_running(queue: Queue):
    t = _make()
    queue.enqueue(t)
    claimed = queue.claim(t.id, worker="w0")
    assert claimed.worker == "w0"
    assert claimed.claimed_at is not None
    assert queue.where(t.id) == TaskState.RUNNING


def test_complete_routes_by_exit_code(queue: Queue):
    t1, t2 = _make(task_id="t1"), _make(task_id="t2")
    for t in (t1, t2):
        queue.enqueue(t)
        queue.claim(t.id, "w0")
    queue.complete("t1", 0)
    queue.complete("t2", 1)
    assert queue.where("t1") == TaskState.DONE
    assert queue.where("t2") == TaskState.FAILED


def test_requeue_moves_any_state_back_to_queued(queue: Queue):
    t = _make(task_id="r1")
    queue.enqueue(t)
    queue.claim(t.id, "w0")
    queue.complete(t.id, 1)
    queue.requeue(t.id)
    assert queue.where(t.id) == TaskState.QUEUED
    reloaded = Task.from_yaml_path(queue.queued / f"{t.id}.yaml")
    assert reloaded.worker is None
    assert reloaded.exit_code is None


def test_cancel_deletes_queued_only(queue: Queue):
    t = _make(task_id="c1")
    queue.enqueue(t)
    queue.cancel(t.id)
    assert queue.where(t.id) is None


def test_complete_persists_failure_class(queue: Queue):
    t = _make(task_id="fc-complete")
    queue.enqueue(t)
    queue.claim(t.id, "w0")
    queue.complete(t.id, 1, failure_class="oom")
    reloaded = Task.from_yaml_path(queue.failed / f"{t.id}.yaml")
    assert reloaded.failure_class == "oom"
    assert reloaded.exit_code == 1


def test_requeue_persists_failure_class(queue: Queue):
    t = _make(task_id="fc-requeue")
    queue.enqueue(t)
    queue.claim(t.id, "w0")
    queue.complete(t.id, 1)
    queue.requeue(t.id, last_error="ssh-drop", failure_class="transient_ssh")
    reloaded = Task.from_yaml_path(queue.queued / f"{t.id}.yaml")
    assert reloaded.failure_class == "transient_ssh"
    assert reloaded.last_error == "ssh-drop"


def test_abandon_persists_failure_class(queue: Queue):
    t = _make(task_id="fc-abandon")
    queue.enqueue(t)
    queue.claim(t.id, "w0")
    queue.abandon(t.id, reason="exhausted attempts", failure_class="code_error")
    reloaded = Task.from_yaml_path(queue.failed / f"{t.id}.yaml")
    assert reloaded.failure_class == "code_error"
    assert reloaded.failure_reason == "exhausted attempts"


def test_list_queued_sorts_by_priority_then_age(queue: Queue):
    low = _make(priority=1, task_id="low")
    high = _make(priority=10, task_id="high")
    mid = _make(priority=5, task_id="mid")
    for t in (low, high, mid):
        queue.enqueue(t)
    ids = [t.id for t in queue.list_queued()]
    assert ids == ["high", "mid", "low"]


def test_reconcile_returns_stale_running_to_queued(queue: Queue):
    t = _make(task_id="stale")
    queue.enqueue(t)
    queue.claim(t.id, "w0")
    # backdate claimed_at
    p = queue.running / f"{t.id}.yaml"
    task = Task.from_yaml_path(p)
    task.claimed_at = (datetime.now(timezone.utc) - timedelta(hours=48)).isoformat(
        timespec="seconds"
    )
    p.write_text(task.to_yaml())
    moved = queue.reconcile(stale_after_s=3600)
    assert moved == ["stale"]
    assert queue.where("stale") == TaskState.QUEUED


def test_duplicate_enqueue_raises(queue: Queue):
    t = _make(task_id="dup")
    queue.enqueue(t)
    with pytest.raises(FileExistsError):
        queue.enqueue(_make(task_id="dup"))


def test_yaml_roundtrip_preserves_constraints():
    t = Task.new(
        project="p",
        command="x",
        priority=3,
        constraints=Constraints(device="cpu", exclude_workers=["w0"]),
    )
    blob = t.to_yaml()
    import yaml

    parsed = yaml.safe_load(blob)
    assert parsed["constraints"]["device"] == "cpu"
    assert parsed["constraints"]["exclude_workers"] == ["w0"]


def test_yaml_roundtrip_preserves_progress_fields(tmp_path: Path):
    t = Task.new(project="p", command="x")
    t.progress_step = 4500
    t.progress_total = 10000
    t.progress_runtime_s = 123.4
    t.progress_updated_at = "2026-05-02T12:00:00+00:00"

    path = tmp_path / "t.yaml"
    path.write_text(t.to_yaml())
    reloaded = Task.from_yaml_path(path)

    assert reloaded.progress_step == 4500
    assert reloaded.progress_total == 10000
    assert reloaded.progress_runtime_s == 123.4
    assert reloaded.progress_updated_at == "2026-05-02T12:00:00+00:00"


def test_progress_fields_default_to_none():
    t = Task.new(project="p", command="x")
    assert t.progress_step is None
    assert t.progress_total is None
    assert t.progress_runtime_s is None
    assert t.progress_updated_at is None


def test_yaml_roundtrip_preserves_name_and_description(tmp_path: Path):
    t = Task.new(
        project="p",
        command="x",
        name="rega phase2",
        description="2026-04-30 full-horizon scout",
    )
    path = tmp_path / "t.yaml"
    path.write_text(t.to_yaml())
    reloaded = Task.from_yaml_path(path)

    assert reloaded.name == "rega phase2"
    assert reloaded.description == "2026-04-30 full-horizon scout"


def test_name_and_description_default_to_none():
    t = Task.new(project="p", command="x")
    assert t.name is None
    assert t.description is None


def _age_file(p: Path, days: int) -> None:
    ts = time.time() - days * 86400
    os.utime(p, (ts, ts))


def test_archive_older_than_moves_old_files(queue: Queue, tmp_path):
    t = _make(task_id="old1")
    queue.enqueue(t)
    queue.claim("old1", "w0")
    queue.complete("old1", 0)
    p = queue.done / "old1.yaml"
    log = queue.log_path("old1")
    log.write_text("job output\n")
    _age_file(p, days=40)
    _age_file(log, days=40)

    counts = queue.archive_older_than(days=30)

    assert counts["done"] == 1
    assert counts["failed"] == 0
    assert counts["logs"] == 1
    assert not p.exists()
    # Archived yaml and log live under archive/YYYY-MM/{done,logs}/.
    months = [d for d in queue.archive.iterdir() if d.is_dir()]
    assert len(months) == 1
    assert (months[0] / "done" / "old1.yaml").exists()
    assert (months[0] / "logs" / "old1.log").exists()


def test_archive_leaves_recent_files(queue: Queue):
    t = _make(task_id="recent")
    queue.enqueue(t)
    queue.claim("recent", "w0")
    queue.complete("recent", 0)
    counts = queue.archive_older_than(days=30)
    assert counts["done"] == 0
    assert (queue.done / "recent.yaml").exists()


def test_archive_dry_run_does_not_move(queue: Queue):
    t = _make(task_id="old2")
    queue.enqueue(t)
    queue.claim("old2", "w0")
    queue.complete("old2", 0)
    _age_file(queue.done / "old2.yaml", days=40)
    counts = queue.archive_older_than(days=30, dry_run=True)
    assert counts["done"] == 1
    assert (queue.done / "old2.yaml").exists()


def test_list_recent_excludes_archive_by_default(queue: Queue):
    t = _make(task_id="archived")
    queue.enqueue(t)
    queue.claim("archived", "w0")
    queue.complete("archived", 0)
    _age_file(queue.done / "archived.yaml", days=40)
    queue.archive_older_than(days=30)

    assert [t.id for t in queue.list_recent()] == []
    assert [t.id for t in queue.list_recent(include_archive=True)] == ["archived"]


def test_archive_zero_days_is_noop(queue: Queue):
    counts = queue.archive_older_than(days=0)
    assert counts == {"done": 0, "failed": 0, "logs": 0, "skipped": 0}


def _iso_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def test_eligibility_blocks_until_parent_done(queue: Queue):
    parent = _make(task_id="parent")
    child = Task.new(project="p", command="x", task_id="child")
    child.depends_on = ["parent"]
    queue.enqueue(parent)
    queue.enqueue(child)
    eligible_ids = [t.id for t in queue.list_queued_eligible(_iso_now())]
    # Parent eligible (no deps); child blocked.
    assert "parent" in eligible_ids
    assert "child" not in eligible_ids


def test_eligibility_unblocks_after_parent_done(queue: Queue):
    queue.enqueue(_make(task_id="parent"))
    child = Task.new(project="p", command="x", task_id="child")
    child.depends_on = ["parent"]
    queue.enqueue(child)
    queue.claim("parent", "w0")
    queue.complete("parent", 0)
    eligible_ids = [t.id for t in queue.list_queued_eligible(_iso_now())]
    assert "child" in eligible_ids


def test_eligibility_skips_failed_parent(queue: Queue):
    queue.enqueue(_make(task_id="parent"))
    child = Task.new(project="p", command="x", task_id="child")
    child.depends_on = ["parent"]
    queue.enqueue(child)
    queue.claim("parent", "w0")
    queue.complete("parent", 1)  # failed, lands in failed/
    eligible_ids = [t.id for t in queue.list_queued_eligible(_iso_now())]
    # Child stays blocked because parent is in failed/, not done/.
    assert "child" not in eligible_ids


def test_eligibility_multi_parent_requires_all(queue: Queue):
    queue.enqueue(_make(task_id="p1"))
    queue.enqueue(_make(task_id="p2"))
    child = Task.new(project="p", command="x", task_id="child")
    child.depends_on = ["p1", "p2"]
    queue.enqueue(child)
    queue.claim("p1", "w0")
    queue.complete("p1", 0)
    # Only one parent done; child still blocked.
    assert "child" not in [t.id for t in queue.list_queued_eligible(_iso_now())]
    queue.claim("p2", "w0")
    queue.complete("p2", 0)
    assert "child" in [t.id for t in queue.list_queued_eligible(_iso_now())]
