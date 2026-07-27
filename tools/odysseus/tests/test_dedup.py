"""Tests for opt-in content-hash dedup on enqueue."""

from __future__ import annotations

from pathlib import Path

import pytest

from odysseus.models import Constraints, Task
from odysseus.queue import DuplicateTaskError, Queue


@pytest.fixture
def queue(tmp_path: Path) -> Queue:
    return Queue(tmp_path / "queue")


def test_fingerprint_is_deterministic():
    t1 = Task.new(project="p", command="echo hi", task_id="id1")
    t2 = Task.new(project="p", command="echo hi", task_id="id2")
    assert t1.fingerprint() == t2.fingerprint()


def test_fingerprint_differs_on_project():
    t1 = Task.new(project="p1", command="c", task_id="a")
    t2 = Task.new(project="p2", command="c", task_id="b")
    assert t1.fingerprint() != t2.fingerprint()


def test_fingerprint_differs_on_constraints():
    c1 = Constraints(device="cuda")
    c2 = Constraints(device="cpu")
    t1 = Task.new(project="p", command="c", constraints=c1, task_id="a")
    t2 = Task.new(project="p", command="c", constraints=c2, task_id="b")
    assert t1.fingerprint() != t2.fingerprint()


def test_fingerprint_ignores_ordering_inside_list_constraints():
    c1 = Constraints(exclude_workers=["w1", "w2"], requires=["tagA", "tagB"])
    c2 = Constraints(exclude_workers=["w2", "w1"], requires=["tagB", "tagA"])
    t1 = Task.new(project="p", command="c", constraints=c1, task_id="a")
    t2 = Task.new(project="p", command="c", constraints=c2, task_id="b")
    assert t1.fingerprint() == t2.fingerprint()


def test_fingerprint_unchanged_when_prefer_worker_unset():
    """No prefer_worker keeps the same hash as a Constraints with no
    prefer_worker field — required so dedup keys for tasks predating the
    field stay stable."""
    c1 = Constraints(device="cuda")
    c2 = Constraints(device="cuda", prefer_worker=None)
    t1 = Task.new(project="p", command="c", constraints=c1, task_id="a")
    t2 = Task.new(project="p", command="c", constraints=c2, task_id="b")
    assert t1.fingerprint() == t2.fingerprint()


def test_fingerprint_differs_on_prefer_worker():
    """prefer_worker changes dedup identity — two sweeps targeting different
    preferred workers should both be admitted under --dedup."""
    c1 = Constraints(prefer_worker="w0")
    c2 = Constraints(prefer_worker="w1")
    t1 = Task.new(project="p", command="c", constraints=c1, task_id="a")
    t2 = Task.new(project="p", command="c", constraints=c2, task_id="b")
    assert t1.fingerprint() != t2.fingerprint()


def test_fingerprint_ignores_name_and_description():
    """Labels must not affect dedup — otherwise two identical sweeps that
    differ only by --name would both be admitted, defeating the purpose."""
    t1 = Task.new(project="p", command="c", task_id="a", name="sweep alpha")
    t2 = Task.new(
        project="p",
        command="c",
        task_id="b",
        name="sweep beta",
        description="entirely different note",
    )
    assert t1.fingerprint() == t2.fingerprint()


def test_enqueue_without_dedup_allows_duplicates(queue: Queue):
    t1 = Task.new(project="p", command="c", task_id="alpha")
    t2 = Task.new(project="p", command="c", task_id="beta")
    queue.enqueue(t1)
    queue.enqueue(t2)  # default dedup=False, should succeed
    assert queue.where("alpha") is not None
    assert queue.where("beta") is not None


def test_enqueue_with_dedup_rejects_second_copy(queue: Queue):
    t1 = Task.new(project="p", command="c", task_id="first")
    t2 = Task.new(project="p", command="c", task_id="second")
    queue.enqueue(t1, dedup=True)
    with pytest.raises(DuplicateTaskError) as excinfo:
        queue.enqueue(t2, dedup=True)
    assert excinfo.value.existing_id == "first"
    # Second task should not have been persisted.
    assert queue.where("second") is None


def test_find_by_fingerprint_scans_running_as_well(queue: Queue):
    t1 = Task.new(project="p", command="c", task_id="r1")
    queue.enqueue(t1)
    queue.claim(t1.id, worker="w0")
    hit = queue.find_by_fingerprint(t1.fingerprint())
    assert hit is not None
    assert hit.id == "r1"


def test_dedup_does_not_trip_on_completed_task(queue: Queue):
    """A done/ task shouldn't block re-submission of the same work later."""
    t1 = Task.new(project="p", command="c", task_id="done1")
    queue.enqueue(t1)
    queue.claim(t1.id, worker="w0")
    queue.complete(t1.id, 0)
    t2 = Task.new(project="p", command="c", task_id="fresh")
    queue.enqueue(t2, dedup=True)  # should succeed — t1 is already done
    assert queue.where("fresh").value == "queued"
