import pytest

from odysseus.models import Task
from odysseus.queue import Queue


@pytest.fixture
def queue(tmp_path):
    return Queue(tmp_path)


def test_set_priority_writes_value_to_yaml(queue):
    queue.enqueue(Task.new(project="p", command="x", task_id="a", priority=5))
    new = queue.set_priority("a", 17)
    assert new == 17
    on_disk = Task.from_yaml_path(queue.queued / "a.yaml")
    assert on_disk.priority == 17


def test_set_priority_idempotent(queue):
    queue.enqueue(Task.new(project="p", command="x", task_id="b", priority=5))
    assert queue.set_priority("b", 7) == 7
    # Calling twice with the same value returns the same and does not error.
    assert queue.set_priority("b", 7) == 7
    assert Task.from_yaml_path(queue.queued / "b.yaml").priority == 7


def test_set_priority_supports_negative_values(queue):
    queue.enqueue(Task.new(project="p", command="x", task_id="c", priority=5))
    assert queue.set_priority("c", -3) == -3
    assert Task.from_yaml_path(queue.queued / "c.yaml").priority == -3


def test_set_priority_unknown_task_raises(queue):
    # Mirrors ``Queue.bump`` semantics — the API layer is responsible for
    # tolerating FileNotFoundError when the user races a state transition.
    with pytest.raises(FileNotFoundError):
        queue.set_priority("no-such-task", 9)


def test_set_priority_only_affects_queued(queue):
    """A claimed (running) task should not be silently mutated by set_priority."""
    queue.enqueue(Task.new(project="p", command="x", task_id="r1", priority=5))
    queue.claim("r1", "worker-0")
    with pytest.raises(FileNotFoundError):
        queue.set_priority("r1", 12)
