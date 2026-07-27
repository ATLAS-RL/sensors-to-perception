from pathlib import Path

import pytest

from odysseus.models import Task
from odysseus.queue import Queue


@pytest.fixture
def queue(tmp_path: Path) -> Queue:
    return Queue(tmp_path / "queue")


def _mk(queue: Queue, task_id: str, **kwargs) -> Task:
    t = Task.new(project=kwargs.pop("project", "p"), command="x", task_id=task_id, **kwargs)
    queue.enqueue(t)
    return t


def test_list_queued_filters_by_project(queue: Queue):
    _mk(queue, "a1", project="exp-1")
    _mk(queue, "a2", project="exp-1")
    _mk(queue, "b1", project="exp-2")
    ids = sorted(t.id for t in queue.list_queued(project="exp-1"))
    assert ids == ["a1", "a2"]


def test_list_queued_filters_by_campaign(queue: Queue):
    _mk(queue, "a1", campaign_id="camp-A")
    _mk(queue, "a2", campaign_id="camp-A")
    _mk(queue, "b1", campaign_id="camp-B")
    ids = sorted(t.id for t in queue.list_queued(campaign="camp-A"))
    assert ids == ["a1", "a2"]


def test_list_queued_campaign_substring_match(queue: Queue):
    _mk(queue, "a1", campaign_id="2026-04-18_sweep")
    _mk(queue, "b1", campaign_id="2026-04-19_sweep")
    ids = sorted(t.id for t in queue.list_queued(campaign="04-18"))
    assert ids == ["a1"]


def test_task_campaign_falls_back_to_id_prefix(queue: Queue):
    t = Task.new(project="p", command="x", task_id="exp-2_pixel_seed_0007")
    assert t.campaign == "exp-2_pixel"


def test_task_campaign_prefers_explicit_field():
    t = Task.new(project="p", command="x", task_id="exp-2_pixel_seed_0007", campaign_id="explicit")
    assert t.campaign == "explicit"


def test_bump_increases_priority(queue: Queue):
    _mk(queue, "a1", priority=3)
    new = queue.bump("a1", delta=7)
    assert new == 10
    loaded = Task.from_yaml_path(queue.queued / "a1.yaml")
    assert loaded.priority == 10


def test_bump_raises_if_not_queued(queue: Queue):
    with pytest.raises(FileNotFoundError):
        queue.bump("nope", delta=5)


def test_list_by_project_queued_only_by_default(queue: Queue):
    _mk(queue, "a1", project="x")
    _mk(queue, "a2", project="x")
    _mk(queue, "b1", project="y")
    queue.claim("a1", worker="w0")
    tasks = queue.list_by_project("x")
    assert [t.id for t in tasks] == ["a2"]


def test_list_by_project_multiple_states(queue: Queue):
    _mk(queue, "a1", project="x")
    queue.claim("a1", worker="w0")
    _mk(queue, "a2", project="x")
    ids = sorted(t.id for t in queue.list_by_project("x", states=("queued", "running")))
    assert ids == ["a1", "a2"]


def test_list_recent_state_filter(queue: Queue):
    _mk(queue, "ok1", project="p")
    queue.claim("ok1", worker="w")
    queue.complete("ok1", 0)
    _mk(queue, "bad1", project="p")
    queue.claim("bad1", worker="w")
    queue.complete("bad1", 1)
    only_failed = [t.id for t in queue.list_recent(state="failed")]
    only_done = [t.id for t in queue.list_recent(state="done")]
    assert only_failed == ["bad1"]
    assert only_done == ["ok1"]


def test_exit_code_zero_nonzero_filters(queue: Queue):
    _mk(queue, "ok", project="p")
    queue.claim("ok", worker="w")
    queue.complete("ok", 0)
    _mk(queue, "bad", project="p")
    queue.claim("bad", worker="w")
    queue.complete("bad", 2)
    nz = [t.id for t in queue.list_recent(exit_code="nonzero")]
    z = [t.id for t in queue.list_recent(exit_code="zero")]
    assert nz == ["bad"]
    assert z == ["ok"]
