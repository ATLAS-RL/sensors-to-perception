"""Unit tests for the shared enqueue service used by both CLI and web."""

import pytest

from odysseus import config as cfg
from odysseus import enqueue_service
from odysseus.models import Constraints, Task
from odysseus.queue import Queue


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    q = Queue(cfg.queue_root())
    return q, cfg.load_config()


def test_parse_seed_range_handles_mix_of_ranges_and_singletons():
    assert enqueue_service.parse_seed_range("0-3") == [0, 1, 2, 3]
    assert enqueue_service.parse_seed_range("0,1,2") == [0, 1, 2]
    assert enqueue_service.parse_seed_range("0,3-5,9") == [0, 3, 4, 5, 9]
    assert enqueue_service.parse_seed_range("") == []
    assert enqueue_service.parse_seed_range("  7  ") == [7]


def test_project_constraints_default_empty(env):
    _, config = env
    c = enqueue_service.project_constraints(config, "p", None)
    assert isinstance(c, Constraints)
    assert c.exclude_workers == []
    assert c.device is None


def test_enqueue_one_creates_task_with_full_constraints(env):
    queue, config = env
    result = enqueue_service.enqueue_one(
        queue,
        config,
        project="exp-X",
        command="echo hi",
        priority=7,
        device="cuda",
        name="my-task",
        description="testing the service",
        exclude_workers=("ivantha-worker-1",),
        prefer_worker="ivantha-worker-0",
        requires=("a100",),
        min_gpu_mb=8000,
        depends_on=("parent-1",),
        skip_validation=True,
    )
    assert result.ok
    assert result.task_id is not None
    on_disk = Task.from_yaml_path(queue.queued / f"{result.task_id}.yaml")
    assert on_disk.priority == 7
    assert on_disk.constraints.device == "cuda"
    assert on_disk.constraints.prefer_worker == "ivantha-worker-0"
    assert on_disk.constraints.exclude_workers == ["ivantha-worker-1"]
    assert on_disk.constraints.requires == ["a100"]
    assert on_disk.constraints.min_gpu_mem_mb == 8000
    assert on_disk.depends_on == ["parent-1"]
    assert on_disk.name == "my-task"
    assert on_disk.description == "testing the service"


def test_enqueue_one_dedup_returns_error_with_existing_id(env):
    queue, config = env
    first = enqueue_service.enqueue_one(
        queue,
        config,
        project="p",
        command="echo same",
        skip_validation=True,
        dedup=True,
    )
    assert first.ok
    second = enqueue_service.enqueue_one(
        queue,
        config,
        project="p",
        command="echo same",
        skip_validation=True,
        dedup=True,
    )
    assert not second.ok
    assert second.duplicate_of == first.task_id
    assert "duplicate" in (second.error or "").lower()


def test_enqueue_seeds_dry_run_returns_commands_without_writing(env):
    queue, config = env
    before = len(list(queue.queued.glob("*.yaml")))
    result = enqueue_service.enqueue_seeds(
        queue,
        config,
        project="p",
        condition="baseline",
        seeds=[0, 1, 2],
        dry_run=True,
    )
    assert len(result.commands) == 3
    assert result.queued_ids == []
    after = len(list(queue.queued.glob("*.yaml")))
    assert before == after  # nothing written


def test_enqueue_seeds_writes_one_task_per_seed(env):
    queue, config = env
    result = enqueue_service.enqueue_seeds(
        queue,
        config,
        project="p",
        condition="baseline",
        seeds=[0, 1, 2],
        skip_validation=True,
    )
    assert len(result.queued_ids) == 3
    for s in (0, 1, 2):
        tid = f"p_baseline_seed_{s:04d}"
        assert tid in result.queued_ids
        assert (queue.queued / f"{tid}.yaml").exists()


def test_enqueue_seeds_skips_existing_task_ids(env):
    queue, config = env
    # Pre-existing task with the deterministic id format.
    queue.enqueue(
        Task.new(
            project="p",
            command="placeholder",
            task_id="p_baseline_seed_0001",
        )
    )
    result = enqueue_service.enqueue_seeds(
        queue,
        config,
        project="p",
        condition="baseline",
        seeds=[0, 1, 2],
        skip_validation=True,
    )
    assert "p_baseline_seed_0001" in result.skipped_ids
    assert "p_baseline_seed_0000" in result.queued_ids
    assert "p_baseline_seed_0002" in result.queued_ids


def test_enqueue_seeds_applies_name_and_description_templates(env):
    queue, config = env
    result = enqueue_service.enqueue_seeds(
        queue,
        config,
        project="p",
        condition="b",
        seeds=[0, 1],
        name_template="run-{condition}-{seed}",
        description_template="seed {seed} of condition {condition}",
        skip_validation=True,
    )
    assert len(result.queued_ids) == 2
    t0 = Task.from_yaml_path(queue.queued / "p_b_seed_0000.yaml")
    assert t0.name == "run-b-0"
    assert t0.description == "seed 0 of condition b"


def test_enqueue_seeds_uses_cmd_template_when_provided(env):
    queue, config = env
    result = enqueue_service.enqueue_seeds(
        queue,
        config,
        project="p",
        condition="baseline",
        seeds=[5],
        cmd_template="myrunner --seed {seed} --condition {condition}",
        skip_validation=True,
    )
    assert len(result.queued_ids) == 1
    t = Task.from_yaml_path(queue.queued / "p_baseline_seed_0005.yaml")
    assert t.command == "myrunner --seed 5 --condition baseline"


def test_enqueue_seeds_default_command_uses_phase_script(env):
    queue, config = env
    result = enqueue_service.enqueue_seeds(
        queue,
        config,
        project="p",
        condition="b",
        seeds=[0],
        script="phase2",
        skip_validation=True,
    )
    assert len(result.queued_ids) == 1
    t = Task.from_yaml_path(queue.queued / "p_b_seed_0000.yaml")
    assert "scripts/run_phase2.py" in t.command
    assert "seed=0" in t.command
    assert "condition=b" in t.command


def test_enqueue_seeds_dry_run_marks_existing_as_skipped(env):
    queue, config = env
    queue.enqueue(Task.new(project="p", command="x", task_id="p_b_seed_0001"))
    result = enqueue_service.enqueue_seeds(
        queue,
        config,
        project="p",
        condition="b",
        seeds=[0, 1, 2],
        dry_run=True,
    )
    assert len(result.commands) == 3
    skipped_rows = [c for c in result.commands if c.skipped]
    assert len(skipped_rows) == 1
    assert skipped_rows[0].task_id == "p_b_seed_0001"
    assert "already" in (skipped_rows[0].reason or "").lower()
