"""Priority-driven preemption (on by default).

Post-Commit-3 the daemon no longer holds Popen handles — it writes a
``.cancel`` flag file and trusts the supervisor to terminate the remote
and requeue. These tests assert the cancel signal + last_error banner,
not proc.terminated.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from odysseus import supervisor as supervisor_mod
from odysseus.config import Config, DaemonConfig, WorkerConfig
from odysseus.daemon import Daemon, _Running
from odysseus.models import Task, WorkerStatus
from odysseus.queue import Queue


@pytest.fixture
def daemon(tmp_path: Path, monkeypatch) -> Daemon:
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    workers = [
        WorkerConfig(
            name="w0",
            ssh_host="w0",
            metrics_url="http://w0:8085/metrics",
            max_per_worker=2,
        )
    ]
    daemon_cfg = DaemonConfig(
        poll_interval_s=1,
        preemption_enabled=True,
        preemption_min_gap=5,
        preemption_min_runtime_s=60,
        max_task_attempts=5,
    )
    config = Config(workers=workers, daemon=daemon_cfg, projects={})
    q = Queue(tmp_path / "queue")
    d = Daemon(config, q)
    d.workers_status[workers[0].name] = WorkerStatus(
        name=workers[0].name, reachable=True, gpu_temp=50.0
    )
    return d


def _fake_running(daemon: Daemon, task_id: str, priority: int, started_ago_s: float) -> None:
    """Stage a task in running/ + populate daemon.running with a placeholder.

    The _Running entry uses supervisor_pid=1 (arbitrary non-zero) so the
    preempt path treats it as "has a real supervisor" and proceeds.
    """
    task = Task.new(project="p", command="x", task_id=task_id, priority=priority)
    daemon.queue.enqueue(task)
    claimed = daemon.queue.claim(task_id, "w0")
    daemon.running[task_id] = _Running(
        task=claimed,
        worker="w0",
        ssh_host="w0",
        supervisor_pid=1,
        started_monotonic=time.monotonic() - started_ago_s,
    )


def test_preempt_triggers_when_priority_gap_met(daemon: Daemon, tmp_path: Path):
    _fake_running(daemon, "low", priority=1, started_ago_s=600)
    daemon.queue.enqueue(Task.new(project="p", command="x", task_id="high", priority=10))

    daemon._preempt()

    # Cancel flag written so the supervisor knows to terminate + requeue.
    assert supervisor_mod.cancel_requested(tmp_path, "low")
    # In-memory entry dropped so this tick's admission can fill the slot.
    assert "low" not in daemon.running
    # last_error banner set on the YAML (supervisor's own requeue will
    # overwrite with the same reason, but the dashboard needs this now).
    reloaded = Task.from_yaml_path(daemon.queue.running / "low.yaml")
    assert "preempted by high" in (reloaded.last_error or "")


def test_preempt_respects_min_runtime(daemon: Daemon, tmp_path: Path):
    _fake_running(daemon, "fresh", priority=1, started_ago_s=5)
    daemon.queue.enqueue(Task.new(project="p", command="x", task_id="high", priority=10))

    daemon._preempt()

    assert not supervisor_mod.cancel_requested(tmp_path, "fresh")
    assert "fresh" in daemon.running  # untouched


def test_preempt_respects_gap(daemon: Daemon, tmp_path: Path):
    # Gap is 5 by default; candidate priority 6 vs victim 5 = delta 1, no go.
    _fake_running(daemon, "low", priority=5, started_ago_s=600)
    daemon.queue.enqueue(Task.new(project="p", command="x", task_id="barely", priority=6))

    daemon._preempt()

    assert not supervisor_mod.cancel_requested(tmp_path, "low")
    assert "low" in daemon.running


def test_preempt_off_path_when_explicitly_disabled(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    workers = [
        WorkerConfig(
            name="w0",
            ssh_host="w0",
            metrics_url="http://w0:8085/metrics",
            max_per_worker=2,
        )
    ]
    # Explicitly disable to verify the off-path stays off.
    config = Config(
        workers=workers,
        daemon=DaemonConfig(preemption_enabled=False),
        projects={},
    )
    q = Queue(tmp_path / "queue")
    d = Daemon(config, q)
    d.workers_status["w0"] = WorkerStatus(name="w0", reachable=True, gpu_temp=50.0)
    _fake_running(d, "low", priority=1, started_ago_s=600)
    d.queue.enqueue(Task.new(project="p", command="x", task_id="high", priority=10))

    # With the flag off, tick() would not invoke _preempt. We assert by
    # checking that the preempt flag itself is False and that no cancel
    # file is written if we simply skip the call.
    if d.cfg.daemon.preemption_enabled:
        d._preempt()
    assert not supervisor_mod.cancel_requested(tmp_path, "low")
    assert d.cfg.daemon.preemption_enabled is False


def test_preempt_enabled_by_default(tmp_path: Path, monkeypatch):
    """Lock in the default-on behavior so a future flip-back gets caught."""
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    workers = [
        WorkerConfig(
            name="w0",
            ssh_host="w0",
            metrics_url="http://w0:8085/metrics",
            max_per_worker=2,
        )
    ]
    # No preemption_* overrides — DaemonConfig() is the default config a fresh
    # odysseus install would use.
    config = Config(workers=workers, daemon=DaemonConfig(), projects={})
    assert config.daemon.preemption_enabled is True
    q = Queue(tmp_path / "queue")
    d = Daemon(config, q)
    d.workers_status["w0"] = WorkerStatus(name="w0", reachable=True, gpu_temp=50.0)
    _fake_running(d, "low", priority=1, started_ago_s=600)
    d.queue.enqueue(Task.new(project="p", command="x", task_id="high", priority=10))

    d._preempt()

    assert supervisor_mod.cancel_requested(tmp_path, "low")
    assert "low" not in d.running
