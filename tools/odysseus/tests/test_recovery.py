"""Worker crash detection + auto-recovery scenarios.

Post-Commit-3 the daemon no longer reaps subprocesses — supervisors own
that path. The daemon's remaining recovery responsibilities are:

* Orphan sweep: when a worker flips DOWN, request-cancel every supervisor
  on that worker (supervisor terminates remote + requeues).
* DOWN→UP recovery: requeue failed/ tasks whose exit_code looks like an
  SSH drop.
* max_task_attempts: the supervisor's own requeue path enforces this; the
  daemon's _requeue_or_abandon also enforces it for orphan-sweep-triggered
  paths.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from odysseus import supervisor as supervisor_mod
from odysseus.config import Config, DaemonConfig, WorkerConfig
from odysseus.daemon import Daemon, _Running
from odysseus.models import Task, TaskState, WorkerHealth, WorkerStatus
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
        ),
        WorkerConfig(
            name="w1",
            ssh_host="w1",
            metrics_url="http://w1:8085/metrics",
            max_per_worker=2,
        ),
    ]
    daemon_cfg = DaemonConfig(
        poll_interval_s=1,
        down_after_fails=2,
        ssh_probe_timeout_s=1,
        max_task_attempts=3,
    )
    config = Config(workers=workers, daemon=daemon_cfg, projects={})
    q = Queue(tmp_path / "queue")
    return Daemon(config, q)


def _enqueue_running_on(daemon: Daemon, worker: str, task_id: str = "t1") -> None:
    task = Task.new(project="p", command="echo hi", task_id=task_id)
    daemon.queue.enqueue(task)
    claimed = daemon.queue.claim(task.id, worker)
    daemon.running[task.id] = _Running(
        task=claimed,
        worker=worker,
        ssh_host=worker,
        supervisor_pid=1,
        started_monotonic=time.monotonic(),
    )


def _set_worker_status(daemon: Daemon, name: str, reachable: bool) -> None:
    daemon.workers_status[name] = (
        WorkerStatus(name=name, reachable=True, gpu_temp=50.0)
        if reachable
        else WorkerStatus.unreachable(name)
    )


def _mark_down(daemon: Daemon, worker: str) -> None:
    """Simulate enough unreachable ticks to push the worker into DOWN state."""
    for _ in range(daemon.cfg.daemon.down_after_fails):
        _set_worker_status(daemon, worker, reachable=False)
        daemon.consecutive_fails[worker] = daemon.consecutive_fails.get(worker, 0) + 1
    daemon.worker_health[worker] = WorkerHealth.DOWN


def test_orphan_sweep_requests_cancel_when_worker_goes_down(daemon: Daemon, tmp_path):
    _enqueue_running_on(daemon, "w0", task_id="t1")
    _mark_down(daemon, "w0")

    daemon._orphan_sweep()

    # Daemon writes a cancel flag; supervisor is responsible for terminating
    # the remote and requeuing. In the test there's no real supervisor, so
    # the task stays in running/ — the unit under test is just the signal.
    assert supervisor_mod.cancel_requested(tmp_path, "t1")


def test_recovery_sweep_requeues_ssh_dropped_failed_task(daemon: Daemon):
    # Task that failed with exit 255 on w0 while w0 was down.
    task = Task.new(project="p", command="c", task_id="recov")
    daemon.queue.enqueue(task)
    daemon.queue.claim(task.id, "w0")
    daemon.queue.complete(task.id, 255)
    assert daemon.queue.where("recov") == TaskState.FAILED

    daemon._recover_on_up({"w0"})

    assert daemon.queue.where("recov") == TaskState.QUEUED
    reloaded = Task.from_yaml_path(daemon.queue.queued / "recov.yaml")
    assert reloaded.attempts == 1


def test_recovery_sweep_ignores_non_ssh_failures(daemon: Daemon):
    # Exit code 1 (app-level failure) should stay in failed/.
    task = Task.new(project="p", command="c", task_id="app_fail")
    daemon.queue.enqueue(task)
    daemon.queue.claim(task.id, "w0")
    daemon.queue.complete(task.id, 1)

    daemon._recover_on_up({"w0"})

    assert daemon.queue.where("app_fail") == TaskState.FAILED


def test_down_threshold_requires_multiple_fails(daemon: Daemon, tmp_path):
    # One failed probe shouldn't mark the worker DOWN.
    _enqueue_running_on(daemon, "w0", task_id="hiccup")
    _set_worker_status(daemon, "w0", reachable=False)
    daemon.consecutive_fails["w0"] = 1
    assert daemon.worker_health["w0"] == WorkerHealth.UP

    daemon._orphan_sweep()

    assert not supervisor_mod.cancel_requested(tmp_path, "hiccup")
    assert daemon.queue.where("hiccup") == TaskState.RUNNING


def test_stale_supervisor_sweep_terminates_remote_and_requeues(
    daemon: Daemon, tmp_path, monkeypatch
):
    """Dead supervisor + a genuinely-gone remote (probe ``LOST``) → stale-sweep
    best-effort terminates via SSH and requeues as transient.

    (A still-running remote is re-adopted instead; see test_readoption.py.)"""
    # Stage: task in running/ + orphan state sidecar (no pidfile).
    task = Task.new(project="p", command="c", task_id="orphaned")
    daemon.queue.enqueue(task)
    daemon.queue.claim(task.id, "w0")
    supervisor_mod.write_state(
        tmp_path,
        supervisor_mod.SupervisorState(
            task_id="orphaned",
            worker="w0",
            remote_pid=1,
            started_at="2026-04-19T09:00:00+00:00",
            supervisor_pid=99999999,  # unlikely-live PID
        ),
    )

    # Probe reports LOST (no live pid, no exit file) and the SSH terminate is a
    # no-op — both go through the same stubbed subprocess.run.
    import subprocess as sp

    monkeypatch.setattr(
        sp,
        "run",
        lambda *a, **k: type("R", (), {"returncode": 0, "stdout": "LOST", "stderr": ""})(),
    )

    daemon._refresh_running()

    # Stale sweep moved the task back to queued/ and cleaned the sidecar.
    assert daemon.queue.where("orphaned") == TaskState.QUEUED
    assert list(supervisor_mod.iter_states(tmp_path)) == []
