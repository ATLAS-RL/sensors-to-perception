"""Per-worker pause/resume + evict.

Mirrors the global PAUSED/DRAINING flag pattern but scoped to a single
worker. The daemon's _admit and _preempt skip paused workers; the
EVICT flag triggers SIGTERM-and-requeue for in-flight tasks on that
worker via _process_evict_requests.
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
        ),
        WorkerConfig(
            name="w1",
            ssh_host="w1",
            metrics_url="http://w1:8085/metrics",
            max_per_worker=2,
        ),
    ]
    config = Config(workers=workers, daemon=DaemonConfig(), projects={})
    q = Queue(tmp_path / "queue")
    d = Daemon(config, q)
    for w in workers:
        d.workers_status[w.name] = WorkerStatus(name=w.name, reachable=True, gpu_temp=50.0)
    return d


def test_worker_paused_reads_flag_file(daemon: Daemon):
    assert daemon.worker_paused("w0") is False
    daemon.pause_worker("w0")
    assert daemon.worker_paused("w0") is True
    # Other workers unaffected.
    assert daemon.worker_paused("w1") is False


def test_resume_worker_clears_flag(daemon: Daemon):
    daemon.pause_worker("w0")
    daemon.resume_worker("w0")
    assert daemon.worker_paused("w0") is False
    # Idempotent.
    daemon.resume_worker("w0")
    assert daemon.worker_paused("w0") is False


def test_pause_does_not_disturb_running(daemon: Daemon, tmp_path: Path):
    """Pause is admission-only; in-flight stays in self.running."""
    task = Task.new(project="p", command="x", task_id="t1")
    daemon.queue.enqueue(task)
    claimed = daemon.queue.claim("t1", "w0")
    daemon.running["t1"] = _Running(
        task=claimed,
        worker="w0",
        ssh_host="w0",
        supervisor_pid=1,
        started_monotonic=time.monotonic(),
    )
    daemon.pause_worker("w0")
    assert "t1" in daemon.running
    assert not supervisor_mod.cancel_requested(tmp_path, "t1")


def test_admit_skips_paused_worker(daemon: Daemon):
    """A queued task does not get admitted to a paused worker."""
    daemon.queue.enqueue(Task.new(project="p", command="x", task_id="q1", priority=10))
    daemon.pause_worker("w0")
    daemon.pause_worker("w1")
    daemon._admit()
    # Both workers paused → task stays in queued/.
    assert (daemon.queue.queued / "q1.yaml").exists()
    assert "q1" not in daemon.running


def test_evict_flag_requeues_in_flight(daemon: Daemon, tmp_path: Path):
    """Touching <name>.EVICT triggers SIGTERM-and-requeue for tasks on
    that worker; tasks on other workers are untouched."""
    # Task on w0 (target of evict) and task on w1 (control).
    for tid, worker in [("v0", "w0"), ("v1", "w1")]:
        daemon.queue.enqueue(Task.new(project="p", command="x", task_id=tid))
        claimed = daemon.queue.claim(tid, worker)
        daemon.running[tid] = _Running(
            task=claimed,
            worker=worker,
            ssh_host=worker,
            supervisor_pid=1,
            started_monotonic=time.monotonic(),
        )

    daemon.request_evict_worker("w0")
    daemon._process_evict_requests()

    # Victim got cancel signal + dropped from in-memory running view.
    assert supervisor_mod.cancel_requested(tmp_path, "v0")
    assert "v0" not in daemon.running
    # Control on w1 untouched.
    assert not supervisor_mod.cancel_requested(tmp_path, "v1")
    assert "v1" in daemon.running
    # EVICT flag consumed.
    assert not (daemon._workers_dir() / "w0.EVICT").exists()


def test_evict_flag_with_no_in_flight_is_noop(daemon: Daemon):
    """Eviction with nothing on the worker just consumes the flag silently."""
    daemon.request_evict_worker("w0")
    daemon._process_evict_requests()
    assert not (daemon._workers_dir() / "w0.EVICT").exists()


def test_paused_worker_is_not_a_preemption_host(daemon: Daemon, tmp_path: Path):
    """Even with high-priority queued work, _preempt won't dethrone tasks
    on a paused worker — the worker's slots aren't being made available."""
    # Low-priority task running on w0; w0 is paused.
    task = Task.new(project="p", command="x", task_id="low", priority=1)
    daemon.queue.enqueue(task)
    claimed = daemon.queue.claim("low", "w0")
    daemon.running["low"] = _Running(
        task=claimed,
        worker="w0",
        ssh_host="w0",
        supervisor_pid=1,
        started_monotonic=time.monotonic() - 600,  # past min_runtime
    )
    daemon.queue.enqueue(Task.new(project="p", command="x", task_id="high", priority=20))
    daemon.cfg.daemon.preemption_enabled = True
    daemon.cfg.daemon.preemption_min_gap = 5
    daemon.pause_worker("w0")
    daemon._preempt()
    # `low` must still be running — w0 is paused so it's not a viable host.
    assert "low" in daemon.running
    assert not supervisor_mod.cancel_requested(tmp_path, "low")
