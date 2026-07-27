"""Active thermal relief — daemon sheds a running task when a worker overheats.

Two-stage model: the admission gate (``should_admit`` / ``max_{cpu,gpu}_temp_c``)
already blocks new work at the ceiling; ``_thermal_evict`` sheds a *running*
task only once the worker exceeds ceiling + ``thermal_eviction_margin_c``.
These tests assert the cancel signal + the in-memory slot release, mirroring
the preemption/eviction test style (the supervisor owns the actual requeue).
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

# Default ceiling 90 + default margin 5 → eviction threshold 95 °C.
HOT = 96.0  # over ceiling + margin → eviction
WARM = 91.0  # over admission ceiling, under margin → admission-throttle only
COOL = 50.0


@pytest.fixture
def daemon(tmp_path: Path, monkeypatch) -> Daemon:
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    workers = [
        WorkerConfig(
            name="w0", ssh_host="w0", metrics_url="http://w0:8085/metrics", max_per_worker=4
        )
    ]
    daemon_cfg = DaemonConfig(poll_interval_s=1)  # thermal-eviction defaults: on, +5, 60, 120
    config = Config(workers=workers, daemon=daemon_cfg, projects={})
    d = Daemon(config, Queue(tmp_path / "queue"))
    _set_temps(d, cpu=COOL, gpu=COOL)
    return d


def _set_temps(daemon: Daemon, *, cpu: float, gpu: float) -> None:
    daemon.workers_status["w0"] = WorkerStatus(
        name="w0", reachable=True, cpu_temp=cpu, gpu_temp=gpu
    )


def _fake_running(daemon: Daemon, task_id: str, *, started_ago_s: float, priority: int = 5) -> None:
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


def _evicted(tmp_path: Path, daemon: Daemon, task_id: str) -> bool:
    return supervisor_mod.cancel_requested(tmp_path, task_id) and task_id not in daemon.running


def test_gpu_over_margin_evicts(daemon: Daemon, tmp_path: Path):
    _fake_running(daemon, "t", started_ago_s=300)
    _set_temps(daemon, cpu=COOL, gpu=HOT)
    daemon._thermal_evict()
    assert _evicted(tmp_path, daemon, "t")


def test_cpu_over_margin_evicts(daemon: Daemon, tmp_path: Path):
    """CPU symmetry — the headline ask: a hot CPU sheds load too."""
    _fake_running(daemon, "t", started_ago_s=300)
    _set_temps(daemon, cpu=HOT, gpu=COOL)
    daemon._thermal_evict()
    assert _evicted(tmp_path, daemon, "t")


def test_over_ceiling_under_margin_does_not_evict(daemon: Daemon, tmp_path: Path):
    """Admission would be blocked at 91°C, but running work is left alone
    until ceiling + margin (95°C). The gentle band is preserved."""
    _fake_running(daemon, "t", started_ago_s=300)
    _set_temps(daemon, cpu=WARM, gpu=WARM)
    daemon._thermal_evict()
    assert not supervisor_mod.cancel_requested(tmp_path, "t")
    assert "t" in daemon.running


def test_fresh_task_is_immune(daemon: Daemon, tmp_path: Path):
    """A task running < thermal_eviction_min_runtime_s (60s) is not shed."""
    _fake_running(daemon, "t", started_ago_s=5)
    _set_temps(daemon, cpu=COOL, gpu=HOT)
    daemon._thermal_evict()
    assert not supervisor_mod.cancel_requested(tmp_path, "t")
    assert "t" in daemon.running


def test_newest_victim_chosen(daemon: Daemon, tmp_path: Path):
    """Least-progress policy: the most-recently-started eligible task goes."""
    _fake_running(daemon, "old", started_ago_s=600)
    _fake_running(daemon, "new", started_ago_s=120)
    _set_temps(daemon, cpu=COOL, gpu=HOT)
    daemon._thermal_evict()
    assert _evicted(tmp_path, daemon, "new")
    assert not supervisor_mod.cancel_requested(tmp_path, "old")
    assert "old" in daemon.running


def test_cooldown_blocks_second_eviction(daemon: Daemon, tmp_path: Path):
    """One eviction per worker, then cooldown — the second task survives the
    immediate next pass even though the worker is still hot."""
    _fake_running(daemon, "a", started_ago_s=600)
    _fake_running(daemon, "b", started_ago_s=300)
    _set_temps(daemon, cpu=COOL, gpu=HOT)
    daemon._thermal_evict()
    daemon._thermal_evict()  # within cooldown_s — no second shed
    shed = [t for t in ("a", "b") if supervisor_mod.cancel_requested(tmp_path, t)]
    assert len(shed) == 1


def test_disabled_is_noop(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    workers = [WorkerConfig(name="w0", ssh_host="w0", metrics_url="http://w0:8085/metrics")]
    cfg = DaemonConfig(poll_interval_s=1, thermal_eviction_enabled=False)
    d = Daemon(Config(workers=workers, daemon=cfg, projects={}), Queue(tmp_path / "queue"))
    _fake_running(d, "t", started_ago_s=300)
    _set_temps(d, cpu=HOT, gpu=HOT)
    d._thermal_evict()
    assert not supervisor_mod.cancel_requested(tmp_path, "t")
    assert "t" in d.running


def test_evicts_even_when_paused(daemon: Daemon, tmp_path: Path):
    """Hardware protection is independent of queue pause/drain state."""
    _fake_running(daemon, "t", started_ago_s=300)
    _set_temps(daemon, cpu=COOL, gpu=HOT)
    daemon.pause()
    daemon._thermal_evict()
    assert _evicted(tmp_path, daemon, "t")


def test_missing_temps_fail_open(daemon: Daemon, tmp_path: Path):
    """No temperature metric (watchman hiccup) must not trigger eviction."""
    _fake_running(daemon, "t", started_ago_s=300)
    daemon.workers_status["w0"] = WorkerStatus(name="w0", reachable=True)
    daemon._thermal_evict()
    assert not supervisor_mod.cancel_requested(tmp_path, "t")
    assert "t" in daemon.running
