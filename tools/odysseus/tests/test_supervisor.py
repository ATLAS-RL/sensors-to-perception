"""Tests for the per-task supervisor process.

Exercises:

* sidecar I/O round-trips (state / pidfile / cancel)
* ``pidfile_live`` against this process's own PID + a dead PID
* ``supervise()`` happy path — launch → monitor → complete(0)
* ``supervise()`` retryable-exit path — requeue with backoff
* ``supervise()`` cancel path — .cancel flag → terminate + requeue
* daemon integration: ``_refresh_running`` rebuilds ``self.running`` from
  supervisor state files AND survives "supervisor hasn't written state yet"
  by preserving the daemon-placeholder entry.

No real SSH ever happens — every call to ``runner.launch_remote`` is
replaced with a fake that yields a ``RemoteProc`` pointed at an
in-memory probe-sequence.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from odysseus import config as cfg
from odysseus import runner as runner_mod
from odysseus import supervisor as supervisor_mod
from odysseus.config import Config, DaemonConfig, WorkerConfig
from odysseus.daemon import Daemon, _Running
from odysseus.models import Task, TaskState
from odysseus.queue import Queue
from odysseus.supervisor import (
    SupervisorState,
    cancel_requested,
    cleanup_all,
    iter_states,
    pidfile_live,
    read_pidfile,
    read_state,
    request_cancel,
    supervise,
    write_pidfile,
    write_state,
)

# ---------------------------------------------------------------------------
# Sidecar I/O
# ---------------------------------------------------------------------------


def test_sidecar_roundtrip(tmp_path: Path):
    state = SupervisorState(
        task_id="t",
        worker="w",
        remote_pid=42,
        started_at="2026-04-19T10:00:00+00:00",
        supervisor_pid=12345,
    )
    write_state(tmp_path, state)
    assert read_state(tmp_path, "t") == state
    assert list(iter_states(tmp_path)) == [state]

    write_pidfile(tmp_path, "t", 99)
    assert read_pidfile(tmp_path, "t") == 99

    cleanup_all(tmp_path, "t")
    assert read_state(tmp_path, "t") is None
    assert read_pidfile(tmp_path, "t") is None


def test_pidfile_live_true_for_own_pid(tmp_path: Path):
    write_pidfile(tmp_path, "me", os.getpid())
    assert pidfile_live(tmp_path, "me") is True


def test_pidfile_live_false_for_dead_pid(tmp_path: Path):
    # PID 1 is init, always alive on POSIX — pick something definitely dead.
    # Using a huge number that cannot be a real PID on any reasonable system.
    write_pidfile(tmp_path, "ghost", 99999999)
    assert pidfile_live(tmp_path, "ghost") is False


def test_pidfile_live_false_when_missing(tmp_path: Path):
    assert pidfile_live(tmp_path, "absent") is False


def test_cancel_flag_roundtrip(tmp_path: Path):
    assert cancel_requested(tmp_path, "t") is False
    request_cancel(tmp_path, "t")
    assert cancel_requested(tmp_path, "t") is True
    cleanup_all(tmp_path, "t")
    assert cancel_requested(tmp_path, "t") is False


# ---------------------------------------------------------------------------
# supervise() integration — uses a stub launch_remote + scripted probe seq
# ---------------------------------------------------------------------------


class _FakeRemoteProc:
    """Duck-types runner.RemoteProc without any SSH traffic."""

    def __init__(self, task_id: str, worker: str, probe_sequence, disk_sequence=None):
        self.task_id = task_id
        self.worker = worker
        self.remote_pid = 4242
        self.log_path = Path("/dev/null")
        self._probes = list(probe_sequence)
        self._disk = list(disk_sequence) if disk_sequence else []
        self.terminate_calls: list[str] = []
        self.tail_stopped = False
        self.disk_probe_calls = 0

    def check_exit(self, *, timeout_s: float = 30.0):
        if self._probes:
            return self._probes.pop(0)
        return runner_mod.ProbeResult(kind="running")

    def check_disk_usage(self, paths=None, *, timeout_s: float = 30.0) -> int | None:
        self.disk_probe_calls += 1
        if self._disk:
            return self._disk.pop(0)
        return 0

    def terminate(self, signal: str = "TERM", timeout_s: float = 30.0) -> None:
        self.terminate_calls.append(signal)
        # Terminate nudges the next probe to exited/143 so the supervisor's
        # grace loop unwraps cleanly in tests.
        self._probes.insert(0, runner_mod.ProbeResult(kind="exited", exit_code=143))

    def stop_tail(self, timeout_s: float = 5.0) -> None:
        self.tail_stopped = True


@pytest.fixture
def prepared_home(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    return tmp_path


def _enqueue_and_claim(q: Queue, task_id: str) -> Task:
    t = Task.new(project="p", command="echo hi", task_id=task_id)
    q.enqueue(t)
    return q.claim(task_id, "w0")


def test_supervise_happy_path_complete_zero(prepared_home: Path, monkeypatch):
    q = Queue(cfg.queue_root())
    _enqueue_and_claim(q, "ok")

    fake = _FakeRemoteProc("ok", "w0", [runner_mod.ProbeResult(kind="exited", exit_code=0)])
    monkeypatch.setattr(supervisor_mod, "launch_remote", lambda **kw: fake)
    # Collapse the monitor loop's sleep so tests finish fast.
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda *_: None)

    rc = supervise("ok")
    assert rc == 0
    assert q.where("ok") == TaskState.DONE
    # Sidecars cleaned up.
    assert read_state(prepared_home, "ok") is None
    assert read_pidfile(prepared_home, "ok") is None


def test_supervise_nonzero_non_transient_goes_to_failed(prepared_home, monkeypatch):
    q = Queue(cfg.queue_root())
    _enqueue_and_claim(q, "fail")

    # App-level exit 1 — retry.classify marks non-transient → failed/.
    fake = _FakeRemoteProc("fail", "w0", [runner_mod.ProbeResult(kind="exited", exit_code=1)])
    monkeypatch.setattr(supervisor_mod, "launch_remote", lambda **kw: fake)
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda *_: None)

    supervise("fail")
    assert q.where("fail") == TaskState.FAILED


def test_supervise_transient_requeues(prepared_home, monkeypatch):
    q = Queue(cfg.queue_root())
    _enqueue_and_claim(q, "ssh_drop")

    # Exit 255 (SSH drop) → transient → requeue.
    fake = _FakeRemoteProc("ssh_drop", "w0", [runner_mod.ProbeResult(kind="exited", exit_code=255)])
    monkeypatch.setattr(supervisor_mod, "launch_remote", lambda **kw: fake)
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda *_: None)

    supervise("ssh_drop")
    assert q.where("ssh_drop") == TaskState.QUEUED
    reloaded = Task.from_yaml_path(q.queued / "ssh_drop.yaml")
    assert reloaded.attempts == 1


def test_supervise_lost_treated_as_ssh_drop(prepared_home, monkeypatch):
    q = Queue(cfg.queue_root())
    _enqueue_and_claim(q, "gone")

    fake = _FakeRemoteProc("gone", "w0", [runner_mod.ProbeResult(kind="lost")])
    monkeypatch.setattr(supervisor_mod, "launch_remote", lambda **kw: fake)
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda *_: None)

    supervise("gone")
    assert q.where("gone") == TaskState.QUEUED


def test_supervise_cancel_flag_terminates_and_requeues(prepared_home, monkeypatch):
    q = Queue(cfg.queue_root())
    _enqueue_and_claim(q, "cancelme")

    # Write cancel flag BEFORE supervise() starts so the monitor loop sees
    # it on its first iteration.
    request_cancel(prepared_home, "cancelme")

    fake = _FakeRemoteProc(
        "cancelme",
        "w0",
        # During the termination grace loop we need a non-running probe
        # so the loop short-circuits quickly. _FakeRemoteProc.terminate()
        # injects one automatically.
        [],
    )
    monkeypatch.setattr(supervisor_mod, "launch_remote", lambda **kw: fake)
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda *_: None)
    monkeypatch.setattr(supervisor_mod.time, "monotonic", lambda: 0.0)  # freeze so grace loop exits

    supervise("cancelme")
    # Task back in queued/ as transient (cancelled) — supervisor requeued
    # with attempts+1.
    assert q.where("cancelme") == TaskState.QUEUED
    assert "TERM" in fake.terminate_calls


def test_supervise_missing_task_yaml_aborts_cleanly(prepared_home):
    # No task in running/. supervise() should return 1 and clean up.
    rc = supervise("ghost")
    assert rc == 1


def test_supervise_launch_failure_requeues(prepared_home, monkeypatch):
    q = Queue(cfg.queue_root())
    _enqueue_and_claim(q, "bad_launch")

    def _raise(**kw):
        raise runner_mod.RemoteLaunchError("bad")

    monkeypatch.setattr(supervisor_mod, "launch_remote", _raise)
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda *_: None)

    supervise("bad_launch")
    assert q.where("bad_launch") == TaskState.QUEUED
    reloaded = Task.from_yaml_path(q.queued / "bad_launch.yaml")
    assert reloaded.attempts == 1
    assert reloaded.failure_class == "transient_ssh"


def test_supervise_per_project_max_attempts_abandons_first_drop(prepared_home, monkeypatch):
    """projects.p.max_task_attempts: 1 → first ssh-drop abandons immediately."""
    import yaml

    path = cfg.config_path()
    raw = yaml.safe_load(path.read_text()) or {}
    raw.setdefault("projects", {}).setdefault("p", {})["max_task_attempts"] = 1
    path.write_text(yaml.safe_dump(raw))

    q = Queue(cfg.queue_root())
    _enqueue_and_claim(q, "one_shot")

    fake = _FakeRemoteProc("one_shot", "w0", [runner_mod.ProbeResult(kind="exited", exit_code=255)])
    monkeypatch.setattr(supervisor_mod, "launch_remote", lambda **kw: fake)
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda *_: None)

    supervise("one_shot")

    # With the global default (3) this would have requeued; with the project
    # override (1) the first attempt counts as the cap and the task is failed/.
    assert q.where("one_shot") == TaskState.FAILED
    reloaded = Task.from_yaml_path(q.failed / "one_shot.yaml")
    assert reloaded.failure_class == "transient_ssh"


def test_supervise_persists_failure_class_on_traceback(prepared_home, monkeypatch):
    """A Python traceback in the log → failure_class=code_error in failed/."""
    q = Queue(cfg.queue_root())
    _enqueue_and_claim(q, "tb")
    # Pre-write the log tail the supervisor will read on _finalize.
    q.log_path("tb").write_text(
        "Traceback (most recent call last):\n  File 'a.py', line 3\nValueError: bad\n"
    )

    fake = _FakeRemoteProc("tb", "w0", [runner_mod.ProbeResult(kind="exited", exit_code=1)])
    monkeypatch.setattr(supervisor_mod, "launch_remote", lambda **kw: fake)
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda *_: None)

    supervise("tb")

    assert q.where("tb") == TaskState.FAILED
    reloaded = Task.from_yaml_path(q.failed / "tb.yaml")
    assert reloaded.failure_class == "code_error"


# ---------------------------------------------------------------------------
# Disk-quota probe — fires inside the monitor loop on a separate cadence
# ---------------------------------------------------------------------------


def _set_disk_quota(soft_gb: float, hard_gb: float, every_n_ticks: int = 1) -> None:
    """Tighten the daemon-wide disk_quota config so tests fire on tick 1."""
    import yaml

    path = cfg.config_path()
    raw = yaml.safe_load(path.read_text()) or {}
    daemon_block = raw.setdefault("daemon", {})
    daemon_block["disk_quota"] = {
        "soft_gb": soft_gb,
        "hard_gb": hard_gb,
        "probe_every_n_ticks": every_n_ticks,
        "probe_timeout_s": 5.0,
    }
    path.write_text(yaml.safe_dump(raw))


def test_supervise_disk_quota_hard_limit_terminates_and_abandons(prepared_home, monkeypatch):
    """22GB > hard=20GB → KILL, failed/, failure_class=disk_full, no retry."""
    _set_disk_quota(soft_gb=10.0, hard_gb=20.0, every_n_ticks=1)
    q = Queue(cfg.queue_root())
    _enqueue_and_claim(q, "fat")

    fake = _FakeRemoteProc(
        "fat",
        "w0",
        # Two RUNNING probes give the disk check a chance to fire after
        # ticks_since_disk_probe reaches probe_every_n_ticks=1.
        [
            runner_mod.ProbeResult(kind="running"),
            runner_mod.ProbeResult(kind="running"),
        ],
        disk_sequence=[22 * 1_000_000_000],
    )
    monkeypatch.setattr(supervisor_mod, "launch_remote", lambda **kw: fake)
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda *_: None)

    supervise("fat")

    assert q.where("fat") == TaskState.FAILED
    reloaded = Task.from_yaml_path(q.failed / "fat.yaml")
    assert reloaded.failure_class == "disk_full"
    assert reloaded.peak_disk_bytes == 22 * 1_000_000_000
    assert "KILL" in fake.terminate_calls


def test_supervise_disk_quota_soft_limit_warns_without_kill(prepared_home, monkeypatch):
    """12GB > soft=10GB but < hard=20GB → log + notify, no terminate."""
    _set_disk_quota(soft_gb=10.0, hard_gb=20.0, every_n_ticks=1)
    q = Queue(cfg.queue_root())
    _enqueue_and_claim(q, "warm")

    notif_calls: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        supervisor_mod.notifications_mod,
        "dispatch",
        lambda event, payload, _cfg: notif_calls.append((event, payload)),
    )

    fake = _FakeRemoteProc(
        "warm",
        "w0",
        # One probe over soft, then exited cleanly so the test ends.
        [
            runner_mod.ProbeResult(kind="running"),
            runner_mod.ProbeResult(kind="exited", exit_code=0),
        ],
        disk_sequence=[12 * 1_000_000_000],
    )
    monkeypatch.setattr(supervisor_mod, "launch_remote", lambda **kw: fake)
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda *_: None)

    supervise("warm")

    assert q.where("warm") == TaskState.DONE
    assert "KILL" not in fake.terminate_calls
    assert any(event == "disk_quota_warning" for event, _ in notif_calls)
    reloaded = Task.from_yaml_path(q.done / "warm.yaml")
    assert reloaded.peak_disk_bytes == 12 * 1_000_000_000


def test_supervise_disk_quota_probe_failure_does_not_kill(prepared_home, monkeypatch):
    """check_disk_usage→None must leave the task running (fail open)."""
    _set_disk_quota(soft_gb=10.0, hard_gb=20.0, every_n_ticks=1)
    q = Queue(cfg.queue_root())
    _enqueue_and_claim(q, "ghost")

    fake = _FakeRemoteProc(
        "ghost",
        "w0",
        [
            runner_mod.ProbeResult(kind="running"),
            runner_mod.ProbeResult(kind="exited", exit_code=0),
        ],
        disk_sequence=[None],
    )
    monkeypatch.setattr(supervisor_mod, "launch_remote", lambda **kw: fake)
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda *_: None)

    supervise("ghost")

    assert q.where("ghost") == TaskState.DONE
    assert "KILL" not in fake.terminate_calls


def test_supervise_disk_quota_disabled_skips_probe(prepared_home, monkeypatch):
    """hard_gb=0 means disabled — supervisor must never call check_disk_usage."""
    _set_disk_quota(soft_gb=10.0, hard_gb=0.0, every_n_ticks=1)
    q = Queue(cfg.queue_root())
    _enqueue_and_claim(q, "off")

    fake = _FakeRemoteProc(
        "off",
        "w0",
        [
            runner_mod.ProbeResult(kind="running"),
            runner_mod.ProbeResult(kind="running"),
            runner_mod.ProbeResult(kind="exited", exit_code=0),
        ],
    )
    monkeypatch.setattr(supervisor_mod, "launch_remote", lambda **kw: fake)
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda *_: None)

    supervise("off")

    assert q.where("off") == TaskState.DONE
    assert fake.disk_probe_calls == 0


# ---------------------------------------------------------------------------
# WandB progress polling — _monitor side path
# ---------------------------------------------------------------------------


def _write_progress_cfg(project: str, cfg_block: dict) -> None:
    """Inject a ``progress`` block into the project config on disk.

    The supervisor reloads config from disk inside ``supervise()``, so
    writing the YAML before invoking it is the realistic way to exercise
    the per-project key resolution path.
    """
    import yaml

    path = cfg.config_path()
    raw = yaml.safe_load(path.read_text()) or {}
    raw.setdefault("projects", {}).setdefault(project, {})["progress"] = cfg_block
    path.write_text(yaml.safe_dump(raw))


def test_supervise_polls_wandb_progress_when_configured(prepared_home, monkeypatch):
    from odysseus.wandb_progress import Progress

    q = Queue(cfg.queue_root())
    _enqueue_and_claim(q, "with_progress")
    # Pre-stamp the WandB URL — in production _on_wandb_url does this from
    # the drain thread, which the fake RemoteProc doesn't exercise.
    q.update_task("with_progress", wandb_run_url="https://wandb.ai/o/p/runs/abc")
    _write_progress_cfg("p", {"total_key": "max", "step_key": "_step", "runtime_key": "_runtime"})

    fetch_calls: list[tuple[str | None, dict]] = []

    def _stub_fetch(url, project_cfg):
        fetch_calls.append((url, dict(project_cfg)))
        return Progress(step=42, total=100, runtime_s=10.0)

    monkeypatch.setattr(supervisor_mod.wandb_progress, "fetch_progress", _stub_fetch)

    # First probe: running → triggers a progress poll.
    # Second probe: exited(0) → supervisor finalises to done/.
    fake = _FakeRemoteProc(
        "with_progress",
        "w0",
        [
            runner_mod.ProbeResult(kind="running"),
            runner_mod.ProbeResult(kind="exited", exit_code=0),
        ],
    )
    monkeypatch.setattr(supervisor_mod, "launch_remote", lambda **kw: fake)
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda *_: None)

    rc = supervise("with_progress")
    assert rc == 0
    assert fetch_calls, "fetch_progress should have been invoked at least once"
    assert fetch_calls[0][0] == "https://wandb.ai/o/p/runs/abc"
    assert fetch_calls[0][1]["total_key"] == "max"

    done = Task.from_yaml_path(q.done / "with_progress.yaml")
    assert done.progress_step == 42
    assert done.progress_total == 100
    assert done.progress_runtime_s == 10.0
    assert done.progress_updated_at is not None


def test_supervise_skips_wandb_poll_when_no_progress_cfg(prepared_home, monkeypatch):
    q = Queue(cfg.queue_root())
    _enqueue_and_claim(q, "no_cfg")
    q.update_task("no_cfg", wandb_run_url="https://wandb.ai/o/p/runs/abc")
    # Note: no _write_progress_cfg call — project "p" has no progress block.

    fetch_calls: list = []

    def _stub_fetch(url, project_cfg):
        fetch_calls.append((url, project_cfg))
        return None

    monkeypatch.setattr(supervisor_mod.wandb_progress, "fetch_progress", _stub_fetch)

    fake = _FakeRemoteProc(
        "no_cfg",
        "w0",
        [
            runner_mod.ProbeResult(kind="running"),
            runner_mod.ProbeResult(kind="exited", exit_code=0),
        ],
    )
    monkeypatch.setattr(supervisor_mod, "launch_remote", lambda **kw: fake)
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda *_: None)

    supervise("no_cfg")

    assert (
        fetch_calls == []
    ), "fetch_progress must not be invoked when the project has no progress block"


def test_supervise_tolerates_wandb_fetch_exceptions(prepared_home, monkeypatch):
    """A throwing poller must not break cancel-detection or exit-probing."""
    q = Queue(cfg.queue_root())
    _enqueue_and_claim(q, "boom")
    q.update_task("boom", wandb_run_url="https://wandb.ai/o/p/runs/abc")
    _write_progress_cfg("p", {"total_key": "max"})

    def _boom(*_a, **_k):
        raise RuntimeError("nope")

    monkeypatch.setattr(supervisor_mod.wandb_progress, "fetch_progress", _boom)

    fake = _FakeRemoteProc(
        "boom",
        "w0",
        [
            runner_mod.ProbeResult(kind="running"),
            runner_mod.ProbeResult(kind="exited", exit_code=0),
        ],
    )
    monkeypatch.setattr(supervisor_mod, "launch_remote", lambda **kw: fake)
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda *_: None)

    rc = supervise("boom")
    assert rc == 0
    assert q.where("boom") == TaskState.DONE
    done = Task.from_yaml_path(q.done / "boom.yaml")
    assert done.progress_step is None  # no progress recorded since the poll threw


# ---------------------------------------------------------------------------
# Daemon × supervisor integration — _refresh_running
# ---------------------------------------------------------------------------


@pytest.fixture
def daemon(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    workers = [
        WorkerConfig(
            name="w0",
            ssh_host="w0",
            metrics_url="http://w0:8085/metrics",
            max_per_worker=2,
        ),
    ]
    config = Config(
        workers=workers,
        daemon=DaemonConfig(poll_interval_s=1, max_task_attempts=3),
        projects={},
    )
    q = Queue(tmp_path / "queue")
    return Daemon(config, q)


def test_refresh_running_rebuilds_from_live_sidecars(daemon, tmp_path):
    # Stage a task in running/ + sidecar + live pidfile (our own pid).
    task = Task.new(project="p", command="x", task_id="live")
    daemon.queue.enqueue(task)
    daemon.queue.claim(task.id, "w0")
    write_state(
        tmp_path,
        SupervisorState(
            task_id="live",
            worker="w0",
            remote_pid=1,
            started_at="2026-04-19T09:00:00+00:00",
            supervisor_pid=os.getpid(),  # guaranteed alive
        ),
    )
    write_pidfile(tmp_path, "live", os.getpid())

    daemon._refresh_running()

    assert "live" in daemon.running
    r = daemon.running["live"]
    assert r.worker == "w0"
    assert r.supervisor_pid == os.getpid()


def test_refresh_running_preserves_daemon_placeholder(daemon, tmp_path):
    # The daemon has just spawned a supervisor (no sidecar yet) and stashed
    # a placeholder with supervisor_pid=0. _refresh_running must keep the
    # placeholder so the current tick's slot accounting stays correct.
    task = Task.new(project="p", command="x", task_id="pending")
    daemon.queue.enqueue(task)
    claimed = daemon.queue.claim(task.id, "w0")
    daemon.running["pending"] = _Running(
        task=claimed,
        worker="w0",
        ssh_host="w0",
        supervisor_pid=0,  # placeholder marker
        started_monotonic=0.0,
    )

    daemon._refresh_running()

    assert "pending" in daemon.running
    assert daemon.running["pending"].supervisor_pid == 0


def test_refresh_running_stale_sweep_for_dead_supervisor(daemon, tmp_path, monkeypatch):
    task = Task.new(project="p", command="x", task_id="orphan")
    daemon.queue.enqueue(task)
    daemon.queue.claim(task.id, "w0")
    write_state(
        tmp_path,
        SupervisorState(
            task_id="orphan",
            worker="w0",
            remote_pid=1,
            started_at="2026-04-19T09:00:00+00:00",
            supervisor_pid=99999999,  # dead
        ),
    )
    # No pidfile written → pidfile_live is False.

    # Probe reports LOST (genuinely-gone remote) and the SSH terminate is a
    # no-op; both go through the same stubbed subprocess.run. A still-running
    # remote would be re-adopted instead (see test_readoption.py).
    import subprocess as sp

    monkeypatch.setattr(
        sp,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout="LOST", stderr=""),
    )

    daemon._refresh_running()

    assert daemon.queue.where("orphan") == TaskState.QUEUED
    # Sidecar cleaned.
    assert read_state(tmp_path, "orphan") is None


def test_refresh_running_drops_orphan_sidecar_when_task_gone(daemon, tmp_path):
    # Task moved out of running/ (e.g. supervisor finalised it and just
    # hadn't yet removed its sidecar when we scanned). Refresh must not
    # resurrect the task — just clean up the sidecar.
    write_state(
        tmp_path,
        SupervisorState(
            task_id="finalised",
            worker="w0",
            remote_pid=1,
            started_at="t",
            supervisor_pid=os.getpid(),
        ),
    )
    write_pidfile(tmp_path, "finalised", os.getpid())

    daemon._refresh_running()

    assert "finalised" not in daemon.running
    assert read_state(tmp_path, "finalised") is None
