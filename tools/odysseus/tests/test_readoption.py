"""Re-adoption of orphaned remote tasks after a supervisor death.

A Mac reboot kills every Mac-side supervisor but leaves the detached remote
work running on the worker. The daemon's stale-supervisor handler must probe
the remote and re-adopt it (spawn a fresh supervisor that re-attaches) instead
of unconditionally killing + requeuing. See
``docs/superpowers/specs/2026-06-21-survive-mac-reboot-readoption-design.md``.

No real SSH ever happens — the probe and spawn boundaries are faked.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from odysseus import config as cfg
from odysseus import daemon as daemon_mod
from odysseus import runner as runner_mod
from odysseus import supervisor as supervisor_mod
from odysseus.config import Config, DaemonConfig, WorkerConfig
from odysseus.daemon import Daemon
from odysseus.models import Task, TaskState
from odysseus.queue import Queue
from odysseus.runner import ProbeResult

# ---------------------------------------------------------------------------
# runner.probe_remote — one-shot status probe usable without a RemoteProc
# ---------------------------------------------------------------------------


def _patch_probe_stdout(monkeypatch, *, returncode: int, stdout: str) -> None:
    monkeypatch.setattr(
        runner_mod.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=returncode, stdout=stdout, stderr=""),
    )


def test_probe_remote_running(monkeypatch):
    _patch_probe_stdout(monkeypatch, returncode=0, stdout="RUNNING\n")
    assert runner_mod.probe_remote("w0", "t").kind == "running"


def test_probe_remote_exited_carries_code(monkeypatch):
    _patch_probe_stdout(monkeypatch, returncode=0, stdout="EXIT=0\n")
    res = runner_mod.probe_remote("w0", "t")
    assert res.kind == "exited"
    assert res.exit_code == 0


def test_probe_remote_lost(monkeypatch):
    _patch_probe_stdout(monkeypatch, returncode=0, stdout="LOST\n")
    assert runner_mod.probe_remote("w0", "t").kind == "lost"


def test_probe_remote_inconclusive_on_garbled_output(monkeypatch):
    _patch_probe_stdout(monkeypatch, returncode=0, stdout="")
    assert runner_mod.probe_remote("w0", "t").kind == "probe_failed"


def test_probe_remote_inconclusive_on_ssh_failure(monkeypatch):
    _patch_probe_stdout(monkeypatch, returncode=255, stdout="")
    assert runner_mod.probe_remote("w0", "t").kind == "probe_failed"


# ---------------------------------------------------------------------------
# runner.attach_remote — re-attach a tail to an already-running remote
# ---------------------------------------------------------------------------


class _NoopPopen:
    def __init__(self, *a, **k):
        self.stdout = iter(())

    def poll(self):
        return None

    def terminate(self):
        pass

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


def test_attach_remote_tails_from_end_and_keeps_remote_pid(tmp_path: Path, monkeypatch):
    captured: dict[str, object] = {}

    def _fake_build_tail(worker, task_id, *, from_start=True):
        captured["from_start"] = from_start
        return ["ssh", worker, "tail"]

    monkeypatch.setattr(runner_mod, "build_tail_command", _fake_build_tail)
    monkeypatch.setattr(runner_mod.subprocess, "Popen", _NoopPopen)

    rp = runner_mod.attach_remote(
        task_id="t",
        worker="w0",
        remote_pid=4242,
        log_path=tmp_path / "logs" / "t.log",
    )

    # Re-attach must NOT re-dump the whole remote log on every reboot.
    assert captured["from_start"] is False
    assert rp.remote_pid == 4242
    assert rp.worker == "w0"


# ---------------------------------------------------------------------------
# daemon._handle_stale_supervisor — probe, then decide
# ---------------------------------------------------------------------------


@pytest.fixture
def daemon(tmp_path: Path, monkeypatch) -> Daemon:
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    workers = [
        WorkerConfig(
            name="w0", ssh_host="w0", metrics_url="http://w0:8085/metrics", max_per_worker=2
        ),
    ]
    daemon_cfg = DaemonConfig(
        poll_interval_s=1, down_after_fails=2, ssh_probe_timeout_s=1, max_task_attempts=3
    )
    config = Config(workers=workers, daemon=daemon_cfg, projects={})
    return Daemon(config, Queue(tmp_path / "queue"))


def _stage_orphan(
    daemon: Daemon, home: Path, *, task_id: str = "orphan", frozen: bool = False
) -> None:
    """A claimed task whose supervisor is dead (state sidecar, no live pidfile)."""
    task = Task.new(project="p", command="echo hi", task_id=task_id)
    daemon.queue.enqueue(task)
    daemon.queue.claim(task.id, "w0")
    supervisor_mod.write_state(
        home,
        supervisor_mod.SupervisorState(
            task_id=task_id,
            worker="w0",
            remote_pid=4242,
            started_at="2026-06-21T09:00:00+00:00",
            supervisor_pid=99999999,  # unlikely-live PID -> stale
            frozen=frozen,
        ),
    )


def _record_spawns(monkeypatch) -> list[dict]:
    calls: list[dict] = []

    def _fake_spawn(task_id, *, adopt=False, wait_for_pidfile_s=5.0):
        calls.append({"task_id": task_id, "adopt": adopt})
        return SimpleNamespace(pid=12345)

    monkeypatch.setattr(supervisor_mod, "spawn_supervisor", _fake_spawn)
    return calls


def test_stale_running_remote_is_readopted(daemon: Daemon, tmp_path, monkeypatch):
    _stage_orphan(daemon, tmp_path)
    spawns = _record_spawns(monkeypatch)
    monkeypatch.setattr(daemon_mod, "probe_remote", lambda *a, **k: ProbeResult(kind="running"))

    daemon._refresh_running()

    assert spawns == [{"task_id": "orphan", "adopt": True}]
    assert daemon.queue.where("orphan") == TaskState.RUNNING  # not killed, not requeued
    assert "orphan" in daemon.running  # slot still accounted this tick


def test_stale_exited_remote_is_readopted_not_rerun(daemon: Daemon, tmp_path, monkeypatch):
    _stage_orphan(daemon, tmp_path)
    spawns = _record_spawns(monkeypatch)
    monkeypatch.setattr(
        daemon_mod, "probe_remote", lambda *a, **k: ProbeResult(kind="exited", exit_code=0)
    )

    daemon._refresh_running()

    # An adopt supervisor is spawned to finalize from the real exit code;
    # the daemon does NOT requeue (no rerun).
    assert spawns == [{"task_id": "orphan", "adopt": True}]
    assert daemon.queue.where("orphan") == TaskState.RUNNING


def test_stale_inconclusive_probe_leaves_task_running(daemon: Daemon, tmp_path, monkeypatch):
    _stage_orphan(daemon, tmp_path)
    spawns = _record_spawns(monkeypatch)
    monkeypatch.setattr(
        daemon_mod, "probe_remote", lambda *a, **k: ProbeResult(kind="probe_failed")
    )

    daemon._refresh_running()

    # Worker unreachable: never kill (would risk a duplicate run). Re-probe next tick.
    assert spawns == []
    assert daemon.queue.where("orphan") == TaskState.RUNNING
    assert list(supervisor_mod.iter_states(tmp_path)) != []  # state kept for re-probe


def test_stale_lost_remote_terminates_and_requeues(daemon: Daemon, tmp_path, monkeypatch):
    _stage_orphan(daemon, tmp_path)
    spawns = _record_spawns(monkeypatch)
    monkeypatch.setattr(daemon_mod, "probe_remote", lambda *a, **k: ProbeResult(kind="lost"))
    # Fake the SSH terminate so no real ssh runs.
    monkeypatch.setattr(
        daemon_mod.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )

    daemon._refresh_running()

    assert spawns == []  # no adoption
    assert daemon.queue.where("orphan") == TaskState.QUEUED
    assert list(supervisor_mod.iter_states(tmp_path)) == []  # sidecar cleaned


# ---------------------------------------------------------------------------
# supervisor.supervise(adopt=True) — re-attach instead of relaunch
# ---------------------------------------------------------------------------


class _FakeRemoteProc:
    def __init__(self, task_id, worker, probe_sequence):
        self.task_id = task_id
        self.worker = worker
        self.remote_pid = 4242
        self.log_path = Path("/dev/null")
        self._probes = list(probe_sequence)

    def check_exit(self, *, timeout_s: float = 30.0):
        return self._probes.pop(0) if self._probes else ProbeResult(kind="running")

    def check_disk_usage(self, paths=None, *, timeout_s: float = 30.0):
        return 0

    def terminate(self, signal: str = "TERM", timeout_s: float = 30.0):
        pass

    def stop_tail(self, timeout_s: float = 5.0):
        pass


@pytest.fixture
def prepared_home(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    return tmp_path


def _stage_adoptable(home: Path, *, task_id: str = "adopt_me", frozen: bool = False) -> None:
    q = Queue(cfg.queue_root())
    t = Task.new(project="p", command="echo hi", task_id=task_id)
    q.enqueue(t)
    q.claim(task_id, "w0")
    supervisor_mod.write_state(
        home,
        supervisor_mod.SupervisorState(
            task_id=task_id,
            worker="w0",
            remote_pid=4242,
            started_at="2026-06-21T09:00:00+00:00",
            supervisor_pid=99999999,
            frozen=frozen,
        ),
    )


def test_supervise_adopt_attaches_without_relaunch(prepared_home: Path, monkeypatch):
    _stage_adoptable(prepared_home)

    attach_calls: list[dict] = []

    def _fake_attach(*, task_id, worker, remote_pid, log_path, on_wandb_url=None):
        attach_calls.append({"task_id": task_id, "worker": worker, "remote_pid": remote_pid})
        return _FakeRemoteProc(task_id, worker, [ProbeResult(kind="exited", exit_code=0)])

    def _no_launch(**kw):
        raise AssertionError("adopt must not relaunch the remote")

    monkeypatch.setattr(supervisor_mod, "attach_remote", _fake_attach)
    monkeypatch.setattr(supervisor_mod, "launch_remote", _no_launch)
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda *_: None)

    rc = supervisor_mod.supervise("adopt_me", adopt=True)

    assert rc == 0
    assert attach_calls == [{"task_id": "adopt_me", "worker": "w0", "remote_pid": 4242}]
    assert Queue(cfg.queue_root()).where("adopt_me") == TaskState.DONE


def test_supervise_adopt_preserves_started_at_and_skips_on_start(prepared_home: Path, monkeypatch):
    _stage_adoptable(prepared_home)

    written: list[supervisor_mod.SupervisorState] = []
    hooks_fired: list[str] = []

    real_write_state = supervisor_mod.write_state
    monkeypatch.setattr(
        supervisor_mod,
        "write_state",
        lambda home, state: (written.append(state), real_write_state(home, state))[1],
    )
    monkeypatch.setattr(
        supervisor_mod,
        "_fire_hook",
        lambda *a, **k: hooks_fired.append(a[2] if len(a) > 2 else "?"),
    )
    monkeypatch.setattr(
        supervisor_mod,
        "attach_remote",
        lambda **kw: _FakeRemoteProc("adopt_me", "w0", [ProbeResult(kind="exited", exit_code=0)]),
    )
    monkeypatch.setattr(
        supervisor_mod, "launch_remote", lambda **kw: (_ for _ in ()).throw(AssertionError())
    )
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda *_: None)

    supervisor_mod.supervise("adopt_me", adopt=True)

    assert written, "adopt must persist a fresh supervisor state"
    assert written[0].started_at == "2026-06-21T09:00:00+00:00"  # preserved, not reset
    assert "on_start" not in hooks_fired  # resume, not a fresh start


def test_supervise_adopt_preserves_frozen_flag(prepared_home: Path, monkeypatch):
    _stage_adoptable(prepared_home, frozen=True)

    written: list[supervisor_mod.SupervisorState] = []
    real_write_state = supervisor_mod.write_state
    monkeypatch.setattr(
        supervisor_mod,
        "write_state",
        lambda home, state: (written.append(state), real_write_state(home, state))[1],
    )
    monkeypatch.setattr(
        supervisor_mod,
        "attach_remote",
        lambda **kw: _FakeRemoteProc("adopt_me", "w0", [ProbeResult(kind="exited", exit_code=0)]),
    )
    monkeypatch.setattr(
        supervisor_mod, "launch_remote", lambda **kw: (_ for _ in ()).throw(AssertionError())
    )
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda *_: None)

    supervisor_mod.supervise("adopt_me", adopt=True)

    assert written[0].frozen is True


def test_supervise_adopt_without_state_refuses(prepared_home: Path, monkeypatch):
    # Claimed task in running/ but no state sidecar -> cannot know remote_pid.
    q = Queue(cfg.queue_root())
    t = Task.new(project="p", command="echo hi", task_id="no_state")
    q.enqueue(t)
    q.claim("no_state", "w0")

    monkeypatch.setattr(
        supervisor_mod, "attach_remote", lambda **kw: (_ for _ in ()).throw(AssertionError())
    )
    monkeypatch.setattr(
        supervisor_mod, "launch_remote", lambda **kw: (_ for _ in ()).throw(AssertionError())
    )

    rc = supervisor_mod.supervise("no_state", adopt=True)

    assert rc == 1  # refused; neither attach nor relaunch attempted


def test_spawn_supervisor_adopt_clears_stale_pidfile(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    supervisor_mod.write_pidfile(tmp_path, "t", 99999999)  # stale pidfile from dead supervisor
    monkeypatch.setattr(supervisor_mod.subprocess, "Popen", _NoopPopen)

    supervisor_mod.spawn_supervisor("t", adopt=True, wait_for_pidfile_s=0)

    # Cleared so the wait blocks on the NEW supervisor's pid, not the stale one.
    assert supervisor_mod.read_pidfile(tmp_path, "t") is None
