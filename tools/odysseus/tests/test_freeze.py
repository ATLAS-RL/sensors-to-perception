"""Tests for the freeze / thaw primitive.

Two layers of coverage:

1. **Flag-file round-trips and sidecar I/O.** The CLI/web user-facing
   surface is just ``request_freeze`` / ``request_thaw`` writing flag
   files alongside the existing ``.cancel`` flag, with ``consume_*`` to
   clear them. ``cleanup_all`` must unlink them at task end.

2. **Monitor-loop integration via ``supervise()``.** The supervisor's
   monitor sees the flag → SSHes ``kill -STOP`` (or CONT) → stamps
   ``frozen``/``frozen_at`` onto both the supervisor sidecar and the
   Task YAML → consumes the flag. Cancel-while-frozen sends SIGCONT
   before SIGTERM (signal-on-stopped-process semantics).

The fake ``RemoteProc`` is the same shape as ``test_supervisor.py``'s
helper but with a STOP/CONT branch that does NOT inject an exit probe —
SIGSTOP doesn't terminate the process, so the loop must keep polling.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from odysseus import config as cfg
from odysseus import runner as runner_mod
from odysseus import supervisor as supervisor_mod
from odysseus.models import Task, TaskState
from odysseus.queue import Queue
from odysseus.supervisor import (
    SupervisorState,
    cleanup_all,
    consume_freeze,
    consume_thaw,
    freeze_requested,
    read_state,
    request_cancel,
    request_freeze,
    request_thaw,
    supervise,
    thaw_requested,
    write_state,
)

# ---------------------------------------------------------------------------
# Flag-file round-trips + cleanup
# ---------------------------------------------------------------------------


def test_freeze_flag_roundtrip(tmp_path: Path):
    assert freeze_requested(tmp_path, "t") is False
    request_freeze(tmp_path, "t")
    assert freeze_requested(tmp_path, "t") is True
    consume_freeze(tmp_path, "t")
    assert freeze_requested(tmp_path, "t") is False


def test_thaw_flag_roundtrip(tmp_path: Path):
    assert thaw_requested(tmp_path, "t") is False
    request_thaw(tmp_path, "t")
    assert thaw_requested(tmp_path, "t") is True
    consume_thaw(tmp_path, "t")
    assert thaw_requested(tmp_path, "t") is False


def test_consume_is_idempotent_when_flag_absent(tmp_path: Path):
    consume_freeze(tmp_path, "absent")
    consume_thaw(tmp_path, "absent")
    # Nothing raised; nothing created.
    assert freeze_requested(tmp_path, "absent") is False
    assert thaw_requested(tmp_path, "absent") is False


def test_cleanup_all_unlinks_freeze_and_thaw_flags(tmp_path: Path):
    request_freeze(tmp_path, "t")
    request_thaw(tmp_path, "t")
    request_cancel(tmp_path, "t")
    cleanup_all(tmp_path, "t")
    assert freeze_requested(tmp_path, "t") is False
    assert thaw_requested(tmp_path, "t") is False


def test_supervisor_state_yaml_roundtrip_with_frozen_fields(tmp_path: Path):
    state = SupervisorState(
        task_id="t",
        worker="w0",
        remote_pid=4242,
        started_at="2026-05-08T10:00:00+00:00",
        supervisor_pid=12345,
        frozen=True,
        frozen_at="2026-05-08T10:05:00+00:00",
    )
    write_state(tmp_path, state)
    reloaded = read_state(tmp_path, "t")
    assert reloaded == state
    # Defaults still kick in for legacy state files that pre-date the fields.
    legacy_state = SupervisorState(
        task_id="legacy",
        worker="w0",
        remote_pid=1,
        started_at="2026-04-01T00:00:00+00:00",
        supervisor_pid=2,
    )
    write_state(tmp_path, legacy_state)
    legacy_reloaded = read_state(tmp_path, "legacy")
    assert legacy_reloaded is not None
    assert legacy_reloaded.frozen is False
    assert legacy_reloaded.frozen_at is None


# ---------------------------------------------------------------------------
# Monitor-loop integration via supervise()
# ---------------------------------------------------------------------------


class _FreezableFakeRemoteProc:
    """RemoteProc duck for tests that distinguishes lethal from job-control signals.

    STOP/CONT do not inject an exit probe — the process is supposed to remain
    alive after them, so the monitor must keep polling. TERM/KILL match the
    parent fake's behavior (auto-inject an exited probe so the cancel grace
    loop unblocks immediately).
    """

    def __init__(self, task_id: str, worker: str, probe_sequence):
        self.task_id = task_id
        self.worker = worker
        self.remote_pid = 4242
        self.log_path = Path("/dev/null")
        self._probes = list(probe_sequence)
        self.terminate_calls: list[str] = []
        self.tail_stopped = False

    def check_exit(self, *, timeout_s: float = 30.0):
        if self._probes:
            return self._probes.pop(0)
        return runner_mod.ProbeResult(kind="running")

    def check_disk_usage(self, paths=None, *, timeout_s: float = 30.0) -> int | None:
        return 0

    def terminate(self, signal: str = "TERM", timeout_s: float = 30.0) -> None:
        self.terminate_calls.append(signal)
        if signal in ("TERM", "KILL"):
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


def test_freeze_flag_triggers_sigstop_and_stamps_task(prepared_home: Path, monkeypatch):
    """freeze flag → SIGSTOP + state.frozen=True + Task YAML stamped."""
    q = Queue(cfg.queue_root())
    _enqueue_and_claim(q, "f1")
    request_freeze(prepared_home, "f1")

    # First tick: freeze branch fires, then check_exit→running, sleep.
    # Second tick: no flag, check_exit→exited(0), return.
    fake = _FreezableFakeRemoteProc(
        "f1",
        "w0",
        [
            runner_mod.ProbeResult(kind="running"),
            runner_mod.ProbeResult(kind="exited", exit_code=0),
        ],
    )
    monkeypatch.setattr(supervisor_mod, "launch_remote", lambda **kw: fake)
    monkeypatch.setattr(supervisor_mod.time, "sleep", lambda *_: None)

    rc = supervise("f1")
    assert rc == 0
    assert fake.terminate_calls == ["STOP"]
    # Flag was consumed.
    assert freeze_requested(prepared_home, "f1") is False
    # Task YAML carries the freeze stamp into done/.
    reloaded = Task.from_yaml_path(q.done / "f1.yaml")
    assert reloaded.frozen is True
    assert reloaded.frozen_at is not None


def test_thaw_after_freeze_clears_state(prepared_home: Path, monkeypatch):
    """freeze then thaw on consecutive ticks → STOP, CONT, frozen=False at end."""
    q = Queue(cfg.queue_root())
    _enqueue_and_claim(q, "ft")
    request_freeze(prepared_home, "ft")

    seen_thaw = {"flag_written": False}

    fake = _FreezableFakeRemoteProc(
        "ft",
        "w0",
        [runner_mod.ProbeResult(kind="running"), runner_mod.ProbeResult(kind="running")],
    )

    # Wedge the thaw flag write between the freeze tick (#0) and the second
    # check_exit by overriding sleep to inject the flag exactly once after the
    # first iteration. After the second check_exit, terminate cleanly.
    sleep_calls = {"n": 0}

    def _injecting_sleep(*_args, **_kwargs):
        sleep_calls["n"] += 1
        if sleep_calls["n"] == 1 and not seen_thaw["flag_written"]:
            request_thaw(prepared_home, "ft")
            seen_thaw["flag_written"] = True
        elif sleep_calls["n"] >= 2:
            # Inject an exit probe to wind down the loop.
            fake._probes.append(runner_mod.ProbeResult(kind="exited", exit_code=0))

    monkeypatch.setattr(supervisor_mod, "launch_remote", lambda **kw: fake)
    monkeypatch.setattr(supervisor_mod.time, "sleep", _injecting_sleep)

    supervise("ft")
    assert fake.terminate_calls[:2] == ["STOP", "CONT"]
    assert thaw_requested(prepared_home, "ft") is False
    reloaded = Task.from_yaml_path(q.done / "ft.yaml")
    assert reloaded.frozen is False
    assert reloaded.frozen_at is None


def test_cancel_while_frozen_sends_cont_then_term(prepared_home: Path, monkeypatch):
    """SIGTERM/SIGKILL queue but don't deliver to a stopped process. The cancel
    branch must SIGCONT first when state.frozen is true."""
    q = Queue(cfg.queue_root())
    _enqueue_and_claim(q, "fc")
    # Pre-freeze AND pre-cancel so the first iteration freezes; sleep then
    # injects the cancel flag for the second iteration.
    request_freeze(prepared_home, "fc")

    sleep_calls = {"n": 0}

    fake = _FreezableFakeRemoteProc(
        "fc",
        "w0",
        [runner_mod.ProbeResult(kind="running")],
    )

    def _injecting_sleep(*_a, **_kw):
        sleep_calls["n"] += 1
        if sleep_calls["n"] == 1:
            request_cancel(prepared_home, "fc")

    monkeypatch.setattr(supervisor_mod, "launch_remote", lambda **kw: fake)
    monkeypatch.setattr(supervisor_mod.time, "sleep", _injecting_sleep)
    monkeypatch.setattr(supervisor_mod.time, "monotonic", lambda: 0.0)

    supervise("fc")
    # CONT must precede TERM in the call sequence.
    assert "STOP" in fake.terminate_calls
    cont_idx = fake.terminate_calls.index("CONT")
    term_idx = fake.terminate_calls.index("TERM")
    assert cont_idx < term_idx
    # Task is requeued (cancellation is treated as ssh-drop / transient).
    assert q.where("fc") == TaskState.QUEUED
