"""Tests for the detached-mode runner surface.

Exercises:

* ``launch_remote`` success + failure paths by stubbing ``subprocess.run``
  and ``subprocess.Popen``.
* ``RemoteProc.check_exit`` parsing of all four probe outcomes.

Sidecar I/O is tested separately in ``test_supervisor.py`` — the
supervisor module owns that surface now.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from odysseus.runner import RemoteLaunchError, RemoteProc, launch_remote

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakePopen:
    """Stands in for subprocess.Popen for the tail pipeline."""

    def __init__(self, lines: list[str] | None = None):
        self.stdout = iter(lines or [])
        self._returncode: int | None = None

    def poll(self):
        return self._returncode

    def wait(self, timeout=None):
        self._returncode = 0
        return 0

    def terminate(self):
        self._returncode = -15

    def kill(self):
        self._returncode = -9


# ---------------------------------------------------------------------------
# launch_remote
# ---------------------------------------------------------------------------


def test_launch_remote_parses_pid_and_starts_tail(tmp_path: Path, monkeypatch):
    log = tmp_path / "logs" / "t.log"

    # Launch SSH prints "4242" on stdout and exits 0.
    def _fake_run(argv, **kw):
        return SimpleNamespace(returncode=0, stdout="4242\n", stderr="")

    # Tail Popen just yields no lines (test doesn't care about log content).
    def _fake_popen(argv, **kw):
        return _FakePopen(lines=[])

    monkeypatch.setattr(subprocess, "run", _fake_run)
    monkeypatch.setattr(subprocess, "Popen", _fake_popen)

    rp = launch_remote(
        worker="w1",
        project="exp-5",
        task_id="t",
        command=".venv/bin/python scripts/run.py",
        log_path=log,
    )

    assert isinstance(rp, RemoteProc)
    assert rp.remote_pid == 4242
    assert rp.worker == "w1"
    assert rp.task_id == "t"
    assert rp.log_path == log


def test_launch_remote_raises_on_nonzero_ssh(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda a, **k: SimpleNamespace(returncode=255, stdout="", stderr="Host key"),
    )
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: _FakePopen())
    with pytest.raises(RemoteLaunchError) as e:
        launch_remote(
            worker="w",
            project="p",
            task_id="t",
            command="c",
            log_path=tmp_path / "t.log",
        )
    assert "rc=255" in str(e.value)


def test_launch_remote_raises_on_non_numeric_stdout(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda a, **k: SimpleNamespace(returncode=0, stdout="error: cd failed\n", stderr=""),
    )
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: _FakePopen())
    with pytest.raises(RemoteLaunchError) as e:
        launch_remote(
            worker="w",
            project="p",
            task_id="t",
            command="c",
            log_path=tmp_path / "t.log",
        )
    assert "did not return a numeric pid" in str(e.value)


def test_launch_remote_uses_last_line_of_stdout(monkeypatch, tmp_path: Path):
    # The launch script may mkdir first and print mkdir warnings; only the
    # final line should be the pid. Make sure we pick that one.
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda a, **k: SimpleNamespace(returncode=0, stdout="mkdir warning\n9999\n", stderr=""),
    )
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: _FakePopen())
    rp = launch_remote(
        worker="w",
        project="p",
        task_id="t",
        command="c",
        log_path=tmp_path / "t.log",
    )
    assert rp.remote_pid == 9999


# ---------------------------------------------------------------------------
# check_exit
# ---------------------------------------------------------------------------


def _make_rp(tmp_path: Path) -> RemoteProc:
    return RemoteProc(
        task_id="t",
        worker="w",
        remote_pid=1,
        log_path=tmp_path / "t.log",
        _tail_proc=_FakePopen(),
        _threads=[],
    )


@pytest.mark.parametrize(
    "stdout,expected_kind,expected_code",
    [
        ("EXIT=0\n", "exited", 0),
        ("EXIT=137\n", "exited", 137),
        ("RUNNING\n", "running", None),
        ("LOST\n", "lost", None),
        ("unexpected garbage", "probe_failed", None),
    ],
)
def test_check_exit_parses_probe_outputs(
    tmp_path: Path, monkeypatch, stdout, expected_kind, expected_code
):
    rp = _make_rp(tmp_path)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda a, **k: SimpleNamespace(returncode=0, stdout=stdout, stderr=""),
    )
    result = rp.check_exit()
    assert result.kind == expected_kind
    assert result.exit_code == expected_code


def test_check_exit_returns_probe_failed_on_ssh_rc(tmp_path: Path, monkeypatch):
    rp = _make_rp(tmp_path)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda a, **k: SimpleNamespace(returncode=255, stdout="", stderr="drop"),
    )
    assert rp.check_exit().kind == "probe_failed"


def test_check_exit_returns_probe_failed_on_timeout(tmp_path: Path, monkeypatch):
    rp = _make_rp(tmp_path)

    def _raise(*a, **k):
        raise subprocess.TimeoutExpired(cmd=a, timeout=1)

    monkeypatch.setattr(subprocess, "run", _raise)
    assert rp.check_exit().kind == "probe_failed"


# ---------------------------------------------------------------------------
# check_disk_usage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stdout,expected",
    [
        ("12345\ttotal\n", 12345),
        # Multi-line `du -bc` ends with `<bytes>\ttotal`.
        ("4096\t/a\n8192\t/b\n12288\ttotal\n", 12288),
        # No paths existed yet — empty stdout means zero usage.
        ("", 0),
    ],
)
def test_check_disk_usage_parses_du_output(tmp_path: Path, monkeypatch, stdout, expected):
    rp = _make_rp(tmp_path)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda a, **k: SimpleNamespace(returncode=0, stdout=stdout, stderr=""),
    )
    assert rp.check_disk_usage() == expected


def test_check_disk_usage_returns_none_on_ssh_rc(tmp_path: Path, monkeypatch):
    """Non-zero ssh exit means probe failure → fail-open (None, not 0)."""
    rp = _make_rp(tmp_path)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda a, **k: SimpleNamespace(returncode=255, stdout="", stderr="drop"),
    )
    assert rp.check_disk_usage() is None


def test_check_disk_usage_returns_none_on_timeout(tmp_path: Path, monkeypatch):
    rp = _make_rp(tmp_path)

    def _raise(*a, **k):
        raise subprocess.TimeoutExpired(cmd=a, timeout=1)

    monkeypatch.setattr(subprocess, "run", _raise)
    assert rp.check_disk_usage() is None
