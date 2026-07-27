"""Detached-task runner with a background log-mirror drain thread.

Work runs under ``setsid nohup bash -c ...`` on the worker; locally we run a
long-lived ``tail -F`` over SSH and poll a status probe to track the remote
process. SSH disconnect (e.g. a daemon restart) does not touch the remote
work — the supervisor reconnects on its next tick.

The drain thread mirrors the remote log into the local file and runs the
WandB URL sniffer (at-most-once callback on the first ``wandb.ai/.../runs/<id>``
URL seen). The drain is line-buffered to avoid the blocking-``readline()``
stall that sank the retired ``scripts/dispatch.py``.
"""

from __future__ import annotations

import logging
import re
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

from .ssh import (
    build_disk_probe_command,
    build_launch_command,
    build_probe_command,
    build_tail_command,
    build_terminate_command,
)

logger = logging.getLogger("odysseus.runner")

_WANDB_RUN_RE = re.compile(r"https://wandb\.ai/[^\s)]+?/runs/[A-Za-z0-9]+")

_DEFAULT_LAUNCH_TIMEOUT_S = 60.0
_DEFAULT_PROBE_TIMEOUT_S = 30.0
_DEFAULT_TERMINATE_TIMEOUT_S = 30.0


class RemoteLaunchError(RuntimeError):
    """Raised when ``launch_remote`` cannot obtain a remote PID.

    Callers typically treat this as a transient failure (requeue + retry),
    not an abandonment — it usually means momentary SSH flake, a missing
    project directory, or a misconfigured worker.
    """


@dataclass
class RemoteProc:
    """Handle for a detached remote task.

    ``worker`` is the ssh-addressable hostname (not necessarily the logical
    worker name used for config/health tracking). All SSH-bound methods key
    off it directly. The local ``_tail_proc`` is just a long-running
    ``ssh worker tail -F ...``; killing it stops the log mirror and WandB
    sniffer but leaves the actual remote task untouched — use
    :meth:`terminate` to kill the remote.

    The control methods (:meth:`check_exit`, :meth:`terminate`,
    :meth:`stop_tail`) mirror the module-level free functions. Callers use
    the methods; tests supply duck-typed fakes.
    """

    task_id: str
    worker: str
    remote_pid: int
    log_path: Path
    _tail_proc: subprocess.Popen
    _threads: list[threading.Thread]

    def check_exit(self, *, timeout_s: float = _DEFAULT_PROBE_TIMEOUT_S) -> "ProbeResult":
        return _probe_via_ssh(self, timeout_s=timeout_s)

    def check_disk_usage(
        self,
        paths: list[str] | None = None,
        *,
        timeout_s: float = _DEFAULT_PROBE_TIMEOUT_S,
    ) -> int | None:
        """Probe combined remote disk usage in bytes.

        ``None`` means the probe itself failed (network flake, ssh refused);
        the caller should not act on a missing reading. Always-zero just means
        none of the paths exist on the worker yet.
        """
        return _disk_probe_via_ssh(self, paths=paths, timeout_s=timeout_s)

    def terminate(
        self, signal: str = "TERM", timeout_s: float = _DEFAULT_TERMINATE_TIMEOUT_S
    ) -> None:
        _terminate_via_ssh(self, signal=signal, timeout_s=timeout_s)

    def tail_alive(self) -> bool:
        return self._tail_proc.poll() is None

    def stop_tail(self, timeout_s: float = 5.0) -> None:
        try:
            self._tail_proc.terminate()
        except Exception:
            pass
        try:
            self._tail_proc.wait(timeout=timeout_s)
        except Exception:
            try:
                self._tail_proc.kill()
            except Exception:
                pass
        for t in self._threads:
            t.join(timeout=timeout_s)


@dataclass
class ProbeResult:
    """Outcome of a :func:`check_exit` call.

    * ``running``       — remote pid is alive, no exit file yet.
    * ``exited``        — ``<task_id>.exit`` exists; ``exit_code`` is set.
    * ``lost``          — pid is dead but no exit file was written (killed
                          out-of-band, worker rebooted, etc.). Caller
                          typically treats this as an ssh-drop equivalent.
    * ``probe_failed``  — the probe SSH itself didn't return clean output
                          (network flake, worker unreachable). Caller
                          should retry next tick rather than make a
                          terminal decision.
    """

    kind: Literal["running", "exited", "lost", "probe_failed"]
    exit_code: int | None = None


def launch_remote(
    worker: str,
    project: str,
    task_id: str,
    command: str,
    log_path: Path,
    on_wandb_url: Callable[[str], None] | None = None,
    launch_timeout_s: float = _DEFAULT_LAUNCH_TIMEOUT_S,
) -> RemoteProc:
    """Launch ``command`` on ``worker`` detached from the SSH session.

    Runs :func:`~odysseus.ssh.build_launch_command` synchronously, parses the
    remote PID from stdout, then kicks off a long-lived ``tail -F`` subprocess
    with a single drain thread that pumps the remote log into ``log_path`` and
    runs the WandB URL sniffer.

    Raises :class:`RemoteLaunchError` if the launch SSH does not return a
    valid PID on stdout (rc != 0, timeout, or garbled output).
    """
    launch_argv = build_launch_command(worker, project, task_id, command)
    try:
        result = subprocess.run(
            launch_argv,
            capture_output=True,
            text=True,
            timeout=launch_timeout_s,
        )
    except subprocess.TimeoutExpired as e:
        raise RemoteLaunchError(
            f"launch ssh to {worker} timed out after {launch_timeout_s}s"
        ) from e
    if result.returncode != 0:
        raise RemoteLaunchError(
            f"launch ssh to {worker} failed (rc={result.returncode}): "
            f"stderr={result.stderr.strip()!r}"
        )
    pid_str = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
    try:
        remote_pid = int(pid_str)
    except ValueError as e:
        raise RemoteLaunchError(
            f"launch ssh to {worker} did not return a numeric pid: "
            f"stdout={result.stdout.strip()!r} stderr={result.stderr.strip()!r}"
        ) from e
    return _attach_tail(
        task_id=task_id,
        worker=worker,
        remote_pid=remote_pid,
        log_path=log_path,
        on_wandb_url=on_wandb_url,
    )


def attach_remote(
    *,
    task_id: str,
    worker: str,
    remote_pid: int,
    log_path: Path,
    on_wandb_url: Callable[[str], None] | None = None,
    from_start: bool = False,
) -> RemoteProc:
    """Re-attach a log tail to an already-running remote task (the adopt path).

    Unlike :func:`launch_remote`, this starts no remote work: it assumes
    ``remote_pid`` is already known (from a persisted
    :class:`~odysseus.supervisor.SupervisorState`) and simply rebuilds the
    ``tail -F`` mirror + WandB sniffer over it. Used when a supervisor that
    died (e.g. a Mac reboot) is replaced while its detached remote keeps
    running on the worker. ``from_start`` defaults to ``False`` so a
    re-adoption does not re-dump the entire remote log into the local mirror
    on every supervisor restart.
    """
    return _attach_tail(
        task_id=task_id,
        worker=worker,
        remote_pid=remote_pid,
        log_path=log_path,
        on_wandb_url=on_wandb_url,
        from_start=from_start,
    )


def _attach_tail(
    task_id: str,
    worker: str,
    remote_pid: int,
    log_path: Path,
    on_wandb_url: Callable[[str], None] | None,
    *,
    from_start: bool = True,
) -> RemoteProc:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("a", buffering=1, encoding="utf-8", errors="replace")
    tail_argv = build_tail_command(worker, task_id, from_start=from_start)
    tail_proc = subprocess.Popen(
        tail_argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
        errors="replace",
    )
    sniff = _build_wandb_sniffer(on_wandb_url)

    def drain() -> None:
        try:
            assert tail_proc.stdout is not None
            for line in tail_proc.stdout:
                log_file.write(line)
                sniff(line)
        finally:
            try:
                if tail_proc.stdout is not None:
                    tail_proc.stdout.close()
            except Exception:
                pass
            try:
                log_file.close()
            except Exception:
                pass

    thread = threading.Thread(target=drain, daemon=True)
    thread.start()
    return RemoteProc(
        task_id=task_id,
        worker=worker,
        remote_pid=remote_pid,
        log_path=log_path,
        _tail_proc=tail_proc,
        _threads=[thread],
    )


def probe_remote(
    worker: str, task_id: str, *, timeout_s: float = _DEFAULT_PROBE_TIMEOUT_S
) -> ProbeResult:
    """One-shot remote status probe keyed on ``(worker, task_id)``.

    Returns a :class:`ProbeResult` of kind ``running`` / ``exited`` / ``lost``
    / ``probe_failed``. Usable without a :class:`RemoteProc` so the admission
    daemon can ask the worker whether a stale supervisor's remote is still
    alive before deciding to re-adopt it or requeue it.
    """
    argv = build_probe_command(worker, task_id)
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return ProbeResult(kind="probe_failed")
    except Exception:
        return ProbeResult(kind="probe_failed")
    return _parse_probe_output(result)


def _parse_probe_output(result) -> ProbeResult:
    """Map ``build_probe_command`` stdout (RUNNING / EXIT=<n> / LOST) to a result."""
    if result.returncode != 0:
        return ProbeResult(kind="probe_failed")
    stdout = result.stdout.strip()
    if stdout.startswith("EXIT="):
        try:
            code = int(stdout.split("=", 1)[1])
        except ValueError:
            return ProbeResult(kind="probe_failed")
        return ProbeResult(kind="exited", exit_code=code)
    if stdout == "RUNNING":
        return ProbeResult(kind="running")
    if stdout == "LOST":
        return ProbeResult(kind="lost")
    return ProbeResult(kind="probe_failed")


def _probe_via_ssh(rp: RemoteProc, *, timeout_s: float) -> ProbeResult:
    """Probe implementation used by :meth:`RemoteProc.check_exit`."""
    return probe_remote(rp.worker, rp.task_id, timeout_s=timeout_s)


def _terminate_via_ssh(rp: RemoteProc, *, signal: str, timeout_s: float) -> None:
    """Send a signal to the remote task's process group (best-effort)."""
    argv = build_terminate_command(rp.worker, rp.task_id, signal=signal)
    try:
        subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s)
    except Exception:
        pass


def _disk_probe_via_ssh(rp: RemoteProc, *, paths: list[str] | None, timeout_s: float) -> int | None:
    """Implementation behind :meth:`RemoteProc.check_disk_usage`."""
    argv = build_disk_probe_command(rp.worker, rp.task_id, paths=paths)
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s)
    except Exception:
        return None
    if result.returncode != 0:
        return None
    return _parse_du_total(result.stdout)


def _parse_du_total(stdout: str) -> int | None:
    """Parse the trailing ``<bytes>\ttotal`` line of ``du -bc`` output.

    Returns 0 when stdout is empty (none of the probed paths exist yet).
    Returns None when the output is non-empty but unparseable — better to
    treat that as "skip this tick" than to spuriously fire the soft warning.
    """
    s = stdout.strip()
    if not s:
        return 0
    last = s.splitlines()[-1].split()
    if not last:
        return None
    try:
        return int(last[0])
    except ValueError:
        return None


def _build_wandb_sniffer(
    on_wandb_url: Callable[[str], None] | None,
) -> Callable[[str], None]:
    """Return a thread-safe line-callback that fires ``on_wandb_url`` at most once."""
    lock = threading.Lock()
    fired = [False]

    def sniff(line: str) -> None:
        if on_wandb_url is None or fired[0]:
            return
        m = _WANDB_RUN_RE.search(line)
        if not m:
            return
        with lock:
            if fired[0]:
                return
            fired[0] = True
        try:
            on_wandb_url(m.group(0))
        except Exception:
            # Callback failures must not break draining. Losing a URL update
            # is acceptable; stalling stdout is not.
            pass

    return sniff
