"""Per-task supervisor — owns the full lifecycle of one detached remote task.

One supervisor process runs per live task, spawned detached from the
admission daemon via ``start_new_session=True`` so the daemon is freely
restartable without touching tasks. The supervisor:

1. **Claims its slot** — the admission daemon has already done
   ``queue.claim()`` and moved the task YAML into ``running/``. The
   supervisor inherits that state.
2. **Launches** the remote work via :func:`~odysseus.runner.launch_remote`
   (``setsid nohup bash -c ...`` on the worker), captures the remote PID,
   persists a sidecar, and starts a tail pipeline.
3. **Monitors** in a loop: probes remote status each tick, pumps log
   lines via the tail drain thread, and watches for a ``.cancel`` flag
   file that the daemon uses for preemption / orphan-sweep.
4. **Finalises**: runs ``retry.classify`` on the exit code + log tail,
   transitions the queue state (``queue.complete`` / ``requeue`` /
   ``abandon``), fires the ``on_success`` or ``on_failure`` project hook,
   cleans up its sidecar files, and exits.

The queue's single-writer invariant is preserved: the admission daemon
owns ``queued/ ↔ running/`` (via ``claim``), and each supervisor owns
``running/ → done/ | failed/ | queued/`` **for its own task only**. No
two actors ever touch the same task YAML concurrently.

Sidecar files under ``<ODYSSEUS_HOME>/supervisors/``:

* ``<task_id>.state``   — :class:`SupervisorState` YAML (worker, remote_pid,
                          supervisor_pid, started_at, frozen, frozen_at).
                          Written after launch; updated on freeze/thaw.
* ``<task_id>.pid``     — supervisor's own PID on one line. Presence
                          + live PID means "this task has a live supervisor".
* ``<task_id>.cancel``  — flag file touched by the daemon to request
                          orderly termination (preempt / orphan / cancel).
* ``<task_id>.freeze``  — flag file touched by the CLI/web to request
                          SIGSTOP of the remote process group. Consumed
                          by the supervisor on its next monitor tick.
* ``<task_id>.thaw``    — flag file touched by the CLI/web to request
                          SIGCONT, reversing a prior freeze.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

import yaml

from . import config as cfg
from . import hooks as hooks_mod
from . import notifications as notifications_mod
from . import retry
from . import secrets as secrets_mod
from . import sidecar_progress, wandb_progress
from .metrics_store import MetricsStore, aggregate_window
from .models import Task
from .queue import Queue
from .runner import (
    RemoteLaunchError,
    RemoteProc,
    attach_remote,
    launch_remote,
)

logger = logging.getLogger("odysseus.supervisor")

SUPERVISOR_DIR_NAME = "supervisors"
_DEFAULT_POLL_INTERVAL_S = 5.0
_DEFAULT_TERMINATE_GRACE_S = 10.0
_LOG_TAIL_BYTES = 8192


# ---------------------------------------------------------------------------
# Sidecar I/O
# ---------------------------------------------------------------------------


@dataclass
class SupervisorState:
    """YAML persisted at ``<home>/supervisors/<task_id>.state``."""

    task_id: str
    worker: str  # ssh-addressable hostname
    remote_pid: int
    started_at: str
    supervisor_pid: int
    # SIGSTOP/SIGCONT freeze state. ``frozen`` flips when the monitor loop
    # processes a ``.freeze``/``.thaw`` flag. Persisted so a daemon restart
    # while a task is frozen doesn't lose the bit (the supervisor itself
    # outlives the daemon; on supervisor death the daemon's stale-handler
    # SIGKILLs anyway, so freeze does not need to survive supervisor death).
    frozen: bool = False
    frozen_at: str | None = None


def supervisor_dir(home: Path) -> Path:
    return home / SUPERVISOR_DIR_NAME


def _state_path(home: Path, task_id: str) -> Path:
    return supervisor_dir(home) / f"{task_id}.state"


def _pidfile_path(home: Path, task_id: str) -> Path:
    return supervisor_dir(home) / f"{task_id}.pid"


def _cancel_path(home: Path, task_id: str) -> Path:
    return supervisor_dir(home) / f"{task_id}.cancel"


def _freeze_path(home: Path, task_id: str) -> Path:
    return supervisor_dir(home) / f"{task_id}.freeze"


def _thaw_path(home: Path, task_id: str) -> Path:
    return supervisor_dir(home) / f"{task_id}.thaw"


def write_state(home: Path, state: SupervisorState) -> None:
    d = supervisor_dir(home)
    d.mkdir(parents=True, exist_ok=True)
    path = _state_path(home, state.task_id)
    tmp = path.with_suffix(".state.tmp")
    tmp.write_text(yaml.safe_dump(asdict(state), sort_keys=False))
    os.rename(tmp, path)


def read_state(home: Path, task_id: str) -> SupervisorState | None:
    path = _state_path(home, task_id)
    if not path.exists():
        return None
    try:
        data = yaml.safe_load(path.read_text()) or {}
        return SupervisorState(**data)
    except Exception:
        return None


def iter_states(home: Path) -> Iterator[SupervisorState]:
    d = supervisor_dir(home)
    if not d.exists():
        return
    for p in sorted(d.glob("*.state")):
        try:
            data = yaml.safe_load(p.read_text()) or {}
            yield SupervisorState(**data)
        except Exception:
            continue


def write_pidfile(home: Path, task_id: str, pid: int) -> None:
    d = supervisor_dir(home)
    d.mkdir(parents=True, exist_ok=True)
    _pidfile_path(home, task_id).write_text(f"{pid}\n")


def read_pidfile(home: Path, task_id: str) -> int | None:
    path = _pidfile_path(home, task_id)
    if not path.exists():
        return None
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def pidfile_live(home: Path, task_id: str) -> bool:
    """True iff the pidfile exists AND its PID refers to a running process.

    Uses ``os.kill(pid, 0)`` — signal 0 is a pure existence check. A
    missing pidfile, a parse error, or a dead PID all return False so the
    admission daemon can treat the supervisor as gone.
    """
    pid = read_pidfile(home, task_id)
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False
    except OSError:
        return False


def request_cancel(home: Path, task_id: str) -> None:
    d = supervisor_dir(home)
    d.mkdir(parents=True, exist_ok=True)
    _cancel_path(home, task_id).touch()


def cancel_requested(home: Path, task_id: str) -> bool:
    return _cancel_path(home, task_id).exists()


def request_freeze(home: Path, task_id: str) -> None:
    """Touch the per-task freeze flag.

    Consumed by the supervisor's monitor loop on its next tick: it
    SSH-executes ``kill -STOP -<pgid>`` on the worker, stamps
    ``frozen=True`` onto the task YAML and the supervisor sidecar, and
    unlinks the flag. Slot accounting is unchanged — the worker still
    counts this task against its capacity, and GPU memory remains pinned.
    """
    d = supervisor_dir(home)
    d.mkdir(parents=True, exist_ok=True)
    _freeze_path(home, task_id).touch()


def freeze_requested(home: Path, task_id: str) -> bool:
    return _freeze_path(home, task_id).exists()


def consume_freeze(home: Path, task_id: str) -> None:
    """Unlink the freeze flag once the supervisor has acted on it."""
    try:
        _freeze_path(home, task_id).unlink(missing_ok=True)
    except OSError:
        pass


def request_thaw(home: Path, task_id: str) -> None:
    """Touch the per-task thaw flag (SIGCONT request)."""
    d = supervisor_dir(home)
    d.mkdir(parents=True, exist_ok=True)
    _thaw_path(home, task_id).touch()


def thaw_requested(home: Path, task_id: str) -> bool:
    return _thaw_path(home, task_id).exists()


def consume_thaw(home: Path, task_id: str) -> None:
    """Unlink the thaw flag once the supervisor has acted on it."""
    try:
        _thaw_path(home, task_id).unlink(missing_ok=True)
    except OSError:
        pass


def cleanup_all(home: Path, task_id: str) -> None:
    """Remove every sidecar file for ``task_id``. Idempotent, best-effort."""
    for fn in (_state_path, _pidfile_path, _cancel_path, _freeze_path, _thaw_path):
        try:
            fn(home, task_id).unlink(missing_ok=True)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Spawn helper — called from the admission daemon
# ---------------------------------------------------------------------------


def spawn_supervisor(
    task_id: str, *, adopt: bool = False, wait_for_pidfile_s: float = 5.0
) -> subprocess.Popen:
    """Fork-exec a detached ``odysseus supervise <task_id>`` process.

    The child is put in its own session via ``start_new_session=True`` so a
    subsequent daemon restart does not signal the supervisor. Output is
    redirected to ``/dev/null`` — the supervisor's own log goes through the
    standard logging config, and the per-task log pipeline writes straight
    to ``<queue>.logs/<task_id>.log`` via the tail drain thread.

    Briefly waits for the child to write its pidfile before returning, so
    the admission daemon's in-memory view converges on the next tick
    without a "claimed-but-no-sidecar" gap where slot accounting could
    double-admit. The child writes its pidfile as its first action after
    exec; the typical wait is single-digit milliseconds.

    With ``adopt=True`` the child re-attaches to an already-running remote
    (the re-adoption path; see ``supervise(adopt=True)``). The dead
    supervisor left a *stale* pidfile behind, so we remove it first: otherwise
    ``wait_for_pidfile_s`` would observe the old file immediately and return
    before the new supervisor has written its own live pid, defeating the
    anti-double-spawn handshake. The ``.state`` sidecar is left intact — the
    adopt child reads ``remote_pid`` from it.
    """
    home = cfg.home_dir()
    if adopt:
        try:
            _pidfile_path(home, task_id).unlink(missing_ok=True)
        except OSError:
            pass
    argv = [sys.executable, "-m", "odysseus.cli", "supervise", task_id]
    if adopt:
        argv.append("--adopt")
    proc = subprocess.Popen(
        argv,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )
    if wait_for_pidfile_s > 0:
        deadline = time.monotonic() + wait_for_pidfile_s
        while time.monotonic() < deadline:
            if _pidfile_path(home, task_id).exists():
                break
            time.sleep(0.05)
    return proc


# ---------------------------------------------------------------------------
# The supervise() entry point
# ---------------------------------------------------------------------------


def supervise(task_id: str, *, adopt: bool = False) -> int:
    """Entry point for ``odysseus supervise <task_id>``.

    Orchestrates the full lifecycle; never raises (all exceptions are
    caught, logged, and the queue state is finalised so the daemon can
    make forward progress). Returns an OS exit code — 0 on a successful
    finalisation, 1 on an abnormal exit where no queue state could be
    written.

    With ``adopt=True`` the supervisor re-attaches to an already-running
    remote (whose previous supervisor died, e.g. on a Mac reboot) instead of
    launching fresh work: it reads the remote PID from the persisted
    :class:`SupervisorState`, rebuilds the log tail via
    :func:`~odysseus.runner.attach_remote`, and resumes monitoring. No remote
    work is started, the ``on_start`` hook is not refired, and the original
    ``started_at`` is preserved so dashboard runtime/ETA stay continuous.
    """
    home = cfg.home_dir()
    queue = Queue(cfg.queue_root())
    config = cfg.load_config()

    task_path = queue.running / f"{task_id}.yaml"
    if not task_path.exists():
        logger.error("supervisor_no_task", extra={"task_id": task_id, "path": str(task_path)})
        cleanup_all(home, task_id)
        return 1

    try:
        task = Task.from_yaml_path(task_path)
    except Exception:
        logger.exception("supervisor_task_yaml_unreadable", extra={"task_id": task_id})
        cleanup_all(home, task_id)
        return 1

    # Adopt needs the prior state (remote_pid / started_at / frozen). Read it
    # before touching the pidfile so a missing sidecar is a clean refusal that
    # never relaunches (which would double-run the seed).
    prior = read_state(home, task_id) if adopt else None
    if adopt and prior is None:
        logger.error("supervisor_adopt_no_state", extra={"task_id": task_id})
        cleanup_all(home, task_id)
        return 1

    write_pidfile(home, task_id, os.getpid())

    # Resolve secrets the supervisor's own copy of the command — the task
    # YAML retains placeholders so logs/UI don't leak secrets.
    try:
        resolved_command = secrets_mod.substitute(task.command)
    except secrets_mod.MissingSecretError as e:
        logger.error(
            "supervisor_secret_unresolved",
            extra={"task_id": task_id, "names": e.names},
        )
        try:
            queue.abandon(task_id, reason=f"unresolved secret: {e.names}")
        except FileNotFoundError:
            pass
        cleanup_all(home, task_id)
        return 1

    if not task.worker:
        # claim() sets this; missing means the daemon spawned us before
        # the claim completed — refuse so the daemon can retry.
        logger.error("supervisor_no_worker", extra={"task_id": task_id})
        cleanup_all(home, task_id)
        return 1
    ssh_host = task.worker

    if adopt:
        # Re-attach to the still-running remote; do NOT relaunch.
        rp = attach_remote(
            task_id=task.id,
            worker=prior.worker,
            remote_pid=prior.remote_pid,
            log_path=queue.log_path(task.id),
            on_wandb_url=lambda url: _on_wandb_url(queue, task_id, url),
        )
        state = SupervisorState(
            task_id=task_id,
            worker=prior.worker,
            remote_pid=prior.remote_pid,
            started_at=prior.started_at,  # preserved: keeps runtime/ETA continuous
            supervisor_pid=os.getpid(),
            frozen=prior.frozen,
            frozen_at=prior.frozen_at,
        )
        write_state(home, state)
        # No on_start hook: this is a resume, not a fresh start.
        logger.info(
            "supervisor_readopted",
            extra={
                "task_id": task_id,
                "worker": prior.worker,
                "remote_pid": prior.remote_pid,
            },
        )
    else:
        # Launch the remote work.
        try:
            rp = launch_remote(
                worker=ssh_host,
                project=task.project,
                task_id=task.id,
                command=resolved_command,
                log_path=queue.log_path(task.id),
                on_wandb_url=lambda url: _on_wandb_url(queue, task_id, url),
            )
        except RemoteLaunchError as e:
            logger.warning(
                "supervisor_launch_failed",
                extra={"task_id": task_id, "worker": ssh_host, "error": str(e)},
            )
            _finalize_requeue_or_abandon(
                queue,
                config,
                task,
                reason=f"launch failed: {e}",
                exit_code=None,
                failure_class=retry.CLASS_TRANSIENT_SSH,
            )
            cleanup_all(home, task_id)
            return 0

        state = SupervisorState(
            task_id=task_id,
            worker=ssh_host,
            remote_pid=rp.remote_pid,
            started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            supervisor_pid=os.getpid(),
        )
        write_state(home, state)

        _fire_hook(config, task, "on_start", queue.log_path(task_id))
        logger.info(
            "supervisor_started",
            extra={
                "task_id": task_id,
                "worker": ssh_host,
                "remote_pid": rp.remote_pid,
            },
        )

    # --- monitor loop ---
    project_cfg = config.project(task.project)
    progress_cfg = project_cfg.get("progress") if project_cfg else None
    exit_code, tag_override = _monitor(
        home,
        rp,
        state=state,
        poll_s=_DEFAULT_POLL_INTERVAL_S,
        queue=queue,
        progress_cfg=progress_cfg,
        wandb_poll_interval_s=float(config.daemon.wandb_poll_interval_s),
        disk_quota=config.disk_quota_for(task),
        notifications_cfg=config.notifications,
        task=task,
    )

    # Stop tail so drain threads flush and release the log file.
    try:
        rp.stop_tail()
    except Exception:
        pass

    # --- finalize ---
    log_tail = _read_log_tail(queue, task_id)
    _finalize(
        queue,
        config,
        task,
        exit_code=exit_code,
        log_tail=log_tail,
        tag_override=tag_override,
    )
    cleanup_all(home, task_id)
    return 0


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _monitor(
    home: Path,
    rp: RemoteProc,
    *,
    state: "SupervisorState",
    poll_s: float,
    queue: Queue,
    progress_cfg: Mapping[str, Any] | None,
    wandb_poll_interval_s: float,
    disk_quota: cfg.DiskQuotaConfig,
    notifications_cfg: cfg.NotificationsConfig,
    task: Task,
) -> tuple[int, str | None]:
    """Loop until the remote exits or a ``.cancel`` file appears.

    Returns ``(exit_code, tag_override)`` where ``tag_override`` is non-None
    when the caller wants ``retry.classify`` to be overruled (cancel, lost,
    disk-quota-kill).

    On separate clocks from ``poll_s``, also pulls WandB progress and probes
    remote disk usage. Failures inside either auxiliary path are swallowed —
    they must not affect cancel-detection or exit-probing.

    Also services per-task ``.freeze`` / ``.thaw`` flags: SIGSTOP / SIGCONT
    the remote process group, mutating ``state`` in-place and stamping the
    Task YAML so the dashboard renders the freeze badge. While ``state.frozen``
    is true, progress polls and disk-quota probes are skipped — the process
    isn't advancing, so the readings would be redundant.

    Progress poll preference order (in :func:`_poll_progress`):

    1. Filesystem sidecar (``<output_dir>/.odysseus_progress.json``) read
       via SSH. Available whenever the trainer wires
       :class:`atlas_commons.runtime.ProgressWriter` and the task command
       carries a parseable ``--output-dir``. No project config required.
    2. WandB API poll. Used only when the sidecar yields no reading and
       the project's config has a ``progress`` block plus the task has a
       captured ``wandb_run_url``.
    """
    last_progress_poll: float | None = None
    ticks_since_disk_probe = 0
    soft_warning_fired = False
    while True:
        if cancel_requested(home, rp.task_id):
            logger.info(
                "supervisor_cancel_received",
                extra={"task_id": rp.task_id, "frozen": state.frozen},
            )
            if state.frozen:
                # SIGTERM/SIGKILL queue but don't deliver to a stopped process
                # until SIGCONT runs. Wake the group first so the kill below
                # actually lands within the grace window instead of silently
                # falling through to the SIGKILL escalation.
                try:
                    rp.terminate(signal="CONT")
                except Exception:
                    pass
                state.frozen = False
                state.frozen_at = None
                _safe_write_state(home, state)
                _safe_update_task(queue, rp.task_id, frozen=False, frozen_at=None)
            try:
                rp.terminate(signal="TERM")
            except Exception:
                pass
            # Give the process group a grace period to shut down cleanly.
            deadline = time.monotonic() + _DEFAULT_TERMINATE_GRACE_S
            while time.monotonic() < deadline:
                probe = rp.check_exit()
                if probe.kind in ("exited", "lost"):
                    break
                time.sleep(1.0)
            else:
                probe = rp.check_exit()
            if probe.kind == "running":
                try:
                    rp.terminate(signal="KILL")
                except Exception:
                    pass
            return (retry.SSH_DROP_EXIT, "cancelled")

        if not state.frozen and freeze_requested(home, rp.task_id):
            logger.info("supervisor_freeze_received", extra={"task_id": rp.task_id})
            try:
                rp.terminate(signal="STOP")
                state.frozen = True
                state.frozen_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                _safe_write_state(home, state)
                _safe_update_task(queue, rp.task_id, frozen=True, frozen_at=state.frozen_at)
            except Exception as e:
                logger.warning(
                    "supervisor_freeze_failed",
                    extra={"task_id": rp.task_id, "error": str(e)},
                )
            consume_freeze(home, rp.task_id)

        if state.frozen and thaw_requested(home, rp.task_id):
            logger.info("supervisor_thaw_received", extra={"task_id": rp.task_id})
            try:
                rp.terminate(signal="CONT")
                state.frozen = False
                state.frozen_at = None
                _safe_write_state(home, state)
                _safe_update_task(queue, rp.task_id, frozen=False, frozen_at=None)
            except Exception as e:
                logger.warning(
                    "supervisor_thaw_failed",
                    extra={"task_id": rp.task_id, "error": str(e)},
                )
            consume_thaw(home, rp.task_id)

        probe = rp.check_exit()
        if probe.kind == "exited":
            return (probe.exit_code if probe.exit_code is not None else retry.SSH_DROP_EXIT, None)
        if probe.kind == "lost":
            return (retry.SSH_DROP_EXIT, "lost")

        if not state.frozen and wandb_poll_interval_s > 0:
            now = time.monotonic()
            if last_progress_poll is None or now - last_progress_poll >= wandb_poll_interval_s:
                last_progress_poll = now
                _poll_progress(queue, task, rp.worker, progress_cfg)

        if not state.frozen and disk_quota.enabled:
            ticks_since_disk_probe += 1
            if ticks_since_disk_probe >= disk_quota.probe_every_n_ticks:
                ticks_since_disk_probe = 0
                hard_kill, soft_warning_fired = _check_disk_quota(
                    rp,
                    queue=queue,
                    task=task,
                    quota=disk_quota,
                    soft_warning_fired=soft_warning_fired,
                    notifications_cfg=notifications_cfg,
                )
                if hard_kill:
                    return (retry.SIGKILL_EXIT, "disk-quota-kill")

        # running or probe_failed → keep polling
        time.sleep(poll_s)


def _safe_write_state(home: Path, state: "SupervisorState") -> None:
    try:
        write_state(home, state)
    except Exception:
        logger.warning("supervisor_state_write_failed", extra={"task_id": state.task_id})


def _safe_update_task(queue: Queue, task_id: str, **fields: Any) -> None:
    try:
        queue.update_task(task_id, **fields)
    except Exception:
        logger.warning(
            "supervisor_task_update_failed",
            extra={"task_id": task_id, "fields": list(fields)},
        )


def _check_disk_quota(
    rp: RemoteProc,
    *,
    queue: Queue,
    task: Task,
    quota: cfg.DiskQuotaConfig,
    soft_warning_fired: bool,
    notifications_cfg: cfg.NotificationsConfig,
) -> tuple[bool, bool]:
    """Probe remote disk usage; warn at soft, return ``True`` to hard-kill.

    Returns ``(hard_kill, soft_warning_fired_now)``. Probe failures (None
    return) leave both peak_disk_bytes and the warning flag untouched —
    fail-open so a flaky network can't spuriously abandon a long run.
    """
    bytes_used = rp.check_disk_usage(timeout_s=quota.probe_timeout_s)
    if bytes_used is None:
        return False, soft_warning_fired
    soft_threshold = int(quota.soft_gb * 1_000_000_000)
    hard_threshold = int(quota.hard_gb * 1_000_000_000)
    try:
        queue.update_task(rp.task_id, peak_disk_bytes=bytes_used)
    except Exception:  # pragma: no cover - defensive
        pass
    if bytes_used >= hard_threshold:
        logger.warning(
            "disk_quota_hard_kill",
            extra={
                "task_id": rp.task_id,
                "worker": rp.worker,
                "bytes": bytes_used,
                "hard_gb": quota.hard_gb,
            },
        )
        try:
            rp.terminate(signal="KILL")
        except Exception:
            pass
        return True, soft_warning_fired
    if not soft_warning_fired and bytes_used >= soft_threshold:
        logger.warning(
            "disk_quota_soft_warn",
            extra={
                "task_id": rp.task_id,
                "worker": rp.worker,
                "bytes": bytes_used,
                "soft_gb": quota.soft_gb,
            },
        )
        notifications_mod.dispatch(
            "disk_quota_warning",
            {
                "task_id": rp.task_id,
                "project": task.project,
                "worker": rp.worker,
                "bytes": bytes_used,
                "soft_gb": quota.soft_gb,
                "hard_gb": quota.hard_gb,
            },
            notifications_cfg,
        )
        return False, True
    return False, soft_warning_fired


def _poll_progress(
    queue: Queue,
    task: Task,
    worker: str,
    progress_cfg: Mapping[str, Any] | None,
) -> None:
    """Refresh ``progress_*`` fields on a running task's YAML.

    Tries the filesystem sidecar first (universal, no project config
    needed); falls back to WandB API polling when the sidecar is absent
    and the project has a ``progress`` config block. All errors are
    caught: any transient failure leaves the previous progress values in
    place; the UI staleness check handles the staleness display.

    Re-reads the task YAML inside the function so we pick up the latest
    ``wandb_run_url`` (set out-of-band by the URL sniffer in the drain
    thread).
    """
    task_id = task.id
    try:
        path = queue.running / f"{task_id}.yaml"
        if not path.exists():
            return
        fresh = Task.from_yaml_path(path)
        progress, source = _resolve_progress(fresh, worker, progress_cfg)
        if progress is None:
            return
        queue.update_task(
            task_id,
            progress_step=progress.step,
            progress_total=progress.total,
            progress_runtime_s=progress.runtime_s,
            progress_updated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        logger.info(
            "progress_updated",
            extra={
                "task_id": task_id,
                "source": source,
                "step": progress.step,
                "total": progress.total,
                "runtime_s": progress.runtime_s,
            },
        )
    except Exception as e:  # pragma: no cover - defensive
        logger.warning(
            "progress_poll_failed",
            extra={"task_id": task_id, "error": str(e)},
        )


def _resolve_progress(
    task: Task,
    worker: str,
    progress_cfg: Mapping[str, Any] | None,
) -> tuple[wandb_progress.Progress | None, str]:
    """Return ``(progress, source)``; ``source`` is ``"sidecar"`` or ``"wandb"``.

    Sidecar takes precedence over WandB so trainers that wire
    :class:`ProgressWriter` get progress without any project config.
    WandB is the fallback for projects whose trainers don't write the
    sidecar yet but already log to wandb live (exp-2, exp-7).
    """
    sidecar_path = sidecar_progress.progress_path_for(task.command, task.project)
    if sidecar_path is not None:
        progress = sidecar_progress.fetch_progress(worker, sidecar_path)
        if progress is not None:
            return progress, "sidecar"
    if progress_cfg:
        progress = wandb_progress.fetch_progress(task.wandb_run_url, progress_cfg)
        if progress is not None:
            return progress, "wandb"
    return None, "none"


def _on_wandb_url(queue: Queue, task_id: str, url: str) -> None:
    try:
        queue.update_task(task_id, wandb_run_url=url)
        logger.info("wandb_url", extra={"task_id": task_id, "url": url})
    except Exception as e:  # pragma: no cover - defensive
        logger.warning(
            "wandb_url_update_failed",
            extra={"task_id": task_id, "error": str(e)},
        )


def _read_log_tail(queue: Queue, task_id: str) -> str:
    path = queue.log_path(task_id)
    if not path.exists():
        return ""
    try:
        with path.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - _LOG_TAIL_BYTES))
            return f.read().decode(errors="replace")
    except OSError:
        return ""


# Exit codes that, *if* correlated with a worker hardware anomaly, are most
# likely a hardware blip rather than a user-script bug. Includes the SSH-drop
# / SIGKILL pair plus the common CUDA-init / driver-blip exits seen on
# worker-1's lockdown profile. Anything outside this set is left to the
# normal classifier — a user TypeError shouldn't be excused as a hw blip
# even if the worker happened to be hot.
_HW_BLIP_PLAUSIBLE_EXITS: frozenset[int] = frozenset({retry.SSH_DROP_EXIT, retry.SIGKILL_EXIT, 1})


def _classify_hardware_blip(
    task: Task,
    config: cfg.Config,
    exit_code: int,
) -> tuple[bool, str]:
    """Best-effort: return ``(True, reason)`` if the failure correlates with
    a recent worker thermal/power anomaly.

    Reads from ~/.odysseus/metrics.sqlite read-only. Disabled (returns
    ``(False, "")``) when:
      - metrics store is off in config,
      - max_transient_attempts is 0 (operator opt-out),
      - the task already used its transient budget,
      - the exit code isn't in :data:`_HW_BLIP_PLAUSIBLE_EXITS`,
      - the task hasn't been claimed (no worker / time anchor).
    Any exception is logged and treated as "no anomaly" — the regular
    retry path then takes over.
    """
    if not config.metrics.enabled:
        return False, ""
    if config.daemon.max_transient_attempts <= 0:
        return False, ""
    if task.transient_attempts >= config.daemon.max_transient_attempts:
        return False, ""
    if exit_code not in _HW_BLIP_PLAUSIBLE_EXITS:
        return False, ""
    if not task.worker or not task.claimed_at:
        return False, ""
    finished = task.finished_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        finish_unix = int(datetime.fromisoformat(finished).timestamp())
    except ValueError:
        return False, ""
    worker_name = next(
        (w.name for w in config.workers if w.ssh_host == task.worker),
        task.worker,
    )
    lookback_s = max(int(config.daemon.hw_anomaly_lookback_s), 1)
    baseline_s = max(int(config.daemon.hw_anomaly_baseline_s), lookback_s)
    try:
        store = MetricsStore(cfg.home_dir() / "metrics.sqlite")
        try:
            recent = store.samples_for_window(
                worker_name, finish_unix - lookback_s, finish_unix + 1
            )
            baseline = store.samples_for_window(
                worker_name, finish_unix - baseline_s, finish_unix - lookback_s
            )
        finally:
            store.close()
    except Exception:
        logger.exception("hw_blip_query_failed", extra={"task_id": task.id})
        return False, ""
    return retry.is_hardware_anomaly(recent, baseline)


def _record_task_resource_totals(task: Task, config: cfg.Config) -> None:
    """Aggregate worker samples taken during this attempt and add to totals.

    Best-effort. Runs at every finalize (success, failure, transient
    requeue) so a retried task's energy accumulates across attempts. Any
    exception is logged but never re-raised — accounting must not be
    able to wedge finalization.
    """
    if not config.metrics.enabled:
        return
    if not task.worker or not task.claimed_at:
        return
    finished = task.finished_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        t0 = int(datetime.fromisoformat(task.claimed_at).timestamp())
        # Half-open window — add 1s so a sample taken on the last tick is
        # included rather than missed by a strict <.
        t1 = int(datetime.fromisoformat(finished).timestamp()) + 1
    except ValueError:
        return
    if t1 <= t0:
        return
    # The daemon writes samples keyed by the logical worker name; task.worker
    # is the ssh-host string. They match for ATLAS-RL (config sets ssh_host
    # == name) but resolve through config to be defensive.
    worker_name = next(
        (w.name for w in config.workers if w.ssh_host == task.worker),
        task.worker,
    )
    try:
        store = MetricsStore(cfg.home_dir() / "metrics.sqlite")
        try:
            samples = store.samples_for_window(worker_name, t0, t1)
            totals = aggregate_window(samples, tick_interval_s=float(config.daemon.poll_interval_s))
            store.add_task_totals(task.id, totals)
        finally:
            store.close()
    except Exception:
        logger.exception("task_totals_record_failed", extra={"task_id": task.id})


def _finalize(
    queue: Queue,
    config: cfg.Config,
    task: Task,
    *,
    exit_code: int,
    log_tail: str,
    tag_override: str | None,
) -> None:
    """Classify + transition queue state + fire the appropriate hook."""
    # Energy/util accounting first, before any queue state move. Reads
    # from worker_samples written by the daemon during this attempt's
    # [claimed_at, finished_at) window. Always best-effort.
    _record_task_resource_totals(task, config)

    if exit_code == 0:
        try:
            queue.complete(task.id, 0)
        except FileNotFoundError:
            logger.warning("supervisor_complete_race", extra={"task_id": task.id})
            return
        logger.info(
            "task_finished",
            extra={"task_id": task.id, "worker": task.worker, "exit_code": 0},
        )
        _fire_hook(config, task, "on_success", queue.log_path(task.id), exit_code=0)
        return

    failure_class, is_transient, tag = retry.classify(exit_code, log_tail)
    # Supervisor-initiated terminations (cancel / orphan-sweep / lost worker /
    # disk-quota kill) carry their own labels. Cancel + lost preserve the
    # existing "force retry" semantics; disk-quota is non-transient because
    # the same task on a fresh slot would just hit the same quota again.
    if tag_override == "cancelled":
        tag = "cancelled"
        failure_class = retry.CLASS_KILLED_BY_USER
        is_transient = True
    elif tag_override == "lost":
        tag = "lost"
        failure_class = retry.CLASS_TRANSIENT_SSH
        is_transient = True
    elif tag_override == "disk-quota-kill":
        tag = "disk-quota-kill"
        failure_class = retry.CLASS_DISK_FULL
        is_transient = False
    elif tag_override is not None:
        tag = tag_override
        is_transient = True
    else:
        # Smart hardware-blip override only kicks in when no supervisor-
        # initiated tag is in play. Promotes a TRANSIENT_SSH or UNKNOWN
        # exit to TRANSIENT_HW when the worker had a thermal/power anomaly
        # in the lookback window — gets the dedicated retry budget.
        hw_blip, hw_reason = _classify_hardware_blip(task, config, exit_code)
        if hw_blip:
            tag = f"hw-blip:{hw_reason}"
            failure_class = retry.CLASS_TRANSIENT_HW
            is_transient = True

    if is_transient:
        _finalize_requeue_or_abandon(
            queue,
            config,
            task,
            reason=f"{tag} (exit {exit_code}) on {task.worker}",
            exit_code=exit_code,
            failure_class=failure_class,
        )
        return

    try:
        queue.complete(task.id, exit_code, failure_class=failure_class)
    except FileNotFoundError:
        logger.warning("supervisor_complete_race", extra={"task_id": task.id})
        return
    logger.info(
        "task_finished",
        extra={
            "task_id": task.id,
            "worker": task.worker,
            "exit_code": exit_code,
            "tag": tag,
            "failure_class": failure_class,
        },
    )
    _fire_hook(config, task, "on_failure", queue.log_path(task.id), exit_code=exit_code)


def _finalize_requeue_or_abandon(
    queue: Queue,
    config: cfg.Config,
    task: Task,
    *,
    reason: str,
    exit_code: int | None,
    failure_class: str | None = None,
) -> None:
    is_hw_blip = failure_class == retry.CLASS_TRANSIENT_HW
    if is_hw_blip:
        max_attempts = max(int(config.daemon.max_transient_attempts), 0)
        attempt_number = task.transient_attempts + 1
        budget_label = "transient_attempts"
    else:
        max_attempts = config.max_attempts_for(task)
        attempt_number = task.attempts + 1
        budget_label = "attempts"

    if attempt_number >= max_attempts:
        try:
            queue.abandon(
                task.id,
                reason=f"{reason} ({budget_label}={attempt_number} >= {max_attempts})",
                failure_class=failure_class,
            )
        except FileNotFoundError:
            logger.warning("supervisor_abandon_race", extra={"task_id": task.id})
            return
        logger.warning(
            "task_abandoned",
            extra={
                "task_id": task.id,
                "reason": reason,
                budget_label: attempt_number,
                "failure_class": failure_class,
            },
        )
        _fire_hook(config, task, "on_failure", queue.log_path(task.id), exit_code=exit_code)
        return

    if is_hw_blip:
        delay = float(config.daemon.transient_retry_delay_s)
    else:
        delay = retry.compute_backoff(task.attempts, config.daemon.retry)
    next_at = retry.next_retry_iso(delay)
    _append_retry_banner(queue, task.id, attempt_number, task.worker, reason)
    try:
        queue.requeue(
            task.id,
            next_retry_at=next_at,
            last_error=reason,
            failure_class=failure_class,
            transient=is_hw_blip,
        )
    except FileNotFoundError:
        logger.warning("supervisor_requeue_race", extra={"task_id": task.id})
        return
    logger.info(
        "task_requeued",
        extra={
            "task_id": task.id,
            "reason": reason,
            "attempt": attempt_number,
            "max_attempts": max_attempts,
            "budget": budget_label,
            "retry_in_s": int(delay),
            "failure_class": failure_class,
        },
    )


def _append_retry_banner(
    queue: Queue, task_id: str, attempt: int, worker: str | None, reason: str
) -> None:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    banner = f"\n=== attempt {attempt} on {worker or '?'} at {now}: {reason} ===\n"
    try:
        with queue.log_path(task_id).open("a", encoding="utf-8") as f:
            f.write(banner)
    except OSError:
        pass


def _fire_hook(
    config: cfg.Config,
    task: Task,
    event: str,
    log_path: Path,
    *,
    exit_code: int | None = None,
) -> None:
    """Fire ``on_start`` / ``on_success`` / ``on_failure`` project hook.

    Spins up a thread-pool per supervisor (cheap; ~2 threads). Failures are
    logged and never propagate — hook misbehaviour must not keep a task
    from finalising.
    """
    project_cfg = config.project(task.project)
    if not project_cfg:
        return
    runner = hooks_mod.HookRunner(timeout_s=config.daemon.hook_timeout_s)
    try:
        runner.fire(
            event,
            task,
            project_cfg,
            exit_code=exit_code,
            log_path=str(log_path),
        )
    except Exception:
        logger.exception("supervisor_hook_failed", extra={"task_id": task.id})
    finally:
        # ``HookRunner.shutdown(wait=False)`` lets in-flight hook commands
        # finish in the background even after supervise() returns.
        try:
            runner.shutdown(wait=False)
        except Exception:
            pass
