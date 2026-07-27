"""SSH command construction for remote-detached task dispatch.

Every helper here builds the remote one-liner that runs work under
``setsid nohup bash -c ...`` on the worker; logs, pid and exit code persist
under :data:`REMOTE_WORK_DIR`, keyed by ``task_id``. SSH disconnection does
not kill the remote process, so the admission daemon and per-task
supervisor are both freely restartable.

Two env-var injections in :func:`build_launch_command` are load-bearing:

* ``JAX_PLATFORM_NAME=cpu`` — prevents JAX/Craftax from fighting PyTorch
  for the GPU on every thesis experiment.
* ``PYTHONUNBUFFERED=1`` — forces line-buffered Python stdout so the
  ``wandb.init()`` URL line reaches the supervisor's tail-drain promptly.
  Without it, Python switches to 8 KB block buffering when stdout is a
  redirected file (which it is under ``setsid nohup … >log``), and the
  WandB URL sniffer never fires, leaving ``wandb_run_url`` null and the
  dashboard's percent bar stuck at ``—`` for the lifetime of the run.

Builders:

* :func:`build_launch_command` — start a detached task and return its remote PID.
* :func:`build_tail_command` — long-lived ``tail -F`` for log mirroring.
* :func:`build_probe_command` — one-shot ``RUNNING / EXIT=<n> / LOST`` status.
* :func:`build_disk_probe_command` — combined ``du -bc`` of task sidecars.
* :func:`build_validate_command` — pre-flight cwd / script / venv / syntax check.
* :func:`build_terminate_command` — signal the remote process group.
"""

from __future__ import annotations

import shlex

REMOTE_WORK_DIR = "/tmp/odysseus"
"""Per-worker directory for detached task artefacts (pid / log / exit file).

Under ``/tmp`` so a worker reboot naturally sweeps stale state; one dir per
worker, not per task — task_id disambiguates file names.
"""


def _ssh_bash(worker: str, remote: str) -> list[str]:
    """Wrap a remote shell one-liner in the standard ssh argv shape."""
    return ["ssh", "-o", "BatchMode=yes", worker, "bash", "-lc", shlex.quote(remote)]


def _remote_paths(task_id: str) -> tuple[str, str, str]:
    """Return (log, pid, exit) remote file paths for ``task_id``."""
    quoted = shlex.quote(task_id)
    return (
        f"{REMOTE_WORK_DIR}/{quoted}.log",
        f"{REMOTE_WORK_DIR}/{quoted}.pid",
        f"{REMOTE_WORK_DIR}/{quoted}.exit",
    )


def build_launch_command(worker: str, project: str, task_id: str, command: str) -> list[str]:
    """Launch ``command`` on ``worker`` detached from the SSH session.

    The SSH call returns immediately after printing the remote PID on stdout.
    The work runs under ``setsid nohup bash -c ...`` in a new session, so an
    SSH disconnect or daemon restart does not terminate the remote process.

    On the remote, under :data:`REMOTE_WORK_DIR`:

    * ``<task_id>.log``   — merged stdout + stderr
    * ``<task_id>.pid``   — remote PID (also echoed to stdout of this call)
    * ``<task_id>.exit``  — exit code, written only after the command returns

    The stale ``<task_id>.exit`` from any prior attempt is removed *before* the
    new process is spawned. Task ids are reused verbatim across requeues, and
    :func:`build_probe_command` checks ``.exit`` first — so a leftover exit file
    would make the supervisor finalise the fresh attempt instantly (reading the
    old code) and orphan the just-launched remote process. Clearing it here is
    load-bearing for requeue/preemption correctness.
    """
    log_path, pid_path, exit_path = _remote_paths(task_id)
    qproject = shlex.quote(project)
    inner = f"JAX_PLATFORM_NAME=cpu PYTHONUNBUFFERED=1 {command}; echo $? > {exit_path}"
    # Brace group keeps mkdir/cd in the foreground and scopes `&` to setsid
    # alone. `$!` is visible inside the brace group (unlike `( … )` subshells).
    remote = (
        f"mkdir -p {REMOTE_WORK_DIR} && "
        f"rm -f {exit_path} && "
        f"cd /home/ivantha/projects/{qproject} && "
        f"{{ setsid nohup bash -c {shlex.quote(inner)} "
        f"</dev/null >{log_path} 2>&1 & "
        f"pid=$!; echo $pid > {pid_path}; echo $pid; }}"
    )
    return _ssh_bash(worker, remote)


def build_tail_command(worker: str, task_id: str, *, from_start: bool = True) -> list[str]:
    """Long-lived ``tail -F`` of a remote task log. Respawnable on SSH drop.

    ``from_start=True`` (default) uses ``-n +1`` to replay from the first
    line — what a fresh launch wants so the WandB URL is captured.
    ``from_start=False`` uses ``-n 0`` to start from the current end — what
    a daemon-restart reattach wants so it doesn't duplicate the existing
    log mirror on disk.
    """
    log_path, _, _ = _remote_paths(task_id)
    flag = "-n +1" if from_start else "-n 0"
    remote = f"tail {flag} -F {log_path}"
    return _ssh_bash(worker, remote)


def build_probe_command(worker: str, task_id: str) -> list[str]:
    """One-shot status probe; stdout is exactly one of::

    EXIT=<int>   task finished; value is the captured exit code
    RUNNING      task pid is alive
    LOST         pid is dead and no exit file was written
    """
    _, pid_path, exit_path = _remote_paths(task_id)
    remote = (
        f"if [ -f {exit_path} ]; then "
        f"echo EXIT=$(cat {exit_path}); "
        f"elif [ -f {pid_path} ] && kill -0 $(cat {pid_path}) 2>/dev/null; then "
        f"echo RUNNING; "
        f"else "
        f"echo LOST; "
        f"fi"
    )
    return _ssh_bash(worker, remote)


def build_disk_probe_command(
    worker: str, task_id: str, paths: list[str] | None = None
) -> list[str]:
    """Probe combined disk usage of ``paths`` on ``worker``; default = task sidecars.

    Output is a single line with the byte total. Missing files are silently
    skipped (``2>/dev/null``). If no paths exist, stdout is empty — the caller
    treats that as zero bytes consumed.

    Defaults to the three remote artefacts under
    :data:`REMOTE_WORK_DIR` that the launch family writes
    (``<task_id>.{log,pid,exit}``); callers may pass explicit paths to also
    cover per-project checkpoint directories etc.
    """
    if paths is None:
        log_path, pid_path, exit_path = _remote_paths(task_id)
        paths = [log_path, pid_path, exit_path]
    quoted = " ".join(shlex.quote(p) for p in paths)
    remote = f"du -bc {quoted} 2>/dev/null | tail -1"
    return _ssh_bash(worker, remote)


def build_validate_command(worker: str, project: str, command: str) -> list[str]:
    """Pre-flight validation probe. One ssh round-trip; one JSON line on stdout.

    Checks four things on the worker before the dispatcher writes the task
    to ``queued/``:

      * ``cwd``    — ``/home/ivantha/projects/<project>/`` exists.
      * ``script`` — the first ``.py`` / ``.sh`` argv token in ``command``
                     resolves to a file inside the cwd.
      * ``venv``   — a ``.venv`` directory exists at the cwd root.
      * ``syntax`` — ``bash -n`` parses the command without error.

    Output line shape (always JSON, even on failure):
    ``{"cwd":bool,"script":bool,"venv":bool,"syntax":bool,"script_path":"…"}``
    The caller treats a non-JSON / empty stdout as "probe failed; fail open".
    """
    qproject = shlex.quote(project)
    qcommand = shlex.quote(command)
    fail_payload = '{"cwd":false,"script":false,"venv":false,"syntax":false,"script_path":""}'
    remote = (
        f'cwd_path="/home/ivantha/projects/{qproject}"; '
        'if [ ! -d "$cwd_path" ]; then '
        f"  printf '{fail_payload}\\n'; "
        "  exit 0; "
        "fi; "
        f'cd "$cwd_path"; '
        f"script=$(printf '%s' {qcommand} | grep -oE '[^[:space:]]+\\.(py|sh)' | head -1); "
        '[ -n "$script" ] && [ -f "$script" ] && script_ok=true || script_ok=false; '
        '[ -d ".venv" ] && venv_ok=true || venv_ok=false; '
        f"bash -n -c {qcommand} 2>/dev/null && syntax_ok=true || syntax_ok=false; "
        'printf \'{"cwd":true,"script":%s,"venv":%s,"syntax":%s,"script_path":"%s"}\\n\' '
        '"$script_ok" "$venv_ok" "$syntax_ok" "$script"'
    )
    return _ssh_bash(worker, remote)


def build_terminate_command(worker: str, task_id: str, signal: str = "TERM") -> list[str]:
    """Send a signal to the remote task's process group.

    Uses ``kill -<signal> -<pid>`` — the leading minus makes ``kill`` treat
    the argument as a process-group id. Because the task was launched under
    ``setsid``, pid == pgid, so this signals the whole tree.
    """
    _, pid_path, _ = _remote_paths(task_id)
    remote = (
        f"if [ -f {pid_path} ]; then "
        f"kill -{signal} -$(cat {pid_path}) 2>/dev/null || true; "
        f"fi"
    )
    return _ssh_bash(worker, remote)
