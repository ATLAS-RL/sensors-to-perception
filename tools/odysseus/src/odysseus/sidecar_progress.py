"""Pull per-task progress from a filesystem sidecar on the worker.

Trainers that import :class:`atlas_commons.runtime.ProgressWriter` write a
tiny JSON file at ``<output_dir>/.odysseus_progress.json`` per the
sidecar contract documented in atlas-commons. The supervisor's
``_monitor`` loop calls :func:`fetch_progress` once per
``daemon.wandb_poll_interval_s`` for each running task, prefers the
sidecar reading when present, and falls back to
:mod:`odysseus.wandb_progress` when the trainer is wandb-instrumented.

The sidecar path is derived by parsing ``--output-dir`` out of the task
command; relative paths are resolved against the project's remote
working directory (``/home/ivantha/projects/<project>/``) so the
returned path is absolute on the worker.

Robustness contract: every public function returns ``None`` rather than
raising. SSH timeouts, missing files, malformed JSON, permission
errors — all map to ``None``. The supervisor's main loop must not be
blocked by the progress-display path.
"""

from __future__ import annotations

import json
import logging
import re
import shlex
import subprocess
from pathlib import PurePosixPath
from typing import Optional

from .wandb_progress import Progress

logger = logging.getLogger("odysseus.sidecar_progress")

SIDECAR_FILENAME = ".odysseus_progress.json"
"""Mirrors ``atlas_commons.runtime.SIDECAR_FILENAME``. Kept duplicated here
so odysseus has no runtime dependency on atlas-commons; the value is a
stable contract between the two repos."""

REMOTE_PROJECT_PARENT = "/home/ivantha/projects"
"""Parent directory of project working trees on every worker. Mirrors the
``cd /home/ivantha/projects/<project>`` line in ``ssh.build_launch_command``;
must stay in sync with that hardcoded path."""

_SSH_TIMEOUT_S = 5
_OUTPUT_DIR_RE = re.compile(r"--output[-_]dir(?:=|\s+)(\S+)")


def parse_output_dir(command: str) -> Optional[PurePosixPath]:
    """Extract ``--output-dir <path>`` (or ``--output_dir=<path>``) from a command.

    Returns the path as a :class:`PurePosixPath` (workers are Linux). The
    command can be the full task ``command`` field — quoting and the
    surrounding flags are tolerated. Returns ``None`` if no
    ``--output-dir`` flag is present.
    """
    if not command:
        return None
    match = _OUTPUT_DIR_RE.search(command)
    if match is None:
        return None
    raw = match.group(1)
    raw = raw.strip("'\"")
    return PurePosixPath(raw) if raw else None


def progress_path_for(command: str, project: str) -> Optional[PurePosixPath]:
    """Return the absolute remote sidecar path for a task, or ``None``.

    Resolves a relative ``--output-dir`` against the project's remote
    working directory at ``/home/ivantha/projects/<project>/``. An
    absolute ``--output-dir`` is used verbatim. The trailing
    ``.odysseus_progress.json`` is the canonical sidecar filename.
    """
    out = parse_output_dir(command)
    if out is None:
        return None
    if not out.is_absolute():
        out = PurePosixPath(REMOTE_PROJECT_PARENT) / project / out
    return out / SIDECAR_FILENAME


def fetch_progress(worker: str, remote_path: PurePosixPath) -> Optional[Progress]:
    """SSH-cat the sidecar at ``remote_path`` on ``worker`` and parse it.

    Returns a :class:`Progress` on success. ``None`` for any of:

    * SSH unreachable, auth failure, or timeout
    * file missing on the worker
    * empty / malformed JSON
    * required fields (``step``, ``total``) missing or non-numeric
    * ``total`` non-positive

    The supervisor calls this on its existing wandb-poll cadence; cost
    is one SSH round-trip + a few-byte read.
    """
    if not worker or remote_path is None:
        return None
    quoted = shlex.quote(str(remote_path))
    argv = ["ssh", "-o", "BatchMode=yes", worker, "cat", quoted]
    try:
        result = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=_SSH_TIMEOUT_S,
        )
    except (subprocess.TimeoutExpired, OSError) as e:
        logger.debug("sidecar_ssh_failed", extra={"worker": worker, "error": str(e)})
        return None
    if result.returncode != 0 or not result.stdout.strip():
        return None
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        logger.debug("sidecar_invalid_json", extra={"worker": worker, "path": str(remote_path)})
        return None
    return _progress_from_payload(payload)


def _progress_from_payload(payload: object) -> Optional[Progress]:
    """Validate and convert a parsed JSON payload into a :class:`Progress`.

    Tolerates missing ``runtime_s`` (defaults to 0.0 — the dashboard ETA
    will show ``—`` until enough samples accumulate, same as wandb path).
    """
    if not isinstance(payload, dict):
        return None
    step_raw = payload.get("step")
    total_raw = payload.get("total")
    runtime_raw = payload.get("runtime_s")
    if step_raw is None or total_raw is None:
        return None
    try:
        step = int(step_raw)
        total = int(total_raw)
        runtime_s = float(runtime_raw) if runtime_raw is not None else 0.0
    except (TypeError, ValueError):
        return None
    if total <= 0:
        return None
    return Progress(step=step, total=total, runtime_s=runtime_s)
