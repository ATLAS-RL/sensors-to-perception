"""Pre-flight enqueue validation against a candidate worker.

Catches typo'd script paths, missing .venv directories, and obvious shell-
syntax errors at ``odysseus enqueue`` time, before the task YAML lands in
``queued/`` and a slot is wasted on a doomed run.

Best-effort by design: if no candidate worker is reachable (all SSH probes
fail), the validator returns a result with ``no_reachable_worker=True`` and
the CLI proceeds with the enqueue — we don't block the queue on an
upstream connectivity issue.

Hard failures (cwd missing, script missing, venv missing, syntax broken)
on a reachable worker are returned as boolean flags. The CLI maps these
to a non-zero exit unless ``--force`` is passed.
"""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass, field
from typing import Iterable

from .config import WorkerConfig
from .ssh import build_validate_command

logger = logging.getLogger("odysseus.preflight")


@dataclass
class PreflightResult:
    """Outcome of one pre-flight check.

    ``worker_used`` is the name of the worker that returned the result,
    or ``None`` when no probe succeeded. ``errors`` lists user-readable
    error strings for any failed check; an empty list means "all good".
    """

    cwd_ok: bool = False
    script_ok: bool = False
    venv_ok: bool = False
    syntax_ok: bool = False
    script_path: str = ""
    worker_used: str | None = None
    no_reachable_worker: bool = False
    errors: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """True iff a worker answered AND every check passed."""
        if self.no_reachable_worker:
            return False
        return self.cwd_ok and self.script_ok and self.venv_ok and self.syntax_ok


def validate(
    project: str,
    command: str,
    candidate_workers: Iterable[WorkerConfig],
    *,
    timeout_s: float = 5.0,
) -> PreflightResult:
    """Probe each candidate in order; return the first successful response.

    Each probe runs the SSH validator script (see
    :func:`odysseus.ssh.build_validate_command`); we accept the first
    JSON response and stop. If every candidate is unreachable / times out,
    return a result with ``no_reachable_worker=True`` and let the caller
    decide whether to proceed.
    """
    candidates = list(candidate_workers)
    if not candidates:
        return PreflightResult(
            no_reachable_worker=True,
            errors=["no candidate workers configured"],
        )

    last_exception: Exception | None = None
    for worker in candidates:
        argv = build_validate_command(worker.ssh_host, project, command)
        try:
            proc = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as e:
            last_exception = e
            logger.debug(
                "preflight_probe_timeout",
                extra={"worker": worker.name, "timeout_s": timeout_s},
            )
            continue
        except Exception as e:  # pragma: no cover - defensive
            last_exception = e
            logger.debug(
                "preflight_probe_failed",
                extra={"worker": worker.name, "error": str(e)},
            )
            continue

        # We don't care about stderr for validation — the script writes JSON
        # to stdout even on hard failures (cwd missing).
        line = (proc.stdout or "").strip().splitlines()
        if not line:
            last_exception = RuntimeError(f"empty validator response from {worker.name}")
            continue
        try:
            payload = json.loads(line[-1])
        except json.JSONDecodeError as e:
            last_exception = e
            continue
        return _result_from_payload(worker.name, payload)

    err = f"no candidate worker reachable; last error: {last_exception!r}"
    return PreflightResult(no_reachable_worker=True, errors=[err])


def _result_from_payload(worker_name: str, payload: dict) -> PreflightResult:
    """Materialise a ``PreflightResult`` from the validator's JSON line."""
    cwd_ok = bool(payload.get("cwd"))
    script_ok = bool(payload.get("script"))
    venv_ok = bool(payload.get("venv"))
    syntax_ok = bool(payload.get("syntax"))
    script_path = str(payload.get("script_path") or "")

    errors: list[str] = []
    if not cwd_ok:
        errors.append("project directory missing on worker (looked under /home/ivantha/projects/)")
    else:
        if not script_ok:
            errors.append(
                f"script not found at expected path "
                f"({script_path or '<no .py/.sh token detected>'})"
            )
        if not venv_ok:
            errors.append(".venv directory missing in project root")
        if not syntax_ok:
            errors.append("`bash -n` rejected the command — likely a quoting/syntax error")

    return PreflightResult(
        cwd_ok=cwd_ok,
        script_ok=script_ok,
        venv_ok=venv_ok,
        syntax_ok=syntax_ok,
        script_path=script_path,
        worker_used=worker_name,
        no_reachable_worker=False,
        errors=errors,
    )


def candidate_workers(
    workers: Iterable[WorkerConfig],
    *,
    exclude: Iterable[str] | None = None,
) -> list[WorkerConfig]:
    """Filter ``workers`` by removing ssh-host or name matches in ``exclude``.

    Used by the CLI to honour the project's ``default_exclude_workers``
    constraint when picking pre-flight probe candidates.
    """
    excluded = set(exclude or [])
    return [w for w in workers if w.name not in excluded and w.ssh_host not in excluded]
