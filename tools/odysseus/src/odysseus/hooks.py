"""Project lifecycle hooks.

Fires shell commands on the Mac (not on workers) at task-state transitions:

  * ``on_start``   — a task has been claimed and its subprocess spawned
  * ``on_success`` — a task landed in done/ with exit code 0
  * ``on_failure`` — a task landed in failed/ with a non-zero exit code

Configured per project in ``~/.odysseus/config.yaml``:

    projects:
      exp-2-progressive-sensory-development:
        hooks:
          on_success:
            - "python scripts/check_results.py {task_id}"
          on_failure:
            - "python scripts/notify_failure.py {project} {task_id} {exit_code}"

Hooks run in a small ``ThreadPoolExecutor`` so a slow hook cannot stall the
daemon tick. Each hook is hard-capped at ``hook_timeout_s`` (60 s default).
Failures are logged but never propagate — hooks are advisory.
"""

from __future__ import annotations

import logging
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from .models import Task

logger = logging.getLogger("odysseus.hooks")

HookEvent = Literal["on_start", "on_success", "on_failure"]

_ALL_EVENTS: tuple[HookEvent, ...] = ("on_start", "on_success", "on_failure")


def resolve_hooks(project_config: dict, event: HookEvent) -> list[str]:
    """Return the ordered list of command templates configured for ``event``.

    Missing / malformed ``hooks`` blocks yield an empty list — hooks are fully
    optional.
    """
    hooks = project_config.get("hooks")
    if not isinstance(hooks, dict):
        return []
    raw = hooks.get(event) or []
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    return [str(x) for x in raw if x]


def render_command(
    template: str,
    task: Task,
    *,
    exit_code: int | None = None,
    log_path: str | None = None,
) -> str:
    """Substitute ``{task_id} {project} {campaign_id} {worker} {exit_code}
    {log_path}`` into a hook template.

    Missing values are rendered as empty strings so a template referencing
    ``{campaign_id}`` on an uncategorized task still produces a valid shell
    command.
    """
    values = {
        "task_id": task.id,
        "project": task.project,
        "campaign_id": task.campaign or "",
        "worker": task.worker or "",
        "exit_code": "" if exit_code is None else str(exit_code),
        "log_path": log_path or "",
    }
    return template.format(**values)


class HookRunner:
    """Background executor for project hooks.

    The daemon wires one instance in ``Daemon.__init__`` and calls ``fire``
    after each lifecycle transition. Jobs run on a dedicated thread pool
    (``max_workers=2`` by default) so slow user scripts never block the tick.
    """

    def __init__(self, timeout_s: float = 60.0, max_workers: int = 2) -> None:
        self.timeout_s = float(timeout_s)
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="odysseus-hook")

    def fire(
        self,
        event: HookEvent,
        task: Task,
        project_config: dict,
        *,
        exit_code: int | None = None,
        log_path: str | None = None,
    ) -> int:
        """Queue every configured template for ``event`` on the thread pool.

        Returns the number of hooks scheduled (useful for tests). Returns 0
        when no hooks are configured for the event.
        """
        templates = resolve_hooks(project_config, event)
        if not templates:
            return 0
        for template in templates:
            rendered = render_command(template, task, exit_code=exit_code, log_path=log_path)
            self._pool.submit(self._run_one, event, task.id, rendered)
        return len(templates)

    def shutdown(self, wait: bool = False) -> None:
        self._pool.shutdown(wait=wait, cancel_futures=True)

    def _run_one(self, event: HookEvent, task_id: str, command: str) -> None:
        try:
            argv = shlex.split(command)
        except ValueError as e:
            logger.warning(
                "hook_parse_failed",
                extra={"event": event, "task_id": task_id, "error": str(e)},
            )
            return
        if not argv:
            return
        try:
            proc = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
        except subprocess.TimeoutExpired:
            logger.warning(
                "hook_timeout",
                extra={
                    "event": event,
                    "task_id": task_id,
                    "command": command,
                    "timeout_s": self.timeout_s,
                },
            )
            return
        except OSError as e:
            logger.warning(
                "hook_spawn_failed",
                extra={
                    "event": event,
                    "task_id": task_id,
                    "command": command,
                    "error": str(e),
                },
            )
            return
        if proc.returncode == 0:
            logger.info(
                "hook_ran",
                extra={"event": event, "task_id": task_id, "command": command},
            )
        else:
            logger.warning(
                "hook_failed",
                extra={
                    "event": event,
                    "task_id": task_id,
                    "command": command,
                    "exit_code": proc.returncode,
                    "stderr": (proc.stderr or "")[-512:],
                },
            )


__all__ = [
    "HookEvent",
    "HookRunner",
    "render_command",
    "resolve_hooks",
    "_ALL_EVENTS",
]
