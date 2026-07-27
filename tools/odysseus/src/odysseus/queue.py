"""Filesystem-backed queue FSM.

State = which subdirectory a task YAML sits in: queued/ -> running/ -> done/ | failed/.
Atomic `rename()` is the state transition; the daemon is the single writer so no
locks are needed. Task execution is idempotent (seed runners skip completed
results.json), so at-least-once delivery is sufficient.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .models import QueueStats, Task, TaskState


class DuplicateTaskError(Exception):
    """Raised by ``Queue.enqueue(..., dedup=True)`` when the new task's
    fingerprint already exists in queued/ or running/."""

    def __init__(self, task_id: str, fingerprint: str, existing_id: str) -> None:
        super().__init__(
            f"Duplicate task: {task_id} (fingerprint={fingerprint[:12]}...) "
            f"matches existing {existing_id}"
        )
        self.task_id = task_id
        self.fingerprint = fingerprint
        self.existing_id = existing_id


def _bucket_month(finished_at: str | None, mtime: float) -> str:
    """Return ``YYYY-MM`` from ``finished_at`` ISO string, else from file mtime."""
    if finished_at:
        try:
            return datetime.fromisoformat(finished_at).strftime("%Y-%m")
        except ValueError:
            pass
    return datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m")


class Queue:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.queued = self.root / "queued"
        self.running = self.root / "running"
        self.done = self.root / "done"
        self.failed = self.root / "failed"
        self.archive = self.root / "archive"
        self.logs = self.root.parent / "logs"
        for d in (self.queued, self.running, self.done, self.failed, self.logs):
            d.mkdir(parents=True, exist_ok=True)
        # archive/ is lazily created when first needed by archive_older_than.

    # --- writes ---

    def enqueue(self, task: Task, *, dedup: bool = False) -> Path:
        if self._find_anywhere(task.id):
            raise FileExistsError(f"Task {task.id} already exists in queue")
        if dedup:
            fp = task.fingerprint()
            existing = self.find_by_fingerprint(fp)
            if existing is not None:
                raise DuplicateTaskError(task_id=task.id, fingerprint=fp, existing_id=existing.id)
        path = self.queued / f"{task.id}.yaml"
        path.write_text(task.to_yaml())
        return path

    def find_by_fingerprint(
        self,
        fingerprint: str,
        *,
        states: tuple[TaskState, ...] = (TaskState.QUEUED, TaskState.RUNNING),
    ) -> Task | None:
        """Return the first active task whose fingerprint matches, or None.

        Only scans queued/ and running/ by default — completed tasks are
        considered "already done" and are not treated as duplicates.
        """
        dir_map = {
            TaskState.QUEUED: self.queued,
            TaskState.RUNNING: self.running,
            TaskState.DONE: self.done,
            TaskState.FAILED: self.failed,
        }
        for state in states:
            for p in dir_map[state].glob("*.yaml"):
                try:
                    t = Task.from_yaml_path(p)
                except Exception:
                    continue
                if t.fingerprint() == fingerprint:
                    return t
        return None

    def claim(self, task_id: str, worker: str) -> Task:
        src = self.queued / f"{task_id}.yaml"
        if not src.exists():
            raise FileNotFoundError(f"Not queued: {task_id}")
        task = Task.from_yaml_path(src)
        task.worker = worker
        task.claimed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        dst = self.running / src.name
        src.write_text(task.to_yaml())
        os.rename(src, dst)
        return task

    def complete(
        self,
        task_id: str,
        exit_code: int,
        *,
        failure_class: str | None = None,
    ) -> None:
        self._finish(
            task_id,
            exit_code,
            self.done if exit_code == 0 else self.failed,
            failure_class=failure_class,
        )

    def fail(self, task_id: str, exit_code: int) -> None:
        self._finish(task_id, exit_code, self.failed)

    def requeue(
        self,
        task_id: str,
        *,
        next_retry_at: str | None = None,
        last_error: str | None = None,
        failure_class: str | None = None,
        transient: bool = False,
    ) -> Task:
        """Move a task back to queued/ for another attempt.

        ``transient=True`` increments ``transient_attempts`` instead of
        ``attempts``. Used by the smart hardware-blip retry path so a
        worker thermal spike doesn't burn the user's normal retry budget.
        """
        src = self._find_anywhere(task_id)
        if src is None:
            raise FileNotFoundError(task_id)
        task = Task.from_yaml_path(src)
        if transient:
            task.transient_attempts += 1
        else:
            task.attempts += 1
        task.worker = None
        task.claimed_at = None
        task.finished_at = None
        task.exit_code = None
        task.failure_reason = None
        task.next_retry_at = next_retry_at
        if last_error is not None:
            task.last_error = last_error
        if failure_class is not None:
            task.failure_class = failure_class
        dst = self.queued / src.name
        src.write_text(task.to_yaml())
        os.rename(src, dst)
        return task

    def abandon(
        self,
        task_id: str,
        reason: str,
        *,
        failure_class: str | None = None,
    ) -> Task:
        """Move a task to failed/ with a failure_reason (no retry)."""
        src = self._find_anywhere(task_id)
        if src is None:
            raise FileNotFoundError(task_id)
        task = Task.from_yaml_path(src)
        task.failure_reason = reason
        task.finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if failure_class is not None:
            task.failure_class = failure_class
        dst = self.failed / src.name
        src.write_text(task.to_yaml())
        os.rename(src, dst)
        return task

    def cancel(self, task_id: str) -> None:
        src = self.queued / f"{task_id}.yaml"
        if not src.exists():
            raise FileNotFoundError(f"Not queued: {task_id}")
        src.unlink()

    def update_task(self, task_id: str, **fields: object) -> Task | None:
        """Patch optional fields on a task YAML in place, wherever it sits.

        Used by callers that observe data out-of-band from the FSM transitions
        (e.g. the runner's drain thread scraping a WandB URL). Locates the task
        across all four state directories, updates the listed fields, and
        rewrites the YAML at its current location. A concurrent daemon
        ``os.rename()`` may race us; the write still lands at the path we saw,
        which is acceptable — the daemon re-reads from disk on its next touch.
        Returns the updated ``Task``, or ``None`` if the task disappeared.
        """
        src = self._find_anywhere(task_id)
        if src is None:
            return None
        task = Task.from_yaml_path(src)
        for k, v in fields.items():
            setattr(task, k, v)
        dst = self._find_anywhere(task_id) or src
        dst.write_text(task.to_yaml())
        return task

    def bump(self, task_id: str, delta: int = 5) -> int:
        """Add ``delta`` to a queued task's priority; return the new value."""
        src = self.queued / f"{task_id}.yaml"
        if not src.exists():
            raise FileNotFoundError(f"Not queued: {task_id}")
        t = Task.from_yaml_path(src)
        t.priority += delta
        src.write_text(t.to_yaml())
        return t.priority

    def set_priority(self, task_id: str, value: int) -> int:
        """Set a queued task's priority to ``value``; return the new value."""
        src = self.queued / f"{task_id}.yaml"
        if not src.exists():
            raise FileNotFoundError(f"Not queued: {task_id}")
        t = Task.from_yaml_path(src)
        t.priority = value
        src.write_text(t.to_yaml())
        return t.priority

    def archive_older_than(self, days: int, *, dry_run: bool = False) -> dict[str, int]:
        """Move done/failed YAMLs and their log files older than ``days`` to ``archive/YYYY-MM/``.

        Partitioning key: prefer the task's ``finished_at`` ISO timestamp;
        fall back to the file's mtime. Safe to call repeatedly — idempotent
        because already-archived files don't live in done/ or failed/.
        """
        if days <= 0:
            return {"done": 0, "failed": 0, "logs": 0, "skipped": 0}
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        counts = {"done": 0, "failed": 0, "logs": 0, "skipped": 0}
        for state_name, src_dir in (("done", self.done), ("failed", self.failed)):
            for p in src_dir.glob("*.yaml"):
                try:
                    stat = p.stat()
                except OSError:
                    counts["skipped"] += 1
                    continue
                if datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc) >= cutoff:
                    continue
                try:
                    t = Task.from_yaml_path(p)
                except Exception:
                    counts["skipped"] += 1
                    continue
                month = _bucket_month(t.finished_at, stat.st_mtime)
                if dry_run:
                    counts[state_name] += 1
                    continue
                month_dir = self.archive / month / state_name
                month_dir.mkdir(parents=True, exist_ok=True)
                try:
                    os.rename(p, month_dir / p.name)
                except OSError:
                    counts["skipped"] += 1
                    continue
                counts[state_name] += 1
                log_src = self.logs / f"{t.id}.log"
                if log_src.exists():
                    log_dir = self.archive / month / "logs"
                    log_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        os.rename(log_src, log_dir / log_src.name)
                        counts["logs"] += 1
                    except OSError:
                        counts["skipped"] += 1
        return counts

    def reconcile(self, stale_after_s: float, *, skip: set[str] | None = None) -> list[str]:
        """Move running/ files older than stale_after_s back to queued/.

        Called on daemon startup so a crashed daemon doesn't leave tasks stuck.
        Safe because seed runners skip already-completed seeds. ``skip`` lets
        a caller protect tasks it has already reattached to (detached-mode
        remote processes that outlived the previous daemon) from being pulled
        back to queued/ just because their claimed_at is old.
        """
        moved: list[str] = []
        now = datetime.now(timezone.utc)
        skip = skip or set()
        for p in self.running.glob("*.yaml"):
            try:
                t = Task.from_yaml_path(p)
                if t.id in skip:
                    continue
                ts = datetime.fromisoformat(t.claimed_at) if t.claimed_at else None
                if ts is None or (now - ts).total_seconds() > stale_after_s:
                    self.requeue(t.id)
                    moved.append(t.id)
            except Exception:
                continue
        return moved

    def _finish(
        self,
        task_id: str,
        exit_code: int,
        target_dir: Path,
        *,
        failure_class: str | None = None,
    ) -> None:
        src = self.running / f"{task_id}.yaml"
        if not src.exists():
            raise FileNotFoundError(f"Not running: {task_id}")
        task = Task.from_yaml_path(src)
        task.exit_code = exit_code
        task.finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if failure_class is not None:
            task.failure_class = failure_class
        dst = target_dir / src.name
        src.write_text(task.to_yaml())
        os.rename(src, dst)

    def _find_anywhere(self, task_id: str) -> Path | None:
        for d in (self.queued, self.running, self.done, self.failed):
            p = d / f"{task_id}.yaml"
            if p.exists():
                return p
        return None

    # --- reads ---

    def list_queued(
        self,
        *,
        project: str | None = None,
        worker: str | None = None,
        campaign: str | None = None,
        exit_code: str | None = None,
    ) -> list[Task]:
        tasks = (Task.from_yaml_path(p) for p in self.queued.glob("*.yaml"))
        tasks = (
            t
            for t in tasks
            if _matches(t, project=project, worker=worker, campaign=campaign, exit_code=exit_code)
        )
        return sorted(tasks, key=lambda t: (-t.priority, t.created_at))

    def list_queued_eligible(self, now_iso: str) -> list[Task]:
        """Queued tasks whose retry cooldown has elapsed AND whose
        dependencies are met.

        Dependency = parent task id lives in ``done/`` with ``exit_code == 0``.
        Parents in ``running/`` or ``failed/`` do NOT satisfy a dependency —
        dependents stay queued until the parent either succeeds or the user
        intervenes (cancel dependents, or requeue the parent).
        """
        done_ids = {p.stem for p in self.done.glob("*.yaml")}
        out: list[Task] = []
        for t in self.list_queued():
            if t.next_retry_at is not None and t.next_retry_at > now_iso:
                continue
            deps = getattr(t, "depends_on", None) or []
            if deps and not set(deps).issubset(done_ids):
                continue
            out.append(t)
        return out

    def list_by_campaign(self, campaign_id: str) -> dict[TaskState, list[Task]]:
        """All tasks in a campaign grouped by state."""
        out: dict[TaskState, list[Task]] = {s: [] for s in TaskState}
        for state, d in (
            (TaskState.QUEUED, self.queued),
            (TaskState.RUNNING, self.running),
            (TaskState.DONE, self.done),
            (TaskState.FAILED, self.failed),
        ):
            for p in d.glob("*.yaml"):
                try:
                    t = Task.from_yaml_path(p)
                except Exception:
                    continue
                if t.campaign_id == campaign_id:
                    out[state].append(t)
        return out

    def list_running(
        self,
        *,
        project: str | None = None,
        worker: str | None = None,
        campaign: str | None = None,
        exit_code: str | None = None,
    ) -> list[Task]:
        tasks = (Task.from_yaml_path(p) for p in self.running.glob("*.yaml"))
        tasks = (
            t
            for t in tasks
            if _matches(t, project=project, worker=worker, campaign=campaign, exit_code=exit_code)
        )
        return sorted(tasks, key=lambda t: t.claimed_at or "")

    def list_recent(
        self,
        limit: int = 50,
        *,
        project: str | None = None,
        worker: str | None = None,
        campaign: str | None = None,
        state: str | None = None,
        exit_code: str | None = None,
        include_archive: bool = False,
    ) -> list[Task]:
        dirs: list[Path] = []
        if state in (None, "done", "any"):
            dirs.append(self.done)
        if state in (None, "failed", "any"):
            dirs.append(self.failed)
        paths: list[Path] = []
        for d in dirs:
            paths.extend(d.glob("*.yaml"))
        if include_archive and self.archive.exists():
            for month_dir in self.archive.iterdir():
                if not month_dir.is_dir():
                    continue
                if state in (None, "done", "any"):
                    paths.extend((month_dir / "done").glob("*.yaml"))
                if state in (None, "failed", "any"):
                    paths.extend((month_dir / "failed").glob("*.yaml"))
        paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        out: list[Task] = []
        for p in paths:
            try:
                t = Task.from_yaml_path(p)
            except Exception:
                continue
            if not _matches(
                t, project=project, worker=worker, campaign=campaign, exit_code=exit_code
            ):
                continue
            out.append(t)
            if len(out) >= limit:
                break
        return out

    def list_by_project(
        self,
        project: str,
        states: tuple[str, ...] = ("queued",),
        *,
        campaign: str | None = None,
    ) -> list[Task]:
        """Tasks in the given project across one or more states."""
        dir_map = {
            "queued": self.queued,
            "running": self.running,
            "done": self.done,
            "failed": self.failed,
        }
        out: list[Task] = []
        for s in states:
            d = dir_map.get(s)
            if d is None:
                continue
            for p in d.glob("*.yaml"):
                try:
                    t = Task.from_yaml_path(p)
                except Exception:
                    continue
                if t.project != project:
                    continue
                if campaign is not None and (t.campaign or "") != campaign:
                    continue
                out.append(t)
        return out

    def stats(self) -> QueueStats:
        return QueueStats(
            queued=len(list(self.queued.glob("*.yaml"))),
            running=len(list(self.running.glob("*.yaml"))),
            done=len(list(self.done.glob("*.yaml"))),
            failed=len(list(self.failed.glob("*.yaml"))),
        )

    def log_path(self, task_id: str) -> Path:
        return self.logs / f"{task_id}.log"

    def where(self, task_id: str) -> TaskState | None:
        p = self._find_anywhere(task_id)
        if p is None:
            return None
        return TaskState(p.parent.name)


def _matches(
    t: Task,
    *,
    project: str | None,
    worker: str | None,
    campaign: str | None,
    exit_code: str | None,
) -> bool:
    """Substring-match for string fields; ``exit_code`` understands
    ``zero`` / ``nonzero`` / an integer literal."""
    if project and project not in (t.project or ""):
        return False
    if worker and worker not in (t.worker or ""):
        return False
    if campaign and campaign not in (t.campaign or ""):
        return False
    if exit_code:
        if exit_code == "zero":
            if t.exit_code != 0:
                return False
        elif exit_code == "nonzero":
            if t.exit_code is None or t.exit_code == 0:
                return False
        else:
            try:
                target = int(exit_code)
            except ValueError:
                return False
            if t.exit_code != target:
                return False
    return True
