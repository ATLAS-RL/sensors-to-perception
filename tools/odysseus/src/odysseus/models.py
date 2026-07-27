"""Data models for tasks and worker state."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

import yaml

_SEED_SUFFIX_RE = re.compile(r"_seed_\d+$")


class TaskState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class WorkerHealth(str, Enum):
    UP = "up"
    DOWN = "down"


@dataclass
class Constraints:
    device: str | None = None
    exclude_workers: list[str] = field(default_factory=list)
    # Positive-selection tags: the worker must carry all of these tags for the
    # task to be eligible. Empty list matches any worker.
    requires: list[str] = field(default_factory=list)
    # Require at least this many MB of free VRAM on the worker before
    # admitting this task. None = no per-task gate (but the global
    # DaemonConfig.min_gpu_free_mb still applies).
    min_gpu_mem_mb: int | None = None
    # Soft affinity: if set, the daemon's two-pass admission first tries to
    # place this task on the named worker; only if that worker has no slots
    # does it spill to other eligible workers. Never gates eligibility —
    # use exclude_workers for hard exclusion.
    prefer_worker: str | None = None


@dataclass
class Task:
    id: str
    project: str
    command: str
    priority: int = 0
    constraints: Constraints = field(default_factory=Constraints)
    created_at: str = ""
    claimed_at: str | None = None
    finished_at: str | None = None
    worker: str | None = None
    exit_code: int | None = None
    attempts: int = 0
    # Counter for retries triggered by detected hardware blips (thermal
    # throttle correlation, power dip, SSH-flap recovery). These DON'T
    # count against the normal ``attempts`` budget — they get their own
    # cap (``DaemonConfig.max_transient_attempts``) and a short fixed
    # delay so the work resumes promptly once the worker stabilises.
    transient_attempts: int = 0
    failure_reason: str | None = None
    next_retry_at: str | None = None
    last_error: str | None = None
    # One of the ``retry.CLASS_*`` constants stamped at finalize time.
    # ``last_error`` keeps the fine-grained tag (``cuda-oom``); this field is
    # the coarse class that drives retry policy and the UI badge.
    failure_class: str | None = None
    campaign_id: str | None = None
    wandb_run_url: str | None = None
    # Optional human-readable label and free-text explanation. Both are
    # purely informational — they don't affect admission, dedup, or any
    # other behaviour. `name` shows inline in dashboard rows; `description`
    # appears on the task detail page only.
    name: str | None = None
    description: str | None = None
    # Per-task progress, mirrored from WandB by the supervisor's poller. All
    # four fields are stamped together via Queue.update_task. None across the
    # board means: no `progress` config for the project, the WandB URL hasn't
    # appeared yet, or every poll so far has failed. Web UI shows "—" then.
    progress_step: int | None = None
    progress_total: int | None = None
    progress_runtime_s: float | None = None
    progress_updated_at: str | None = None
    # High-water mark of the supervisor's remote disk-usage probe (bytes
    # consumed under /tmp/odysseus/<task_id>.*). None means no probe has run
    # yet — the project's quota config is unset or the task is too short-lived.
    peak_disk_bytes: int | None = None
    # Optional absolute path to this task's results.json. Used by the
    # campaign-comparison page; if unset, the page falls back to a
    # convention-based path: ``<workspace>/runs/<campaign>/seeds/<cond>_seed_<NNNN>/results.json``.
    results_path: str | None = None
    # Parent task ids that must be in done/ with exit_code==0 before this
    # task becomes eligible for admission. Empty list = unconditional.
    depends_on: list[str] = field(default_factory=list)
    # SIGSTOP/SIGCONT freeze state. The supervisor stamps these when its
    # monitor loop processes a freeze/thaw flag. Slot accounting is unchanged
    # — frozen tasks still occupy a worker slot and pin GPU memory.
    frozen: bool = False
    frozen_at: str | None = None

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = _now_iso()

    @staticmethod
    def new(
        project: str,
        command: str,
        priority: int = 0,
        constraints: Constraints | None = None,
        task_id: str | None = None,
        campaign_id: str | None = None,
        name: str | None = None,
        description: str | None = None,
    ) -> "Task":
        tid = task_id or f"{_now_ts()}_{uuid.uuid4().hex[:6]}"
        return Task(
            id=tid,
            project=project,
            command=command,
            priority=priority,
            constraints=constraints or Constraints(),
            campaign_id=campaign_id,
            name=name,
            description=description,
        )

    @property
    def campaign(self) -> str | None:
        """Effective campaign identifier: explicit field if set, else derived
        from ``_seed_NNNN`` id suffix for tasks enqueued via enqueue-seeds."""
        if self.campaign_id:
            return self.campaign_id
        stripped = _SEED_SUFFIX_RE.sub("", self.id)
        return stripped if stripped != self.id else None

    def fingerprint(self) -> str:
        """Stable content hash of (project, command, sorted constraints).

        Used by the opt-in dedup path: two enqueue calls with the same
        project/command/constraints produce the same fingerprint even if
        they would otherwise get different auto-generated ids.
        """
        return compute_fingerprint(self.project, self.command, self.constraints)

    def to_yaml(self) -> str:
        data = asdict(self)
        return yaml.safe_dump(data, sort_keys=False)

    @staticmethod
    def from_yaml_path(path: Path) -> "Task":
        data = yaml.safe_load(path.read_text())
        c = data.pop("constraints", None) or {}
        return Task(constraints=Constraints(**c), **data)


@dataclass
class WorkerStatus:
    name: str
    reachable: bool
    cpu_util: float | None = None
    cpu_temp: float | None = None
    cpu_power_w: float | None = None
    gpu_util: float | None = None
    gpu_temp: float | None = None
    gpu_power_w: float | None = None
    gpu_mem_used_mb: int | None = None
    gpu_mem_total_mb: int | None = None
    ram_used_pct: float | None = None

    @staticmethod
    def unreachable(name: str) -> "WorkerStatus":
        return WorkerStatus(name=name, reachable=False)


@dataclass
class QueueStats:
    queued: int
    running: int
    done: int
    failed: int


def compute_fingerprint(project: str, command: str, constraints: Constraints) -> str:
    """Deterministic SHA-256 over the identity-bearing fields of a task.

    Constraints are serialized with ``sorted`` lists to keep the hash
    independent of user-facing ordering.
    """
    constraint_payload: dict = {
        "device": constraints.device,
        "exclude_workers": sorted(constraints.exclude_workers or []),
        "requires": sorted(constraints.requires or []),
        "min_gpu_mem_mb": constraints.min_gpu_mem_mb,
    }
    # Only include prefer_worker when set, so the fingerprint of tasks that
    # don't use soft affinity stays stable across the field's introduction
    # (existing dedup keys remain valid).
    if constraints.prefer_worker:
        constraint_payload["prefer_worker"] = constraints.prefer_worker
    payload = {
        "project": project,
        "command": command,
        "constraints": constraint_payload,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _now_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
