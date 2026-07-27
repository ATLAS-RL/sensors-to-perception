"""Task selection policy.

Pure-int priority with FIFO within a tier, gated on constraints. Simple and
explicit — flagged in the plan as a user-tunable function; swap this out if
you want per-project fairness or age decay.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from datetime import datetime, timezone

from .models import Task, WorkerStatus


def effective_priority(
    task: Task,
    *,
    decay_per_hour: float = 0.0,
    now: datetime | None = None,
) -> int:
    """Age-adjusted priority: ``task.priority + floor(age_h * decay)``.

    With ``decay_per_hour`` <= 0 this is just ``task.priority``. Age is
    measured from ``task.created_at``; if unparseable, decay is skipped.
    """
    if decay_per_hour <= 0 or not task.created_at:
        return task.priority
    try:
        created = datetime.fromisoformat(task.created_at)
    except ValueError:
        return task.priority
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    base = now or datetime.now(timezone.utc)
    age_hours = max((base - created).total_seconds(), 0.0) / 3600.0
    return task.priority + int(age_hours * decay_per_hour)


def select_next(
    queued: list[Task],
    running: list[Task],
    worker: WorkerStatus,
    slots_free: int,
    *,
    worker_tags: Iterable[str] | None = None,
    fairness: str = "fifo",
    priority_decay_per_hour: float = 0.0,
    now: datetime | None = None,
    prefer_only: bool = False,
) -> Task | None:
    """Return the highest-priority task eligible to run on `worker`, or None.

    ``worker_tags`` is the set of tags the worker advertises; used to gate
    tasks that specify ``constraints.requires``. Defaults to the empty set,
    which means tasks with non-empty ``requires`` will never run (fail-safe
    for tasks that demand capabilities no worker advertises).

    ``fairness``:
      - ``"fifo"``: strict highest-priority-first, FIFO within a tier.
      - ``"weighted_rr"``: highest-priority-first across tiers, but within
        the top eligible tier prefer the task whose project has the fewest
        *currently-running* tasks. Ties break on oldest ``created_at``.

    ``priority_decay_per_hour`` > 0 re-ranks ``queued`` by ``effective_priority``
    so old tasks earn implicit priority. Passed through to tie-breaking too.

    ``prefer_only`` filters ``eligible`` down to tasks whose
    ``constraints.prefer_worker`` matches ``worker.name``. Used by the
    daemon's two-pass admission to honour soft affinity: pass 1 admits only
    matching tasks; pass 2 (``prefer_only=False``) admits anything.
    Within a pass-2 top-priority tier, prefer-matched tasks still sort
    first so they win ties against equal-priority non-matched tasks.
    """
    if slots_free <= 0 or not worker.reachable:
        return None

    tags = set(worker_tags or ())
    eligible = [t for t in queued if _eligible(t, worker, tags)]
    if prefer_only:
        eligible = [
            t for t in eligible if getattr(t.constraints, "prefer_worker", None) == worker.name
        ]
    if not eligible:
        return None

    def eff(t: Task) -> int:
        return effective_priority(t, decay_per_hour=priority_decay_per_hour, now=now)

    def prefers(t: Task) -> int:
        # Sort key helper: 0 if this task prefers this worker, 1 otherwise.
        # In pass 2 this lets prefer-matched tasks beat equal-priority
        # non-matched tasks within the top tier.
        return 0 if getattr(t.constraints, "prefer_worker", None) == worker.name else 1

    if priority_decay_per_hour > 0:
        eligible = sorted(eligible, key=lambda t: (-eff(t), prefers(t), t.created_at))
    else:
        eligible = sorted(eligible, key=lambda t: (-t.priority, prefers(t), t.created_at))

    if fairness == "weighted_rr":
        top_eff = eff(eligible[0])
        top_tier = [t for t in eligible if eff(t) == top_eff]
        project_load: dict[str, int] = {}
        for r in running:
            project_load[r.project] = project_load.get(r.project, 0) + 1
        top_tier.sort(key=lambda t: (prefers(t), project_load.get(t.project, 0), t.created_at))
        return top_tier[0]

    return eligible[0]


def find_preemption_candidate(
    candidate: Task,
    running: list[tuple[Task, str, float]],
    *,
    worker_eligibility: "dict[str, tuple[WorkerStatus, set[str]]]",
    gap: int,
    min_runtime_s: float,
    now: datetime | None = None,
    decay_per_hour: float = 0.0,
) -> tuple[Task, str] | None:
    """Pick the best victim running task to preempt in favour of ``candidate``.

    ``running`` — (task, worker_name, started_monotonic) triples describing
    every currently-running task.
    ``worker_eligibility`` maps worker_name -> (WorkerStatus, tag_set) so the
    caller's view of the fleet determines which workers are valid hosts for
    ``candidate``.

    Returns (victim_task, victim_worker_name) or None.

    Decision rule:
      - victim runs on a worker that is itself eligible for ``candidate``;
      - victim has been running for at least ``min_runtime_s`` (avoid
        preempt-requeue thrashing);
      - effective_priority(candidate) >= victim.priority + gap;
      - among valid victims, pick the lowest priority (oldest tiebreaker).
    """
    cand_eff = effective_priority(candidate, decay_per_hour=decay_per_hour, now=now)
    viable: list[tuple[Task, str]] = []
    base_monotonic = _approx_monotonic_now()
    for victim, wname, started in running:
        entry = worker_eligibility.get(wname)
        if entry is None:
            continue
        status, tags = entry
        if not _eligible(candidate, status, tags):
            continue
        if (base_monotonic - started) < min_runtime_s:
            continue
        if cand_eff < victim.priority + gap:
            continue
        viable.append((victim, wname))
    if not viable:
        return None
    viable.sort(key=lambda pair: (pair[0].priority, pair[0].claimed_at or ""))
    return viable[0]


def _approx_monotonic_now() -> float:
    """Proxy for time.monotonic() so tests can still control start times via
    the ``started`` field in the running triples; the ``now``-based comparison
    relies on the caller providing monotonic-anchored start times."""
    return time.monotonic()


def _eligible(task: Task, worker: WorkerStatus, worker_tags: set[str]) -> bool:
    c = task.constraints
    if worker.name in (c.exclude_workers or []):
        return False
    required = getattr(c, "requires", None) or []
    if required and not set(required).issubset(worker_tags):
        return False
    min_mem = getattr(c, "min_gpu_mem_mb", None)
    if min_mem:
        if worker.gpu_mem_total_mb is not None and worker.gpu_mem_used_mb is not None:
            free = max(int(worker.gpu_mem_total_mb) - int(worker.gpu_mem_used_mb), 0)
            if free < min_mem:
                return False
        # Missing metrics: fail open — admission still happens, matching the
        # global should_admit() behavior. The watchman hiccup path must not
        # freeze scheduling.
    return True
