"""Aggregate metrics for tasks, campaigns, and workers.

Pure functions over ``Task`` lists. The web UI calls these to render
campaign progress and worker drill-downs without growing per-page
filesystem reads.
"""

from __future__ import annotations

import json
import re
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from .models import Task, TaskState


def runtime_seconds(task: Task) -> float | None:
    """Wall-clock seconds from claimed_at to finished_at, or None."""
    if not task.claimed_at or not task.finished_at:
        return None
    try:
        start = datetime.fromisoformat(task.claimed_at)
        end = datetime.fromisoformat(task.finished_at)
    except ValueError:
        return None
    return max((end - start).total_seconds(), 0.0)


@dataclass
class CampaignProgress:
    done: int
    failed: int
    running: int
    queued: int
    total: int
    success_pct: float | None
    median_runtime_s: float | None
    last_runtime_s: float | None
    eta_seconds: float | None
    eta_iso: str | None

    def has_completions(self) -> bool:
        return (self.done + self.failed) > 0


def summarize_campaign(
    by_state: dict[TaskState, list[Task]],
    *,
    effective_concurrency: int = 1,
    now: datetime | None = None,
) -> CampaignProgress:
    """Roll up a campaign's per-state task lists into headline numbers.

    ETA assumes the median completed runtime is representative and divides
    remaining work by ``effective_concurrency`` (clamp to ≥1). Falls back
    to ``None`` when fewer than 3 completions exist.
    """
    done = by_state.get(TaskState.DONE, [])
    failed = by_state.get(TaskState.FAILED, [])
    running = by_state.get(TaskState.RUNNING, [])
    queued = by_state.get(TaskState.QUEUED, [])
    completed = done + failed
    total = len(done) + len(failed) + len(running) + len(queued)

    success_pct: float | None = None
    if completed:
        success_pct = 100.0 * len(done) / len(completed)

    runtimes = [r for r in (runtime_seconds(t) for t in completed) if r is not None]
    median_rt: float | None = statistics.median(runtimes) if runtimes else None
    last_rt: float | None = None
    completed_with_finish = [t for t in completed if t.finished_at]
    if completed_with_finish:
        completed_with_finish.sort(key=lambda t: t.finished_at or "")
        last_rt = runtime_seconds(completed_with_finish[-1])

    eta_seconds: float | None = None
    eta_iso: str | None = None
    if median_rt is not None and len(runtimes) >= 3 and (queued or running):
        remaining = len(queued) + len(running)
        slots = max(effective_concurrency, 1)
        eta_seconds = remaining * median_rt / slots
        base = now or datetime.now(timezone.utc)
        eta_iso = (base + timedelta(seconds=eta_seconds)).isoformat(timespec="seconds")

    return CampaignProgress(
        done=len(done),
        failed=len(failed),
        running=len(running),
        queued=len(queued),
        total=total,
        success_pct=success_pct,
        median_runtime_s=median_rt,
        last_runtime_s=last_rt,
        eta_seconds=eta_seconds,
        eta_iso=eta_iso,
    )


@dataclass
class WorkerProjectStats:
    project: str
    runs: int
    succeeded: int
    failed: int
    success_pct: float
    failure_pct: float
    median_runtime_s: float | None


def summarize_worker_recent(
    tasks: list[Task],
    *,
    since: datetime | None = None,
) -> list[WorkerProjectStats]:
    """Per-project breakdown of a worker's recent runs, sorted by failure %.

    ``tasks`` should be the worker's recent done+failed tasks (caller filters
    by worker name). ``since`` filters by ``finished_at`` if provided.
    """
    if since is not None:
        tasks = [t for t in tasks if _finished_after(t, since)]
    by_project: dict[str, list[Task]] = {}
    for t in tasks:
        by_project.setdefault(t.project, []).append(t)
    out: list[WorkerProjectStats] = []
    for project, group in by_project.items():
        succeeded = sum(1 for t in group if t.exit_code == 0)
        failed = len(group) - succeeded
        runtimes = [r for r in (runtime_seconds(t) for t in group) if r is not None]
        median_rt = statistics.median(runtimes) if runtimes else None
        out.append(
            WorkerProjectStats(
                project=project,
                runs=len(group),
                succeeded=succeeded,
                failed=failed,
                success_pct=100.0 * succeeded / len(group),
                failure_pct=100.0 * failed / len(group),
                median_runtime_s=median_rt,
            )
        )
    out.sort(key=lambda s: (-s.failure_pct, -s.runs, s.project))
    return out


def _finished_after(task: Task, threshold: datetime) -> bool:
    if not task.finished_at:
        return False
    try:
        return datetime.fromisoformat(task.finished_at) >= threshold
    except ValueError:
        return False


def format_seconds(seconds: float | None) -> str:
    """Compact human duration: '12s', '4m', '2h17m', '1d3h'."""
    if seconds is None:
        return "—"
    s = int(round(seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    if s < 86400:
        h, rem = divmod(s, 3600)
        m = rem // 60
        return f"{h}h{m}m" if m else f"{h}h"
    d, rem = divmod(s, 86400)
    h = rem // 3600
    return f"{d}d{h}h" if h else f"{d}d"


def gpu_hours_by_project(tasks: Iterable[Task]) -> dict[str, float]:
    """Sum each project's runtime in hours from ``runtime_seconds``.

    Tasks without complete timing (no ``claimed_at`` or ``finished_at``)
    contribute nothing — rules out queued/running noise so callers can
    pass any unfiltered iterable. Caller is expected to pre-filter to
    done/failed within the desired window.
    """
    out: dict[str, float] = {}
    for t in tasks:
        rt = runtime_seconds(t)
        if rt is None:
            continue
        out[t.project] = out.get(t.project, 0.0) + rt / 3600.0
    return out


def gpu_hours_by_campaign(tasks: Iterable[Task]) -> dict[str, float]:
    """Like :func:`gpu_hours_by_project` but keyed by ``Task.campaign``.

    Tasks without an effective campaign (no explicit id and no
    ``_seed_NNNN`` suffix) are bucketed under the empty string ``""``.
    The web UI strips that key when rendering.
    """
    out: dict[str, float] = {}
    for t in tasks:
        rt = runtime_seconds(t)
        if rt is None:
            continue
        key = t.campaign or ""
        out[key] = out.get(key, 0.0) + rt / 3600.0
    return out


def gpu_hours_by_worker(tasks: Iterable[Task]) -> dict[str, float]:
    """Wall-clock GPU-hours grouped by ``Task.worker``.

    Tasks without a worker assignment (orphan/abandoned before claim) are
    skipped — there's no honest way to attribute their cost.
    """
    out: dict[str, float] = {}
    for t in tasks:
        if not t.worker:
            continue
        rt = runtime_seconds(t)
        if rt is None:
            continue
        out[t.worker] = out.get(t.worker, 0.0) + rt / 3600.0
    return out


@dataclass
class PowerTotals:
    """Energy + utilization totals attributable to a slice of work.

    All four fields are sums over the contributing tasks' SQLite-stored
    aggregates. ``cpu_wh`` and ``gpu_wh`` are already fair-share
    attributed (divided by co-tenant count at sample time) by the
    supervisor at finalize, so straight summation is correct here.
    """

    cpu_wh: float = 0.0
    gpu_wh: float = 0.0
    cpu_seconds: float = 0.0
    gpu_seconds: float = 0.0
    n_tasks: int = 0

    def add(self, totals_row) -> None:
        self.cpu_wh += float(totals_row.cpu_wh or 0.0)
        self.gpu_wh += float(totals_row.gpu_wh or 0.0)
        self.cpu_seconds += float(totals_row.cpu_seconds or 0.0)
        self.gpu_seconds += float(totals_row.gpu_seconds or 0.0)
        self.n_tasks += 1


def power_totals_by(
    tasks: Iterable[Task],
    task_totals: Mapping[str, Any],
    *,
    key: str,
) -> dict[str, "PowerTotals"]:
    """Bucket per-task totals by ``key`` ∈ {project, campaign, worker}.

    ``task_totals`` is the dict returned by
    :meth:`MetricsStore.all_task_totals`. Tasks that haven't been
    aggregated yet (e.g., short ones with no overlapping samples, or
    tasks finished before the metrics store was enabled) just don't
    contribute — they're not an error.
    """
    if key not in ("project", "campaign", "worker"):
        raise ValueError(f"Unknown bucket key: {key!r}")
    out: dict[str, PowerTotals] = {}
    for t in tasks:
        if t.id not in task_totals:
            continue
        if key == "project":
            bucket = t.project
        elif key == "campaign":
            bucket = t.campaign or ""
        else:  # worker
            bucket = t.worker or ""
        if not bucket:
            continue
        out.setdefault(bucket, PowerTotals()).add(task_totals[t.id])
    return out


def median_runtime_by_project(tasks: Iterable[Task]) -> dict[str, float]:
    """Per-project median completed-task runtime in seconds.

    Used as the basis for queue-ETA estimates. Projects with no completed
    tasks in the input are absent from the result.
    """
    runtimes: dict[str, list[float]] = {}
    for t in tasks:
        rt = runtime_seconds(t)
        if rt is None:
            continue
        runtimes.setdefault(t.project, []).append(rt)
    return {p: statistics.median(rs) for p, rs in runtimes.items() if rs}


def eta_for_queue(
    queued: Iterable[Task],
    median_runtime_s: dict[str, float],
    n_workers: int,
) -> float | None:
    """Wall-clock seconds to drain ``queued`` at ``n_workers`` concurrency.

    Uses each task's project's median historical runtime. Tasks from a
    project with no historical data are skipped — their contribution is
    unknowable; the dashboard surfaces them as "n_unknown" alongside the
    estimate.
    """
    total = 0.0
    contributing = 0
    for t in queued:
        rt = median_runtime_s.get(t.project)
        if rt is not None:
            total += rt
            contributing += 1
    if contributing == 0:
        return None
    return total / max(n_workers, 1)


_SEED_TAIL_RE = re.compile(r"_seed_(\d+)$")
_DEFAULT_WORKSPACE_ROOT = "/Users/ivantha/workspace/atlas-rl"


def derive_condition_and_seed(task: Task) -> tuple[str, int] | None:
    """Recover the ``(condition, seed)`` pair from a seed-sweep task id.

    Tasks enqueued via ``odysseus enqueue-seeds`` follow the deterministic
    naming convention ``{project}_{condition}_seed_{NNNN}``. Returns ``None``
    for tasks that don't match — those tasks can't contribute to the
    per-condition comparison.
    """
    tid = task.id
    if task.project and tid.startswith(task.project + "_"):
        rest = tid[len(task.project) + 1 :]
    else:
        rest = tid
    m = _SEED_TAIL_RE.search(rest)
    if not m:
        return None
    seed = int(m.group(1))
    cond = _SEED_TAIL_RE.sub("", rest)
    if not cond:
        return None
    return cond, seed


def results_path_for(task: Task, project_cfg: Mapping[str, Any]) -> Path | None:
    """Resolve the local ``results.json`` path for ``task``.

    Resolution order:

    1. ``task.results_path`` — explicit override set at enqueue time.
    2. ``<workspace>/runs/<campaign>/seeds/<condition>_seed_<NNNN>/results.json``
       where ``workspace`` defaults to ``/Users/ivantha/workspace/atlas-rl/<project>``
       (overridable via ``projects.<name>.workspace_path``).

    Returns ``None`` for tasks that don't follow the seed-sweep naming
    convention or have no resolvable campaign.
    """
    if task.results_path:
        return Path(task.results_path)
    workspace = project_cfg.get("workspace_path") if project_cfg else None
    if not workspace:
        workspace = f"{_DEFAULT_WORKSPACE_ROOT}/{task.project}"
    cs = derive_condition_and_seed(task)
    if cs is None or task.campaign is None:
        return None
    cond, seed = cs
    return (
        Path(workspace)
        / "runs"
        / task.campaign
        / "seeds"
        / f"{cond}_seed_{seed:04d}"
        / "results.json"
    )


def extract_headline(
    results: Mapping[str, Any],
    key_template: str,
    *,
    condition: str,
    seed: int,
) -> float | None:
    """Resolve a dotted JSONPath against ``results``.

    The template can use ``{condition}`` and ``{seed}`` placeholders. The
    leaf must be a numeric scalar (``int`` or ``float`` — explicit booleans
    are rejected because ``True``/``False`` rarely indicate a metric).
    Returns ``None`` for missing keys, type mismatches, or template errors.
    """
    try:
        key = key_template.format(condition=condition, seed=seed)
    except (KeyError, IndexError, ValueError):
        return None
    cur: Any = results
    for part in key.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return None
        cur = cur[part]
    if isinstance(cur, bool):
        return None
    if isinstance(cur, (int, float)):
        return float(cur)
    return None


@dataclass
class CampaignSide:
    """Per-side rollup for the campaign-comparison page."""

    n_done: int
    n_failed: int
    success_pct: float | None
    mean_runtime_s: float | None
    median_runtime_s: float | None
    gpu_hours: float
    headline_mean: float | None
    headline_std: float | None
    headline_n: int
    headline_n_missing: int
    failure_class_breakdown: dict[str, int] = field(default_factory=dict)
    # Per-seed mean across conditions inside this campaign — drives paired-Δ.
    headline_per_seed: dict[int, float] = field(default_factory=dict)


@dataclass
class PairedSeedDelta:
    """Aggregate paired-Δ result computed across seeds shared by both sides."""

    n_pairs: int
    mean_delta: float
    std_delta: float | None
    c1_mean: float
    c2_mean: float


@dataclass
class CampaignComparison:
    c1_id: str
    c2_id: str
    c1: CampaignSide
    c2: CampaignSide
    paired: PairedSeedDelta | None
    higher_is_better: bool
    headline_metric: str | None


def _summarize_side(
    by_state: dict[TaskState, list[Task]],
    project_cfg: Mapping[str, Any],
) -> CampaignSide:
    headline_metric = project_cfg.get("headline_metric") if project_cfg else None

    done = by_state.get(TaskState.DONE, [])
    failed = by_state.get(TaskState.FAILED, [])
    completed = done + failed

    runtimes = [r for r in (runtime_seconds(t) for t in completed) if r is not None]
    gpu_hours = sum(runtimes) / 3600.0

    success_pct: float | None = None
    if completed:
        success_pct = 100.0 * len(done) / len(completed)
    mean_rt = statistics.mean(runtimes) if runtimes else None
    median_rt = statistics.median(runtimes) if runtimes else None

    failure_classes: dict[str, int] = {}
    for t in failed:
        cls = t.failure_class or "unknown"
        failure_classes[cls] = failure_classes.get(cls, 0) + 1

    headline_values: list[float] = []
    headline_missing = 0
    seed_values: dict[int, list[float]] = {}

    if headline_metric:
        for t in done:
            cs = derive_condition_and_seed(t)
            if cs is None:
                headline_missing += 1
                continue
            cond, seed = cs
            path = results_path_for(t, project_cfg)
            if path is None or not path.exists():
                headline_missing += 1
                continue
            try:
                with path.open() as f:
                    data = json.load(f)
            except (OSError, json.JSONDecodeError):
                headline_missing += 1
                continue
            value = extract_headline(data, headline_metric, condition=cond, seed=seed)
            if value is None:
                headline_missing += 1
                continue
            headline_values.append(value)
            seed_values.setdefault(seed, []).append(value)

    headline_mean = statistics.mean(headline_values) if headline_values else None
    headline_std = statistics.stdev(headline_values) if len(headline_values) >= 2 else None
    headline_per_seed = {s: statistics.mean(vs) for s, vs in seed_values.items()}

    return CampaignSide(
        n_done=len(done),
        n_failed=len(failed),
        success_pct=success_pct,
        mean_runtime_s=mean_rt,
        median_runtime_s=median_rt,
        gpu_hours=gpu_hours,
        headline_mean=headline_mean,
        headline_std=headline_std,
        headline_n=len(headline_values),
        headline_n_missing=headline_missing,
        failure_class_breakdown=failure_classes,
        headline_per_seed=headline_per_seed,
    )


def compare_campaigns(
    c1_by_state: dict[TaskState, list[Task]],
    c2_by_state: dict[TaskState, list[Task]],
    project_cfg: Mapping[str, Any],
    *,
    c1_id: str,
    c2_id: str,
) -> CampaignComparison:
    """Side-by-side rollup + paired-Δ pooled across seeds present in both.

    Paired-Δ uses each side's per-seed mean across conditions, so the typical
    layout (each campaign covers one condition) and the multi-condition
    layout both work. Only seeds that produced an extractable metric on
    *both* sides contribute — cherry-picking a wider seed set on one side
    can't bias the delta.
    """
    headline_metric = project_cfg.get("headline_metric") if project_cfg else None
    higher_is_better = bool(
        project_cfg.get("headline_metric_higher_is_better", True) if project_cfg else True
    )

    side1 = _summarize_side(c1_by_state, project_cfg)
    side2 = _summarize_side(c2_by_state, project_cfg)

    paired: PairedSeedDelta | None = None
    common_seeds = sorted(set(side1.headline_per_seed) & set(side2.headline_per_seed))
    if common_seeds:
        deltas = [side1.headline_per_seed[s] - side2.headline_per_seed[s] for s in common_seeds]
        paired = PairedSeedDelta(
            n_pairs=len(common_seeds),
            mean_delta=statistics.mean(deltas),
            std_delta=statistics.stdev(deltas) if len(deltas) >= 2 else None,
            c1_mean=statistics.mean(side1.headline_per_seed[s] for s in common_seeds),
            c2_mean=statistics.mean(side2.headline_per_seed[s] for s in common_seeds),
        )

    return CampaignComparison(
        c1_id=c1_id,
        c2_id=c2_id,
        c1=side1,
        c2=side2,
        paired=paired,
        higher_is_better=higher_is_better,
        headline_metric=headline_metric,
    )


def compact_int(n: int | None) -> str:
    """Render an integer as a compact human string: ``47k``, ``1.2M``, ``800``.

    Returns ``"—"`` for None. The crossover at 10k flips from one decimal
    place to none so that mid-training step counts read cleanly (``47k``
    rather than ``47.0k``) while small tail values (``8.5k``) keep
    precision.
    """
    if n is None:
        return "—"
    abs_n = abs(n)
    if abs_n < 1000:
        return str(n)
    if abs_n < 10_000:
        return f"{n / 1000:.1f}k"
    if abs_n < 1_000_000:
        return f"{n // 1000}k"
    if abs_n < 10_000_000:
        return f"{n / 1_000_000:.1f}M"
    return f"{n // 1_000_000}M"
