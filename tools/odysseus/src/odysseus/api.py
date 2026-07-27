"""FastAPI + HTMX web UI.

Runs in the same process as the daemon (uvicorn in main thread, daemon loop
in a background thread). The UI doesn't need in-memory daemon state — it
queries the Queue directly (filesystem) and polls Watchman on each refresh.
"""

from __future__ import annotations

import asyncio
import html as _html
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import config as cfg
from . import enqueue_service, failure_patterns, metrics, sparkline
from . import supervisor as supervisor_mod
from . import watchman
from .campaign import UNCATEGORIZED
from .metrics_store import MetricsStore
from .models import Task, TaskState, WorkerHealth
from .queue import Queue

_WEB = Path(__file__).parent / "web"
templates = Jinja2Templates(directory=str(_WEB / "templates"))


def _worker_paused(name: str) -> bool:
    """Read per-worker pause flag directly from disk.

    Web and daemon are separate processes (see three-process architecture
    in CLAUDE.md), so the web side doesn't have a daemon-state reference
    available — it checks the flag file the same way the daemon does.
    """
    return (cfg.home_dir() / "workers" / f"{name}.PAUSED").exists()


def _sighup_daemon() -> None:
    """Send SIGHUP to the admission daemon via its pidfile.

    No-op if the pidfile is missing (daemon not running) or the PID is
    stale (daemon has since been restarted). Callers use this from the
    split-process web UI — an in-process daemon reference is preferred
    when available because it avoids the signal round-trip.
    """
    import os
    import signal

    pidfile = cfg.home_dir() / "daemon.pid"
    if not pidfile.exists():
        return
    try:
        pid = int(pidfile.read_text().strip())
    except (OSError, ValueError):
        return
    try:
        os.kill(pid, signal.SIGHUP)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _campaign_key(t: Task) -> str:
    return t.campaign_id or UNCATEGORIZED


def _effective_concurrency(config: cfg.Config, daemon=None) -> int:
    """Sum of max_per_worker across UP workers (or all workers if no daemon)."""
    if daemon is None:
        return sum(w.max_per_worker for w in config.workers) or 1
    total = 0
    for w in config.workers:
        if daemon.worker_health.get(w.name) == WorkerHealth.UP:
            total += w.max_per_worker
    return total or 1


def _summarize_campaigns(
    queue: Queue,
    campaign_keys: list[str],
    *,
    effective_concurrency: int,
) -> dict[str, "metrics.CampaignProgress"]:
    """One ``CampaignProgress`` per non-uncategorized key, ready for templates.

    The uncategorized bucket is skipped because there's no campaign id to
    aggregate against.
    """
    out: dict[str, metrics.CampaignProgress] = {}
    for key in campaign_keys:
        if key == UNCATEGORIZED:
            continue
        if key in out:
            continue
        by_state = queue.list_by_campaign(key)
        out[key] = metrics.summarize_campaign(by_state, effective_concurrency=effective_concurrency)
    return out


def _group_by_campaign_and_priority(
    tasks: list[Task],
) -> list[tuple[str, list[tuple[int, list[Task]]]]]:
    """Group queued tasks: campaign -> priority-tier -> tasks.

    Campaigns are ordered with named campaigns first (alphabetical), then
    the uncategorized bucket. Priorities are sorted descending within each
    campaign so higher-priority work is visually at the top.
    """
    by_campaign: dict[str, dict[int, list[Task]]] = {}
    for t in tasks:
        by_campaign.setdefault(_campaign_key(t), {}).setdefault(t.priority, []).append(t)
    ordered_campaigns = sorted(by_campaign.keys(), key=lambda c: (c == UNCATEGORIZED, c))
    return [(c, sorted(by_campaign[c].items(), key=lambda kv: -kv[0])) for c in ordered_campaigns]


_GANTT_PALETTE_SIZE = 8
"""Number of distinct project colours on the Gantt page; project name
hashes mod this to pick a CSS class (``gantt-color-0`` … ``gantt-color-N-1``).
"""


def _gantt_color_class(project: str) -> str:
    """Stable per-project CSS class for the Gantt bars.

    Pure hash → modulo so the same project gets the same colour every render
    even if the project list grows; collisions are visually fine because the
    project name lives in the bar's tooltip.
    """
    h = sum(ord(c) for c in project)
    return f"gantt-color-{h % _GANTT_PALETTE_SIZE}"


def _gantt_bars(
    tasks: list[Task],
    *,
    window_start: datetime,
    window_end: datetime,
) -> list[dict[str, object]]:
    """Project each task onto a percentage-of-window left/width pair.

    Tasks with no ``claimed_at`` are skipped. A still-running task without
    ``finished_at`` is rendered up to ``window_end``. Anything that lies
    fully outside the window is filtered out by the caller; this helper
    just clips edges so a multi-day task that started before the window
    still gets a bar from 0% to its actual end.
    """
    span = (window_end - window_start).total_seconds() or 1.0
    out: list[dict[str, object]] = []
    for t in tasks:
        if not t.claimed_at:
            continue
        try:
            start = datetime.fromisoformat(t.claimed_at)
        except ValueError:
            continue
        if t.finished_at:
            try:
                end = datetime.fromisoformat(t.finished_at)
            except ValueError:
                end = window_end
        else:
            end = window_end
        # Clip to window
        clipped_start = max(start, window_start)
        clipped_end = min(end, window_end)
        if clipped_end <= clipped_start:
            continue
        left_pct = 100.0 * (clipped_start - window_start).total_seconds() / span
        width_pct = 100.0 * (clipped_end - clipped_start).total_seconds() / span
        # Ensure narrow bars are still visible (width >= 0.3%).
        width_pct = max(width_pct, 0.3)
        out.append(
            {
                "task": t,
                "left_pct": left_pct,
                "width_pct": width_pct,
                "color_class": _gantt_color_class(t.project),
                "duration_s": (end - start).total_seconds(),
                "ongoing": not t.finished_at,
            }
        )
    return out


_PROGRESS_STALE_S = 300.0  # 5 min — older `progress_updated_at` mutes the row.


def _progress_view(task: Task, now: datetime) -> dict[str, object]:
    """Render the live-progress columns for one task.

    Returns the strings the template needs (``elapsed``, ``progress`` text,
    ``eta``) plus the raw ``percent`` float for the ``<progress>`` bar's
    ``value`` attribute. ``is_stale`` is True when ``progress_updated_at``
    is older than :data:`_PROGRESS_STALE_S` — the template uses this to
    grey-out the percent and suppress ETA, signalling "stuck or WandB
    unreachable".
    """
    elapsed_s: float | None = None
    if task.claimed_at:
        try:
            elapsed_s = (now - datetime.fromisoformat(task.claimed_at)).total_seconds()
            elapsed_s = max(elapsed_s, 0.0)
        except ValueError:
            pass

    percent: float | None = None
    eta_s: float | None = None
    progress_text = "—"
    if (
        task.progress_step is not None
        and task.progress_total is not None
        and task.progress_total > 0
    ):
        percent = max(0.0, min(100.0, 100.0 * task.progress_step / task.progress_total))
        progress_text = (
            f"{metrics.compact_int(task.progress_step)} / "
            f"{metrics.compact_int(task.progress_total)}"
        )
        if (
            task.progress_step > 0
            and task.progress_runtime_s is not None
            and task.progress_runtime_s > 0
        ):
            remaining = max(0, task.progress_total - task.progress_step)
            eta_s = task.progress_runtime_s * remaining / task.progress_step

    is_stale = False
    if task.progress_updated_at:
        try:
            staleness = (now - datetime.fromisoformat(task.progress_updated_at)).total_seconds()
            if staleness > _PROGRESS_STALE_S:
                is_stale = True
                eta_s = None
        except ValueError:
            pass

    return {
        "elapsed": metrics.format_seconds(elapsed_s),
        "percent": percent,
        "percent_str": "—" if percent is None else f"{int(round(percent))}%",
        "progress_text": progress_text,
        "eta": metrics.format_seconds(eta_s),
        "is_stale": is_stale,
        "updated": (
            metrics.format_seconds(
                (now - datetime.fromisoformat(task.progress_updated_at)).total_seconds()
            )
            if task.progress_updated_at
            else "—"
        ),
    }


def _enrich_running(tasks: list[Task]) -> list[dict[str, object]]:
    """Attach a ``_progress_view`` to each running task; preserves order."""
    now = datetime.now(timezone.utc)
    return [{"task": t, "progress": _progress_view(t, now)} for t in tasks]


def _task_resource_panel(
    task: Task, config: cfg.Config
) -> tuple[str, str, "metrics.PowerTotals | None"]:
    """Build the GPU util/temp sparklines + totals row for one task.

    Returns ``("", "", None)`` when metrics are off, the task hasn't been
    claimed, or the SQLite store is unavailable. The template just hides
    the panel in that case.
    """
    if not config.metrics.enabled or not task.worker or not task.claimed_at:
        return "", "", None
    try:
        t0 = int(datetime.fromisoformat(task.claimed_at).timestamp())
    except ValueError:
        return "", "", None
    finished = task.finished_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        t1 = int(datetime.fromisoformat(finished).timestamp()) + 1
    except ValueError:
        return "", "", None
    worker_name = next(
        (w.name for w in config.workers if w.ssh_host == task.worker),
        task.worker,
    )
    try:
        store = MetricsStore(cfg.home_dir() / "metrics.sqlite")
        try:
            samples = store.samples_for_window(worker_name, t0, t1)
            totals_row = store.task_totals(task.id)
        finally:
            store.close()
    except Exception:
        return "", "", None
    util_svg = sparkline.render_sparkline(
        [s.gpu_util for s in samples],
        width=600,
        height=80,
        label=f"GPU util on {worker_name}",
    )
    temp_svg = sparkline.render_sparkline(
        [s.gpu_temp_c for s in samples],
        width=600,
        height=80,
        label=f"GPU temp on {worker_name}",
    )
    totals = None
    if totals_row is not None:
        totals = metrics.PowerTotals(
            cpu_wh=totals_row.cpu_wh,
            gpu_wh=totals_row.gpu_wh,
            cpu_seconds=totals_row.cpu_seconds,
            gpu_seconds=totals_row.gpu_seconds,
            n_tasks=1,
        )
    return util_svg, temp_svg, totals


def _worker_history_panels(samples) -> list[dict[str, object]]:
    """Pre-render the four metric sparklines for the worker history page."""
    if not samples:
        return []

    def _series(attr: str, label: str, units: str) -> dict[str, object]:
        values = [getattr(s, attr) for s in samples]
        present = [v for v in values if v is not None]
        latest = present[-1] if present else None
        return {
            "label": label,
            "units": units,
            "svg": sparkline.render_sparkline(values, width=900, height=120, label=label),
            "latest": latest,
            "min": min(present) if present else None,
            "max": max(present) if present else None,
        }

    return [
        _series("gpu_util", "GPU util %", "%"),
        _series("gpu_temp_c", "GPU temp", "°C"),
        _series("gpu_power_w", "GPU power", "W"),
        _series("cpu_util", "CPU util %", "%"),
    ]


def _group_recent_by_campaign(
    tasks: list[Task],
) -> list[tuple[str, dict[str, object]]]:
    """Group recent tasks: campaign -> {tasks, has_failed}.

    Preserves the list-wide mtime ordering: within each campaign section,
    tasks stay in the order the queue returned them (newest-first).
    """
    by_campaign: dict[str, list[Task]] = {}
    order: list[str] = []
    for t in tasks:
        key = _campaign_key(t)
        if key not in by_campaign:
            by_campaign[key] = []
            order.append(key)
        by_campaign[key].append(t)
    return [
        (
            c,
            {
                "tasks": by_campaign[c],
                "has_failed": any(
                    (t.exit_code is not None and t.exit_code != 0) for t in by_campaign[c]
                ),
            },
        )
        for c in order
    ]


def _derive_blockers(
    task: Task,
    *,
    paused: bool,
    draining: bool,
    queue: Queue,
) -> list[str]:
    """Return short user-facing reasons explaining why a queued task is not
    being admitted right now, derived from data the web process already has.

    Each reason is a phrase suitable for a bulleted list on the task detail
    page (e.g. ``"global pause flag is set"`` or ``"dependency abc-123 is not
    yet done"``). Returns an empty list when no obvious blocker applies — the
    task may still be waiting in the queue behind higher-priority tasks or
    on a thermal-throttled worker, but those checks live in the daemon
    (``priority._eligible`` + ``daemon._admit``) and re-implementing them in
    the web read path would race the daemon and slow every page load.

    Inputs:
      - ``task``: the queued task being inspected.
      - ``paused``: whether the global ``~/.odysseus/PAUSED`` flag is set.
      - ``draining``: whether the global ``~/.odysseus/DRAINING`` flag is set.
      - ``queue``: used to look up the state of each ``task.depends_on``
        parent via ``queue.where(parent_id)`` (returns a ``TaskState`` enum
        or ``None`` if the parent doesn't exist).

    Signals to consider (not exhaustive — pick what's actually useful for
    triage on a queued-task detail page):
      - global ``paused`` / ``draining``
      - ``task.frozen`` (a queued task can be marked frozen too)
      - ``task.next_retry_at`` in the future (retry cool-down)
      - any parent in ``task.depends_on`` that isn't in ``done/`` (use
        ``queue.where(parent_id)`` and the ``TaskState`` enum from
        ``odysseus.models``)
    """
    blockers: list[str] = []
    if paused:
        blockers.append("global pause flag is set")
    if draining:
        blockers.append("queue is draining; no new admissions")
    if task.frozen:
        blockers.append("task is frozen (SIGSTOP requested)")
    if task.next_retry_at:
        try:
            retry_at = datetime.fromisoformat(task.next_retry_at)
            if retry_at > datetime.now(timezone.utc):
                blockers.append(f"retry cool-down until {task.next_retry_at}")
        except ValueError:
            pass
    for parent_id in task.depends_on:
        parent_state = queue.where(parent_id)
        if parent_state != TaskState.DONE:
            state_str = parent_state.value if parent_state else "missing"
            blockers.append(f"depends on {parent_id} (state: {state_str})")
    return blockers


def create_app(queue: Queue, config: cfg.Config, daemon=None) -> FastAPI:
    app = FastAPI(title="odysseus")
    app.mount("/static", StaticFiles(directory=str(_WEB / "static")), name="static")

    def paused() -> bool:
        return (cfg.home_dir() / "PAUSED").exists()

    def draining() -> bool:
        return (cfg.home_dir() / "DRAINING").exists()

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "stats": queue.stats(),
                "paused": paused(),
                "draining": draining(),
            },
        )

    @app.get("/healthz")
    async def healthz() -> dict:
        stats = queue.stats()
        return {
            "status": "ok",
            "paused": paused(),
            "draining": draining(),
            "queued": stats.queued,
            "running": stats.running,
        }

    @app.get("/tasks", response_class=HTMLResponse)
    async def find_task(request: Request, id: str = Query("")) -> HTMLResponse:
        """Header search box: redirect to /tasks/<id> if the task exists,
        otherwise render a not-found page that links back to /."""
        tid = id.strip()
        if tid and queue.where(tid) is not None:
            return RedirectResponse(f"/tasks/{tid}", status_code=303)
        return templates.TemplateResponse(
            request,
            "not_found.html",
            {"id": tid},
            status_code=404,
        )

    @app.get("/partials/ledger", response_class=HTMLResponse)
    async def partial_ledger(
        request: Request,
        days: int = Query(7, ge=1, le=90),
        top_projects: int = Query(8, ge=1, le=50),
        top_campaigns: int = Query(6, ge=1, le=50),
    ) -> HTMLResponse:
        """GPU-hour ledger + queue ETA for the last ``days`` days.

        Reads done+failed across the active queue and the archive (so the
        rolling window survives ``odysseus archive``). Per-project and
        per-active-campaign GPU-hour totals come from
        :func:`metrics.runtime_seconds`; queue-ETA estimates use each
        project's median completed runtime over the same window.
        """
        since = datetime.now(timezone.utc) - timedelta(days=days)
        recent = queue.list_recent(10000, include_archive=True)
        in_window: list[Task] = []
        for t in recent:
            if not t.finished_at:
                continue
            try:
                if datetime.fromisoformat(t.finished_at) >= since:
                    in_window.append(t)
            except ValueError:
                continue

        gpu_hrs_proj = metrics.gpu_hours_by_project(in_window)
        gpu_hrs_camp = metrics.gpu_hours_by_campaign(in_window)
        med_runtime_proj = metrics.median_runtime_by_project(in_window)
        queued_now = queue.list_queued()
        running_now = queue.list_running()
        n_workers = _effective_concurrency(config, daemon)
        eta_seconds = metrics.eta_for_queue(queued_now, med_runtime_proj, n_workers)

        # Active-campaign rollup: campaigns with at least one task currently
        # queued or running. Sort by recent GPU-hours, then by remaining work.
        active_campaign_keys: dict[str, int] = {}
        for t in queued_now + running_now:
            key = t.campaign or ""
            if not key:
                continue
            active_campaign_keys[key] = active_campaign_keys.get(key, 0) + 1

        proj_rows = sorted(gpu_hrs_proj.items(), key=lambda kv: -kv[1])[:top_projects]
        camp_rows = sorted(
            ((c, gpu_hrs_camp.get(c, 0.0), active_campaign_keys[c]) for c in active_campaign_keys),
            key=lambda row: -row[1],
        )[:top_campaigns]

        return templates.TemplateResponse(
            request,
            "_ledger.html",
            {
                "days": days,
                "n_workers": n_workers,
                "queued_count": len(queued_now),
                "running_count": len(running_now),
                "eta_seconds": eta_seconds,
                "proj_rows": proj_rows,
                "camp_rows": camp_rows,
                "fmt_seconds": metrics.format_seconds,
            },
        )

    @app.get("/partials/workers", response_class=HTMLResponse)
    async def partial_workers(request: Request) -> HTMLResponse:
        statuses = await watchman.poll_all(config.workers)
        running = queue.list_running()
        slots_by_worker: dict[str, int] = {}
        for t in running:
            if t.worker:
                slots_by_worker[t.worker] = slots_by_worker.get(t.worker, 0) + 1
        if daemon is not None:
            health = {name: state.value for name, state in daemon.worker_health.items()}
        else:
            health = {
                w.name: (
                    WorkerHealth.UP.value
                    if statuses.get(w.name, None) and statuses[w.name].reachable
                    else WorkerHealth.DOWN.value
                )
                for w in config.workers
            }
        paused = {w.name: _worker_paused(w.name) for w in config.workers}
        return templates.TemplateResponse(
            request,
            "_workers.html",
            {
                "workers": config.workers,
                "statuses": statuses,
                "slots_by_worker": slots_by_worker,
                "health": health,
                "paused": paused,
            },
        )

    @app.get("/partials/running", response_class=HTMLResponse)
    async def partial_running(
        request: Request,
        project: str | None = Query(None),
        worker: str | None = Query(None),
        campaign: str | None = Query(None),
        exit_code: str | None = Query(None),
    ) -> HTMLResponse:
        tasks = queue.list_running(
            project=project, worker=worker, campaign=campaign, exit_code=exit_code
        )
        return templates.TemplateResponse(
            request, "_running.html", {"rows": _enrich_running(tasks)}
        )

    @app.get("/partials/queued", response_class=HTMLResponse)
    async def partial_queued(
        request: Request,
        project: str | None = Query(None),
        worker: str | None = Query(None),
        campaign: str | None = Query(None),
        exit_code: str | None = Query(None),
    ) -> HTMLResponse:
        tasks = queue.list_queued(
            project=project, worker=worker, campaign=campaign, exit_code=exit_code
        )
        campaigns = _group_by_campaign_and_priority(tasks)
        summaries = _summarize_campaigns(
            queue,
            [c for c, _ in campaigns],
            effective_concurrency=_effective_concurrency(config, daemon),
        )
        return templates.TemplateResponse(
            request,
            "_queued.html",
            {
                "campaigns": campaigns,
                "paused": paused(),
                "summaries": summaries,
                "fmt_seconds": metrics.format_seconds,
            },
        )

    @app.get("/partials/recent", response_class=HTMLResponse)
    async def partial_recent(
        request: Request,
        project: str | None = Query(None),
        worker: str | None = Query(None),
        campaign: str | None = Query(None),
        state: str | None = Query(None),
        exit_code: str | None = Query(None),
    ) -> HTMLResponse:
        tasks = queue.list_recent(
            50,
            project=project,
            worker=worker,
            campaign=campaign,
            state=state,
            exit_code=exit_code,
        )
        campaigns = _group_recent_by_campaign(tasks)
        summaries = _summarize_campaigns(
            queue,
            [c for c, _ in campaigns],
            effective_concurrency=_effective_concurrency(config, daemon),
        )
        return templates.TemplateResponse(
            request,
            "_recent.html",
            {
                "campaigns": campaigns,
                "summaries": summaries,
                "fmt_seconds": metrics.format_seconds,
            },
        )

    @app.get("/campaigns/compare", response_class=HTMLResponse)
    async def campaigns_compare(
        request: Request,
        c1: str | None = Query(None),
        c2: str | None = Query(None),
        project: str | None = Query(None),
    ) -> HTMLResponse:
        """Side-by-side rollup + paired-Δ for two campaigns of the same project.

        ``project`` selects the per-project ``headline_metric`` config; if not
        given, the project is inferred from the first task in either campaign.
        Both campaigns are loaded via :meth:`Queue.list_by_campaign`; per-seed
        ``results.json`` is read from the local SMB-mounted runs/ directory.
        """
        # Fetch recent campaign ids for the picker datalist.
        recent_campaigns: list[str] = []
        seen_camp: set[str] = set()
        for t in queue.list_recent(500, include_archive=True):
            key = t.campaign
            if key and key not in seen_camp:
                seen_camp.add(key)
                recent_campaigns.append(key)
        comparison = None
        if c1 and c2:
            c1_state = queue.list_by_campaign(c1)
            c2_state = queue.list_by_campaign(c2)
            # Project inference: any non-empty task list works; pick the first.
            project_name = project
            if not project_name:
                for tasks in list(c1_state.values()) + list(c2_state.values()):
                    if tasks:
                        project_name = tasks[0].project
                        break
            project_cfg = config.project(project_name) if project_name else {}
            comparison = metrics.compare_campaigns(
                c1_state, c2_state, project_cfg, c1_id=c1, c2_id=c2
            )
        return templates.TemplateResponse(
            request,
            "campaign_compare.html",
            {
                "c1": c1,
                "c2": c2,
                "comparison": comparison,
                "recent_campaigns": recent_campaigns,
                "fmt_seconds": metrics.format_seconds,
            },
        )

    @app.get("/timeline", response_class=HTMLResponse)
    async def timeline(
        request: Request,
        days: int = Query(7, ge=1, le=30),
    ) -> HTMLResponse:
        """Worker × time Gantt of recent + currently-running tasks.

        Loads the union of done/failed (with archive included) and active
        running tasks, clips bars to the window, and groups by worker. Pure
        CSS bars; tooltips carry full task id, project, duration.
        """
        now = datetime.now(timezone.utc)
        window_start = now - timedelta(days=days)
        recent = queue.list_recent(10000, include_archive=True)
        running = queue.list_running()
        tasks: list[Task] = list(running)
        for t in recent:
            if not t.claimed_at:
                continue
            try:
                if datetime.fromisoformat(t.claimed_at) >= window_start:
                    tasks.append(t)
            except ValueError:
                continue
        # Project bars and bucket per worker.
        bars = _gantt_bars(tasks, window_start=window_start, window_end=now)
        by_worker: dict[str, list[dict[str, object]]] = {}
        for b in bars:
            t = b["task"]  # type: ignore[assignment]
            worker = t.worker or "—"
            by_worker.setdefault(worker, []).append(b)
        # Order workers per config (so worker-0/1 stay in their familiar
        # places) with any unconfigured worker appended after.
        worker_order = [w.name for w in config.workers]
        for w in by_worker:
            if w not in worker_order:
                worker_order.append(w)
        lanes = [
            {"worker": w, "bars": sorted(by_worker[w], key=lambda b: b["left_pct"])}
            for w in worker_order
            if w in by_worker
        ]
        # Day boundaries on the time axis: one tick per UTC midnight inside
        # the window. left_pct of each tick mirrors the bar projection.
        ticks: list[dict[str, object]] = []
        span_s = (now - window_start).total_seconds() or 1.0
        cursor = window_start.replace(hour=0, minute=0, second=0, microsecond=0)
        if cursor < window_start:
            cursor += timedelta(days=1)
        while cursor <= now:
            ticks.append(
                {
                    "left_pct": 100.0 * (cursor - window_start).total_seconds() / span_s,
                    "label": cursor.strftime("%m-%d"),
                }
            )
            cursor += timedelta(days=1)
        return templates.TemplateResponse(
            request,
            "timeline.html",
            {
                "days": days,
                "lanes": lanes,
                "ticks": ticks,
                "now_left_pct": 100.0,
                "fmt_seconds": metrics.format_seconds,
            },
        )

    @app.get("/workers/{worker_name}", response_class=HTMLResponse)
    async def worker_detail(
        request: Request,
        worker_name: str,
        days: int = Query(7, ge=1, le=90),
    ) -> HTMLResponse:
        worker_cfg = config.worker(worker_name)
        if worker_cfg is None:
            raise HTTPException(404)
        statuses = await watchman.poll_all([worker_cfg])
        status = statuses.get(worker_name)
        slots_used = sum(
            1 for t in queue.list_running(worker=worker_name) if t.worker == worker_name
        )
        if daemon is not None:
            health = daemon.worker_health.get(worker_name, WorkerHealth.DOWN).value
        else:
            health = (
                WorkerHealth.UP.value if status and status.reachable else WorkerHealth.DOWN.value
            )
        # Pull a generous window of history (the worker filter trims it
        # cheaply); summarize per project; show the 50 newest.
        all_recent = queue.list_recent(2000, worker=worker_name)
        since = datetime.now(timezone.utc) - timedelta(days=days)
        project_stats = metrics.summarize_worker_recent(all_recent, since=since)
        recent_runs = all_recent[:50]
        return templates.TemplateResponse(
            request,
            "worker_detail.html",
            {
                "worker": worker_cfg,
                "status": status,
                "health": health,
                "slots_used": slots_used,
                "paused": _worker_paused(worker_name),
                "days": days,
                "project_stats": project_stats,
                "recent_runs": recent_runs,
                "fmt_seconds": metrics.format_seconds,
            },
        )

    @app.get("/tasks/{task_id}", response_class=HTMLResponse)
    async def task_detail(request: Request, task_id: str) -> HTMLResponse:
        where = queue.where(task_id)
        if where is None:
            raise HTTPException(404)
        task_path = queue.root / where.value / f"{task_id}.yaml"
        task = Task.from_yaml_path(task_path)
        log_path = queue.log_path(task_id)
        log = log_path.read_text(errors="replace") if log_path.exists() else "(no log yet)"
        progress = _progress_view(task, datetime.now(timezone.utc))
        gpu_util_svg, gpu_temp_svg, task_totals = _task_resource_panel(task, config)
        blockers: list[str] = []
        if where == TaskState.QUEUED:
            blockers = _derive_blockers(
                task,
                paused=paused(),
                draining=draining(),
                queue=queue,
            )
        return templates.TemplateResponse(
            request,
            "task_detail.html",
            {
                "task": task,
                "state": where.value,
                "log": log[-8000:],
                "progress": progress,
                "gpu_util_svg": gpu_util_svg,
                "gpu_temp_svg": gpu_temp_svg,
                "task_totals": task_totals,
                "blockers": blockers,
            },
        )

    @app.get("/workers/{worker_name}/history", response_class=HTMLResponse)
    async def worker_history(
        request: Request,
        worker_name: str,
        hours: int = Query(24, ge=1, le=168),
    ) -> HTMLResponse:
        """Time-series view of one worker's util/temp/power.

        All four sparklines are rendered server-side as SVG polylines —
        no JS, no chart library. The SVG inherits ``currentColor`` from
        ``style.css`` so dark/light mode just works.
        """
        worker_cfg = config.worker(worker_name)
        if worker_cfg is None:
            raise HTTPException(404)
        if not config.metrics.enabled:
            return templates.TemplateResponse(
                request,
                "worker_history.html",
                {
                    "worker": worker_cfg,
                    "hours": hours,
                    "metrics_enabled": False,
                    "samples": [],
                    "panels": [],
                },
            )
        since = int(datetime.now(timezone.utc).timestamp()) - hours * 3600
        try:
            store = MetricsStore(cfg.home_dir() / "metrics.sqlite")
            try:
                samples = store.worker_history(worker_name, since)
            finally:
                store.close()
        except Exception:
            samples = []
        panels = _worker_history_panels(samples)
        return templates.TemplateResponse(
            request,
            "worker_history.html",
            {
                "worker": worker_cfg,
                "hours": hours,
                "metrics_enabled": True,
                "samples": samples,
                "panels": panels,
            },
        )

    @app.get("/campaigns/{campaign_id}", response_class=HTMLResponse)
    async def campaign_detail(request: Request, campaign_id: str) -> HTMLResponse:
        """Single-campaign drill-down: rollup, tasks, failure-pattern banner.

        Lists every task in the campaign across all four states, plus the
        Phase-2 power totals (when available) and any active failure-pattern
        alert that fired against this campaign id.
        """
        by_state = queue.list_by_campaign(campaign_id)
        all_tasks = [t for s in TaskState for t in by_state.get(s, [])]
        if not all_tasks:
            raise HTTPException(404)
        progress = metrics.summarize_campaign(
            by_state, effective_concurrency=_effective_concurrency(config, daemon)
        )
        # Power totals (best-effort; empty dict if the store is unhappy).
        task_totals = {}
        if config.metrics.enabled:
            try:
                store = MetricsStore(cfg.home_dir() / "metrics.sqlite")
                try:
                    task_totals = store.all_task_totals()
                finally:
                    store.close()
            except Exception:
                task_totals = {}
        camp_power = metrics.power_totals_by(all_tasks, task_totals, key="campaign").get(
            campaign_id, metrics.PowerTotals()
        )
        camp_alerts = [
            a for a in failure_patterns.read_alerts(cfg.home_dir()) if a.campaign_id == campaign_id
        ]
        # Sort tasks: failed first (most surprising), then queued, running, done.
        state_order = {
            TaskState.FAILED: 0,
            TaskState.RUNNING: 1,
            TaskState.QUEUED: 2,
            TaskState.DONE: 3,
        }
        tasks_sorted = sorted(
            ((t, s) for s in TaskState for t in by_state.get(s, [])),
            key=lambda ts: (state_order[ts[1]], ts[0].id),
        )
        running_tasks = by_state.get(TaskState.RUNNING, [])
        has_running_unfrozen = any(not t.frozen for t in running_tasks)
        has_frozen = any(t.frozen for t in running_tasks)
        return templates.TemplateResponse(
            request,
            "campaign_detail.html",
            {
                "campaign_id": campaign_id,
                "progress": progress,
                "power": camp_power,
                "alerts": camp_alerts,
                "tasks": tasks_sorted,
                "queued_count": progress.queued,
                "has_running_unfrozen": has_running_unfrozen,
                "has_frozen": has_frozen,
                "fmt_seconds": metrics.format_seconds,
            },
        )

    @app.get("/partials/alerts", response_class=HTMLResponse)
    async def partial_alerts(request: Request) -> HTMLResponse:
        """Dashboard banner for active failure-pattern alerts.

        Empty when no campaign has hit the threshold — the section just
        renders nothing, no layout impact.
        """
        alerts = failure_patterns.read_alerts(cfg.home_dir())
        return templates.TemplateResponse(
            request,
            "_alerts.html",
            {"alerts": alerts},
        )

    @app.post("/actions/cancel-campaign/{campaign_id}")
    async def act_cancel_campaign(campaign_id: str) -> RedirectResponse:
        """Cancel every queued task in ``campaign_id``. Running tasks are
        left alone — use the normal cancel/abort path for those."""
        by_state = queue.list_by_campaign(campaign_id)
        cancelled = 0
        for t in by_state.get(TaskState.QUEUED, []):
            try:
                queue.cancel(t.id)
                cancelled += 1
            except FileNotFoundError:
                continue
        return RedirectResponse(f"/campaigns/{campaign_id}", status_code=303)

    @app.get("/tasks/{task_id}/log/stream")
    async def task_log_stream(request: Request, task_id: str) -> StreamingResponse:
        """SSE live tail of a task's log file.

        Seeks to current EOF at connection time and streams new bytes from
        there. The task detail page renders the last ~8 KB as a static
        snapshot in the ``<pre>`` element so the initial context is already
        on screen. Closes after the task lands in done/ or failed/ and two
        empty polls confirm the log has been fully flushed.
        """
        if queue.where(task_id) is None:
            raise HTTPException(404)
        log_path = queue.log_path(task_id)

        idle_sleep_s = 0.5
        heartbeat_s = 15.0
        post_finish_idle_ticks = 2

        async def gen():
            loop = asyncio.get_event_loop()
            last_beat = loop.time()
            pos = log_path.stat().st_size if log_path.exists() else 0
            line_buf = ""

            idle_after_finish = 0
            while True:
                if await request.is_disconnected():
                    return

                state = queue.where(task_id)
                finished = state in (TaskState.DONE, TaskState.FAILED)

                chunk = ""
                if log_path.exists():
                    try:
                        with log_path.open("r", encoding="utf-8", errors="replace") as f:
                            f.seek(pos)
                            chunk = f.read()
                            pos = f.tell()
                    except OSError:
                        chunk = ""

                if chunk:
                    idle_after_finish = 0
                    line_buf += chunk
                    lines = line_buf.split("\n")
                    line_buf = lines[-1]
                    for line in lines[:-1]:
                        yield f"data: {_html.escape(line)}\n\n"
                elif finished:
                    idle_after_finish += 1
                    if idle_after_finish >= post_finish_idle_ticks:
                        if line_buf:
                            yield f"data: {_html.escape(line_buf)}\n\n"
                        return

                now = loop.time()
                if now - last_beat >= heartbeat_s:
                    yield ": keep-alive\n\n"
                    last_beat = now

                await asyncio.sleep(idle_sleep_s)

        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        return StreamingResponse(gen(), media_type="text/event-stream", headers=headers)

    @app.post("/actions/enqueue")
    async def act_enqueue(
        project: str = Form(...),
        command: str = Form(...),
        priority_: int = Form(0, alias="priority"),
        device: str = Form(""),
        name: str = Form(""),
        description: str = Form(""),
    ) -> RedirectResponse:
        enqueue_service.enqueue_one(
            queue,
            config,
            project=project,
            command=command,
            priority=priority_,
            device=device or None,
            name=name or None,
            description=description or None,
            skip_validation=True,
        )
        return RedirectResponse("/", status_code=303)

    @app.get("/sweep", response_class=HTMLResponse)
    async def sweep_form(request: Request) -> HTMLResponse:
        """Render the full sweep submission form (`enqueue-seeds` UI)."""
        return templates.TemplateResponse(
            request,
            "sweep.html",
            {
                "workers": config.workers,
                "projects": sorted({t.project for t in queue.list_queued()}),
            },
        )

    @app.post("/actions/enqueue-seeds")
    async def act_enqueue_seeds(request: Request):
        """Submit a sweep, or render the dry-run preview if ``dry_run=1``.

        Multi-select fields (``exclude_workers``, ``requires``) come in as
        repeated form names — easier to parse via ``await request.form()``
        than to spell out 13 ``Form(...)`` parameters.
        """
        form = await request.form()
        dry_run = bool(form.get("dry_run"))
        seeds_spec = str(form.get("seeds", "")).strip()
        try:
            seeds = enqueue_service.parse_seed_range(seeds_spec)
        except ValueError as e:
            return templates.TemplateResponse(
                request,
                "_sweep_preview.html",
                {"result": None, "error": f"bad seed range: {e}"},
                status_code=400,
            )

        def _str(field_name: str) -> str | None:
            v = form.get(field_name)
            return str(v).strip() if v else None

        def _int(field_name: str) -> int | None:
            v = form.get(field_name)
            if v in (None, ""):
                return None
            try:
                return int(str(v))
            except ValueError:
                return None

        def _multi(field_name: str) -> list[str]:
            return [str(v).strip() for v in form.getlist(field_name) if str(v).strip()]

        result = enqueue_service.enqueue_seeds(
            queue,
            config,
            project=str(form.get("project", "")).strip(),
            condition=str(form.get("condition", "")).strip(),
            seeds=seeds,
            priority=_int("priority") or 5,
            script=_str("script"),
            cmd_template=_str("cmd_template"),
            name_template=_str("name_template"),
            description_template=_str("description_template"),
            campaign=_str("campaign"),
            exclude_workers=_multi("exclude_workers"),
            prefer_worker=_str("prefer_worker"),
            requires=_multi("requires"),
            min_gpu_mb=_int("min_gpu_mb"),
            dry_run=dry_run,
            dedup=bool(form.get("dedup")),
            skip_validation=bool(form.get("skip_validation")),
            force=bool(form.get("force")),
        )
        if dry_run:
            return templates.TemplateResponse(
                request,
                "_sweep_preview.html",
                {"result": result, "error": None},
            )
        return RedirectResponse(f"/?enqueued={len(result.queued_ids)}", status_code=303)

    @app.post("/actions/cancel/{task_id}")
    async def act_cancel(task_id: str) -> RedirectResponse:
        queue.cancel(task_id)
        return RedirectResponse("/", status_code=303)

    @app.post("/actions/requeue/{task_id}")
    async def act_requeue(task_id: str) -> RedirectResponse:
        queue.requeue(task_id, next_retry_at=None, last_error=None)
        return RedirectResponse("/", status_code=303)

    @app.post("/actions/requeue-campaign/{campaign_id}")
    async def act_requeue_campaign(campaign_id: str) -> RedirectResponse:
        buckets = queue.list_by_campaign(campaign_id)
        for t in buckets[TaskState.FAILED]:
            try:
                queue.requeue(t.id, next_retry_at=None, last_error=None)
            except FileNotFoundError:
                continue
        return RedirectResponse("/", status_code=303)

    @app.post("/actions/bump/{task_id}")
    async def act_bump(task_id: str) -> RedirectResponse:
        try:
            queue.bump(task_id, delta=5)
        except FileNotFoundError:
            pass
        return RedirectResponse("/", status_code=303)

    @app.post("/actions/set-priority/{task_id}")
    async def act_set_priority(
        task_id: str, priority_: int = Form(..., alias="priority")
    ) -> RedirectResponse:
        try:
            queue.set_priority(task_id, priority_)
        except FileNotFoundError:
            pass
        return RedirectResponse(f"/tasks/{task_id}", status_code=303)

    @app.get("/projects/queued")
    async def projects_queued() -> list[str]:
        """Distinct project names with at least one queued task. Used by
        the bump-project / cancel-project modals' <datalist>."""
        return sorted({t.project for t in queue.list_queued()})

    @app.post("/actions/bump-project")
    async def act_bump_project(
        project: str = Form(...),
        delta: int = Form(5),
        campaign: str = Form(""),
    ) -> RedirectResponse:
        """Mirrors `cli._cmd_bump_project`: add ``delta`` to every queued
        task in the project (optionally narrowed to one campaign)."""
        tasks = queue.list_by_project(project, states=("queued",), campaign=campaign or None)
        for t in tasks:
            try:
                queue.bump(t.id, delta=delta)
            except FileNotFoundError:
                continue
        return RedirectResponse("/", status_code=303)

    @app.post("/actions/cancel-project")
    async def act_cancel_project(
        project: str = Form(...),
        campaign: str = Form(""),
    ) -> RedirectResponse:
        """Mirrors `cli._cmd_cancel_project --yes`: cancel every queued task
        in the project (optionally narrowed to one campaign). Running tasks
        are left alone."""
        tasks = queue.list_by_project(project, states=("queued",), campaign=campaign or None)
        for t in tasks:
            try:
                queue.cancel(t.id)
            except FileNotFoundError:
                continue
        return RedirectResponse("/", status_code=303)

    @app.post("/actions/archive")
    async def act_archive(
        older_than_days: int = Form(...),
        dry_run: str = Form(""),
    ) -> RedirectResponse:
        """Mirrors `cli._cmd_archive`. Counts come back via flash query
        params on the redirect to /settings (matches the existing
        ?saved=1 pattern)."""
        counts = queue.archive_older_than(older_than_days, dry_run=bool(dry_run))
        verb = "would_archive" if dry_run else "archived"
        params = (
            f"?{verb}=1&done={counts['done']}&failed={counts['failed']}"
            f"&logs={counts['logs']}&skipped={counts['skipped']}"
        )
        return RedirectResponse(f"/settings{params}", status_code=303)

    @app.post("/actions/bulk/bump")
    async def act_bulk_bump(task_ids: list[str] = Form(...)) -> RedirectResponse:
        for tid in task_ids:
            try:
                queue.bump(tid, delta=5)
            except FileNotFoundError:
                continue
        return RedirectResponse("/", status_code=303)

    @app.post("/actions/bulk/cancel")
    async def act_bulk_cancel(task_ids: list[str] = Form(...)) -> RedirectResponse:
        for tid in task_ids:
            try:
                queue.cancel(tid)
            except FileNotFoundError:
                continue
        return RedirectResponse("/", status_code=303)

    @app.post("/actions/bulk/requeue")
    async def act_bulk_requeue(task_ids: list[str] = Form(...)) -> RedirectResponse:
        for tid in task_ids:
            try:
                queue.requeue(tid, next_retry_at=None, last_error=None)
            except FileNotFoundError:
                continue
        return RedirectResponse("/", status_code=303)

    @app.post("/actions/freeze/{task_id}")
    async def act_freeze(task_id: str) -> RedirectResponse:
        if queue.where(task_id) != TaskState.RUNNING:
            raise HTTPException(409, detail="task is not running")
        supervisor_mod.request_freeze(cfg.home_dir(), task_id)
        return RedirectResponse(f"/tasks/{task_id}", status_code=303)

    @app.post("/actions/thaw/{task_id}")
    async def act_thaw(task_id: str) -> RedirectResponse:
        if queue.where(task_id) != TaskState.RUNNING:
            raise HTTPException(409, detail="task is not running")
        supervisor_mod.request_thaw(cfg.home_dir(), task_id)
        return RedirectResponse(f"/tasks/{task_id}", status_code=303)

    @app.post("/actions/freeze-campaign/{campaign_id}")
    async def act_freeze_campaign(campaign_id: str) -> RedirectResponse:
        home = cfg.home_dir()
        for t in queue.list_running(campaign=campaign_id):
            supervisor_mod.request_freeze(home, t.id)
        return RedirectResponse("/", status_code=303)

    @app.post("/actions/thaw-campaign/{campaign_id}")
    async def act_thaw_campaign(campaign_id: str) -> RedirectResponse:
        home = cfg.home_dir()
        for t in queue.list_running(campaign=campaign_id):
            supervisor_mod.request_thaw(home, t.id)
        return RedirectResponse("/", status_code=303)

    @app.post("/actions/bulk/freeze")
    async def act_bulk_freeze(task_ids: list[str] = Form(...)) -> RedirectResponse:
        home = cfg.home_dir()
        for tid in task_ids:
            if queue.where(tid) == TaskState.RUNNING:
                supervisor_mod.request_freeze(home, tid)
        return RedirectResponse("/", status_code=303)

    @app.post("/actions/bulk/thaw")
    async def act_bulk_thaw(task_ids: list[str] = Form(...)) -> RedirectResponse:
        home = cfg.home_dir()
        for tid in task_ids:
            if queue.where(tid) == TaskState.RUNNING:
                supervisor_mod.request_thaw(home, tid)
        return RedirectResponse("/", status_code=303)

    @app.post("/actions/pause")
    async def act_pause() -> RedirectResponse:
        (cfg.home_dir() / "PAUSED").touch()
        return RedirectResponse("/", status_code=303)

    @app.post("/actions/resume")
    async def act_resume() -> RedirectResponse:
        (cfg.home_dir() / "PAUSED").unlink(missing_ok=True)
        return RedirectResponse("/", status_code=303)

    @app.post("/actions/drain")
    async def act_drain() -> RedirectResponse:
        (cfg.home_dir() / "DRAINING").touch()
        return RedirectResponse("/", status_code=303)

    @app.post("/actions/undrain")
    async def act_undrain() -> RedirectResponse:
        (cfg.home_dir() / "DRAINING").unlink(missing_ok=True)
        return RedirectResponse("/", status_code=303)

    @app.post("/actions/pause-worker/{name}")
    async def act_pause_worker(name: str, evict: str = Form("")) -> RedirectResponse:
        # Touch the flag files directly (web and daemon are separate
        # processes — see the three-process architecture in CLAUDE.md);
        # the daemon's next tick consumes them.
        if config.worker(name) is None:
            raise HTTPException(404)
        workers_dir = cfg.home_dir() / "workers"
        workers_dir.mkdir(parents=True, exist_ok=True)
        (workers_dir / f"{name}.PAUSED").touch()
        if evict:
            (workers_dir / f"{name}.EVICT").touch()
        return RedirectResponse(f"/workers/{name}", status_code=303)

    @app.post("/actions/resume-worker/{name}")
    async def act_resume_worker(name: str) -> RedirectResponse:
        if config.worker(name) is None:
            raise HTTPException(404)
        flag = cfg.home_dir() / "workers" / f"{name}.PAUSED"
        flag.unlink(missing_ok=True)
        return RedirectResponse(f"/workers/{name}", status_code=303)

    @app.get("/usage", response_class=HTMLResponse)
    async def usage_page(
        request: Request,
        days: int = Query(30, ge=1, le=365),
        top: int = Query(20, ge=1, le=200),
    ) -> HTMLResponse:
        """CPU+GPU accounting page: per-project / campaign / worker totals.

        Pulls per-task aggregates from ``~/.odysseus/metrics.sqlite`` (written
        by the supervisor at finalize), joined against done/failed tasks
        finished within the last ``days`` days. Tasks finished before metrics
        were enabled (or with no overlapping samples) are silently skipped —
        ``n_attributed`` in each row tells you how many tasks contributed.
        """
        since = datetime.now(timezone.utc) - timedelta(days=days)
        recent = queue.list_recent(20000, include_archive=True)
        in_window: list[Task] = []
        for t in recent:
            if not t.finished_at:
                continue
            try:
                if datetime.fromisoformat(t.finished_at) >= since:
                    in_window.append(t)
            except ValueError:
                continue

        # Best-effort metrics load — if SQLite is unhappy, render the page
        # with empty totals rather than 500ing.
        task_totals: dict[str, object] = {}
        if config.metrics.enabled:
            try:
                store = MetricsStore(cfg.home_dir() / "metrics.sqlite")
                try:
                    task_totals = store.all_task_totals()
                finally:
                    store.close()
            except Exception:
                task_totals = {}

        proj_totals = metrics.power_totals_by(in_window, task_totals, key="project")
        camp_totals = metrics.power_totals_by(in_window, task_totals, key="campaign")
        wkr_totals = metrics.power_totals_by(in_window, task_totals, key="worker")

        gpu_hrs_proj = metrics.gpu_hours_by_project(in_window)
        gpu_hrs_camp = metrics.gpu_hours_by_campaign(in_window)
        gpu_hrs_wkr = metrics.gpu_hours_by_worker(in_window)

        def _row(bucket: str, totals: metrics.PowerTotals, hours: float) -> dict:
            return {
                "bucket": bucket,
                "wall_hours": hours,
                "gpu_wh": totals.gpu_wh,
                "cpu_wh": totals.cpu_wh,
                "gpu_kwh": totals.gpu_wh / 1000.0,
                "n_tasks_attributed": totals.n_tasks,
            }

        proj_rows = sorted(
            [
                _row(p, proj_totals.get(p, metrics.PowerTotals()), h)
                for p, h in gpu_hrs_proj.items()
            ],
            key=lambda r: -r["wall_hours"],
        )[:top]
        camp_rows = sorted(
            [
                _row(c, camp_totals.get(c, metrics.PowerTotals()), h)
                for c, h in gpu_hrs_camp.items()
                if c
            ],
            key=lambda r: -r["wall_hours"],
        )[:top]
        wkr_rows = sorted(
            [_row(w, wkr_totals.get(w, metrics.PowerTotals()), h) for w, h in gpu_hrs_wkr.items()],
            key=lambda r: -r["wall_hours"],
        )

        grand_total = metrics.PowerTotals()
        for tot in proj_totals.values():
            grand_total.cpu_wh += tot.cpu_wh
            grand_total.gpu_wh += tot.gpu_wh
            grand_total.cpu_seconds += tot.cpu_seconds
            grand_total.gpu_seconds += tot.gpu_seconds
            grand_total.n_tasks += tot.n_tasks

        return templates.TemplateResponse(
            request,
            "usage.html",
            {
                "days": days,
                "n_tasks_total": len(in_window),
                "n_tasks_attributed": grand_total.n_tasks,
                "grand_total": grand_total,
                "proj_rows": proj_rows,
                "camp_rows": camp_rows,
                "wkr_rows": wkr_rows,
                "fmt_seconds": metrics.format_seconds,
            },
        )

    @app.get("/settings", response_class=HTMLResponse)
    async def settings_page(request: Request) -> HTMLResponse:
        qp = request.query_params
        archive_flash = None
        if qp.get("archived") == "1" or qp.get("would_archive") == "1":
            archive_flash = {
                "verb": "would archive" if qp.get("would_archive") == "1" else "archived",
                "done": int(qp.get("done", 0) or 0),
                "failed": int(qp.get("failed", 0) or 0),
                "logs": int(qp.get("logs", 0) or 0),
                "skipped": int(qp.get("skipped", 0) or 0),
            }
        return templates.TemplateResponse(
            request,
            "settings.html",
            {
                "notif": config.notifications,
                "workers": config.workers,
                "env_path": str(cfg.env_path()),
                "config_path": str(cfg.config_path()),
                "saved": qp.get("saved") == "1",
                "error": qp.get("error"),
                "archive_flash": archive_flash,
            },
        )

    @app.post("/settings/notifications")
    async def save_notifications(
        enabled: str | None = Form(None),
        from_address: str = Form(""),
        recipients: str = Form(""),
        dashboard_url: str = Form(""),
        ev_campaign_completed: str | None = Form(None),
        ev_task_abandoned: str | None = Form(None),
        ev_worker_down: str | None = Form(None),
        ev_daemon_error: str | None = Form(None),
    ) -> RedirectResponse:
        # Unchecked checkboxes simply don't submit — presence of the form
        # field means "on".
        recipient_list = [
            line.strip() for line in recipients.replace(",", "\n").splitlines() if line.strip()
        ]
        config.notifications.enabled = bool(enabled)
        config.notifications.from_address = (
            from_address.strip() or config.notifications.from_address
        )
        config.notifications.recipients = recipient_list
        config.notifications.dashboard_url = (
            dashboard_url.strip() or config.notifications.dashboard_url
        )
        config.notifications.events = {
            "campaign_completed": bool(ev_campaign_completed),
            "task_abandoned": bool(ev_task_abandoned),
            "worker_down": bool(ev_worker_down),
            "daemon_error": bool(ev_daemon_error),
        }
        cfg.save_notifications(config.notifications)
        if daemon is not None:
            # In-process daemon — mirror the change so the next tick picks
            # up new toggles without waiting for SIGHUP.
            daemon.cfg.notifications = config.notifications
        else:
            # Split-process setup — signal the admission daemon via its
            # pidfile so it reloads on the next tick.
            _sighup_daemon()
        return RedirectResponse("/settings?saved=1", status_code=303)

    @app.post("/settings/workers")
    async def save_workers_settings(request: Request) -> RedirectResponse:
        """Persist per-worker slot + thermal ceiling edits from the UI.

        Form shape: dynamic fields ``slots__<name>``, ``cpu__<name>``, and
        ``gpu__<name>`` per configured worker. Unchecked / missing fields
        leave the current value alone. Validation failures short-circuit with
        ``?error=...`` and write nothing.
        """
        form = await request.form()

        # Build a shadow copy keyed by name so a bad value on one worker
        # doesn't half-apply to the rest.
        pending: dict[str, dict[str, float | int]] = {}
        for w in config.workers:
            updates: dict[str, float | int] = {}

            raw_slots = form.get(f"slots__{w.name}")
            if raw_slots not in (None, ""):
                try:
                    slots = int(str(raw_slots))
                except ValueError:
                    return RedirectResponse(
                        f"/settings?error=invalid+slots+for+{w.name}",
                        status_code=303,
                    )
                if not 1 <= slots <= 32:
                    return RedirectResponse(
                        f"/settings?error=slots+for+{w.name}+out+of+range+(1-32)",
                        status_code=303,
                    )
                updates["max_per_worker"] = slots

            for key, attr, lo, hi in (
                ("cpu__", "max_cpu_temp_c", 50.0, 110.0),
                ("gpu__", "max_gpu_temp_c", 50.0, 110.0),
            ):
                raw = form.get(f"{key}{w.name}")
                if raw in (None, ""):
                    continue
                try:
                    val = float(str(raw))
                except ValueError:
                    return RedirectResponse(
                        f"/settings?error=invalid+{attr}+for+{w.name}",
                        status_code=303,
                    )
                if not lo <= val <= hi:
                    return RedirectResponse(
                        f"/settings?error={attr}+for+{w.name}+out+of+range" f"+({lo:.0f}-{hi:.0f})",
                        status_code=303,
                    )
                updates[attr] = val

            if updates:
                pending[w.name] = updates

        # Apply to the in-memory config, save, then mirror onto the live
        # daemon so the next admission tick picks up new ceilings / slot
        # counts without waiting for SIGHUP.
        for w in config.workers:
            updates = pending.get(w.name, {})
            for attr, val in updates.items():
                setattr(w, attr, val)
        cfg.save_worker_settings(config.workers)
        if daemon is not None:
            for w in config.workers:
                live = daemon.cfg.worker(w.name)
                if live is None:
                    continue
                live.max_per_worker = w.max_per_worker
                live.max_cpu_temp_c = w.max_cpu_temp_c
                live.max_gpu_temp_c = w.max_gpu_temp_c
        else:
            # Worker settings aren't in the SIGHUP hot-reload matrix today;
            # the daemon needs a full restart to pick up some of them. We
            # still fire SIGHUP so ``config.yaml``-backed fields (like
            # ``projects`` and ``notifications``) land quickly.
            _sighup_daemon()

        return RedirectResponse("/settings?saved=1", status_code=303)

    return app
