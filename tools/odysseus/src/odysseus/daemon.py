"""Persistent admission loop.

The daemon no longer owns running tasks directly — instead, it spawns one
detached :mod:`supervisor` process per task (via
``start_new_session=True``) and forgets about it. A daemon restart does
not touch supervisors or the remote work they manage. The daemon's
remaining responsibilities are:

  1. **Refresh running-view**: rebuild ``self.running`` each tick by
     scanning supervisor pidfiles under ``~/.odysseus/supervisors/``.
     Dead supervisors trigger the stale-supervisor sweep.
  2. **Probe**: hit Watchman /metrics on every worker; update per-worker
     health state and collect DOWN→UP transitions.
  3. **Orphan sweep**: for workers now DOWN, request cancel of any
     in-flight supervisor on that worker (supervisor handles the remote
     kill + requeue).
  4. **Recover**: for DOWN→UP transitions, requeue failed/ tasks with
     the SSH-drop signature.
  5. **Admit**: for each worker with free slots, pick the
     highest-priority eligible queued task, claim it, and spawn a
     supervisor.
  6. **Preempt** (opt-in): request cancel on a low-priority supervisor
     to make room for a higher-priority task.

Single-writer-per-task invariant is preserved: the admission daemon owns
``queued/ ↔ running/`` (via ``queue.claim``), and each supervisor owns
``running/ → done/ | failed/ | queued/`` **for its own task only**.
"""

from __future__ import annotations

import asyncio
import logging
import signal
import subprocess
import time
import traceback as _traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import config as cfg
from . import failure_patterns
from . import hooks as hooks_mod
from . import notifications, priority, retry
from . import secrets as secrets_mod
from . import supervisor as supervisor_mod
from . import watchman
from .metrics_store import MetricsStore
from .models import Task, TaskState, WorkerHealth, WorkerStatus
from .queue import Queue
from .runner import probe_remote
from .ssh import build_terminate_command

logger = logging.getLogger("odysseus.daemon")

# At most one tick-error email per process per this many seconds.
_TICK_ERROR_EMAIL_COOLDOWN_S = 3600.0

_SSH_DROP_EXIT = retry.SSH_DROP_EXIT
_LOG_TAIL_BYTES = 8192
# How long preemption / orphan-kill paths give a task to exit cleanly after
# SIGTERM before escalating to SIGKILL. Kept small (single-digit seconds) to
# avoid blocking an admission tick for too long.
_TERMINATE_GRACE_S = 5.0


@dataclass
class _Running:
    """In-memory view of one live task, rebuilt each tick from sidecars.

    ``worker`` is the logical worker name from config (for
    ``self.worker_health[r.worker]`` lookups). ``ssh_host`` is what the
    supervisor uses to reach the box; stored here only for logging /
    stale-supervisor fallback SSH.

    ``started_monotonic`` is back-calculated from the sidecar's wall-clock
    ``started_at`` so preemption's min-runtime check stays honest across
    daemon restarts.
    """

    task: Task
    worker: str
    ssh_host: str
    supervisor_pid: int
    started_monotonic: float = 0.0


class Daemon:
    def __init__(self, config: cfg.Config, queue: Queue) -> None:
        self.cfg = config
        self.queue = queue
        self.running: dict[str, _Running] = {}
        self.workers_status: dict[str, WorkerStatus] = {}
        self.worker_health: dict[str, WorkerHealth] = {
            w.name: WorkerHealth.UP for w in config.workers
        }
        self.consecutive_fails: dict[str, int] = {w.name: 0 for w in config.workers}
        self._stop = False
        self._hup_requested = False
        # Notification bookkeeping (process-local, not persisted):
        #   _notified_campaigns — campaigns we've already emailed about this
        #     process lifetime, to avoid double-sends when two tasks in the
        #     same sweep finish in the same tick.
        #   _last_tick_error_notified_at — rate-limit spammy tick_error mails.
        self._notified_campaigns: set[str] = set()
        self._last_tick_error_notified_at: float = 0.0
        # Monotonic time of last archive sweep; 0 forces first-tick attempt.
        self._last_archive_sweep: float = 0.0
        # Monotonic time of last metrics-store prune; 0 forces first-tick.
        self._last_metrics_prune: float = 0.0
        # Monotonic time of last failure-pattern scan.
        self._last_failure_scan: float = 0.0
        # Thread pool for fire-and-forget project lifecycle hooks.
        self.hooks = hooks_mod.HookRunner(timeout_s=self.cfg.daemon.hook_timeout_s)
        # Edge-tracked for the disk-gate so we log once on close/open rather
        # than every tick.
        self._disk_gate_closed: bool = False
        # Workers currently throttled for thermal reasons — edge-tracked so
        # we log on transitions (engage/clear) rather than every 5 s tick.
        self._thermally_throttled: set[str] = set()
        # Monotonic time of the last active-thermal-relief eviction per worker.
        # Drives the per-worker cooldown so shedding one task has time to cool
        # the box before another is evicted (anti-thrash).
        self._last_thermal_evict_at: dict[str, float] = {}
        # Time-series metrics. Initialised lazily so a config with metrics
        # disabled doesn't open or create the SQLite file at all.
        self.metrics_store: MetricsStore | None = (
            MetricsStore(cfg.home_dir() / "metrics.sqlite") if self.cfg.metrics.enabled else None
        )

    # --- pause toggle ---

    @property
    def pause_flag(self) -> Path:
        return cfg.home_dir() / "PAUSED"

    def paused(self) -> bool:
        return self.pause_flag.exists()

    def pause(self) -> None:
        self.pause_flag.touch()

    def resume(self) -> None:
        self.pause_flag.unlink(missing_ok=True)

    # --- drain toggle ---

    @property
    def drain_flag(self) -> Path:
        return cfg.home_dir() / "DRAINING"

    def draining(self) -> bool:
        return self.drain_flag.exists()

    def drain(self) -> None:
        self.drain_flag.touch()

    def undrain(self) -> None:
        self.drain_flag.unlink(missing_ok=True)

    # --- per-worker pause toggle ---
    #
    # Mirrors the global PAUSED/DRAINING flag pattern at per-worker
    # granularity. Flag files survive daemon restart, don't need SIGHUP, and
    # don't pollute config.yaml.
    #
    # `<name>.PAUSED` — gate in _admit and _preempt skips this worker.
    # `<name>.EVICT`  — one-shot request: next tick, SIGTERM and requeue
    #                   every in-flight task on this worker. Flag is consumed
    #                   (unlinked) by the daemon after processing.

    def _workers_dir(self) -> Path:
        return cfg.home_dir() / "workers"

    def _worker_pause_flag(self, name: str) -> Path:
        return self._workers_dir() / f"{name}.PAUSED"

    def _worker_evict_flag(self, name: str) -> Path:
        return self._workers_dir() / f"{name}.EVICT"

    def worker_paused(self, name: str) -> bool:
        return self._worker_pause_flag(name).exists()

    def pause_worker(self, name: str) -> None:
        self._workers_dir().mkdir(parents=True, exist_ok=True)
        self._worker_pause_flag(name).touch()

    def resume_worker(self, name: str) -> None:
        self._worker_pause_flag(name).unlink(missing_ok=True)

    def request_evict_worker(self, name: str) -> None:
        """Touch the EVICT flag; daemon's next tick will requeue in-flight."""
        self._workers_dir().mkdir(parents=True, exist_ok=True)
        self._worker_evict_flag(name).touch()

    # --- lifecycle ---

    def stop(self) -> None:
        self._stop = True

    def _request_hup(self) -> None:
        self._hup_requested = True

    def tick(self) -> None:
        if self._hup_requested:
            self._hup_requested = False
            try:
                self.reload_config()
            except Exception as e:
                logger.error("reload_failed", extra={"error": str(e)})
        # Rebuild self.running from supervisor sidecars. Dead supervisors
        # trigger the stale-supervisor sweep (terminate remote + requeue).
        self._refresh_running()
        recovered = asyncio.run(self._probe())
        self._record_worker_samples()
        self._orphan_sweep()
        if recovered:
            self._recover_on_up(recovered)
        # Active thermal relief runs regardless of pause/drain — protecting the
        # hardware is independent of whether the queue is admitting new work.
        self._thermal_evict()
        self._process_evict_requests()
        if not self.paused() and not self.draining():
            self._admit()
            if self.cfg.daemon.preemption_enabled:
                self._preempt()
        if self.draining():
            self._maybe_drain_complete()
        self._maybe_archive()
        self._maybe_prune_metrics()
        self._maybe_scan_failure_patterns()

    def _refresh_running(self) -> None:
        """Rebuild ``self.running`` from supervisor sidecars on disk.

        Called at the start of every tick so the view is idempotent across
        daemon restarts — the authoritative signal that a task is live is
        "supervisor pidfile exists AND its PID is alive." Anything else is
        swept to the stale-supervisor handler, which terminates any surviving
        remote process and requeues the task as an ssh-drop equivalent.

        The in-memory dict is replaced wholesale each tick; admission's
        running-task accounting still works because it mutates a local copy
        within a single tick (see ``_admit``).
        """
        home = cfg.home_dir()
        previous = self.running
        new_running: dict[str, _Running] = {}
        stale_states: list[supervisor_mod.SupervisorState] = []
        for state in supervisor_mod.iter_states(home):
            task_path = self.queue.running / f"{state.task_id}.yaml"
            if not task_path.exists():
                # Supervisor already transitioned the task out (to done/
                # failed/queued); its cleanup_all() call may have raced.
                supervisor_mod.cleanup_all(home, state.task_id)
                continue
            if not supervisor_mod.pidfile_live(home, state.task_id):
                stale_states.append(state)
                continue
            try:
                task = Task.from_yaml_path(task_path)
            except Exception:
                continue
            try:
                started_dt = datetime.fromisoformat(state.started_at)
                elapsed = (datetime.now(timezone.utc) - started_dt).total_seconds()
                approx_monotonic = time.monotonic() - max(elapsed, 0.0)
            except Exception:
                approx_monotonic = time.monotonic()
            worker_name = next(
                (w.name for w in self.cfg.workers if w.ssh_host == state.worker),
                state.worker,
            )
            new_running[state.task_id] = _Running(
                task=task,
                worker=worker_name,
                ssh_host=state.worker,
                supervisor_pid=state.supervisor_pid,
                started_monotonic=approx_monotonic,
            )

        # Preserve daemon placeholders (supervisor_pid == 0) for tasks that
        # are still in running/ but whose supervisor hasn't written a state
        # sidecar yet. Without this the slot-accounting in ``_admit`` could
        # briefly over-admit during the 1-2 ticks between spawn and sidecar.
        for tid, prev in previous.items():
            if tid in new_running or prev.supervisor_pid != 0:
                continue
            if (self.queue.running / f"{tid}.yaml").exists():
                new_running[tid] = prev

        self.running = new_running

        for state in stale_states:
            self._handle_stale_supervisor(state)

    def _handle_stale_supervisor(self, state: supervisor_mod.SupervisorState) -> None:
        """Supervisor pidfile missing/dead but task YAML still in running/.

        The supervisor died (a Mac reboot kills every supervisor; a crash
        kills one), but its detached remote may well still be running on the
        worker. We probe the worker once and decide, rather than
        unconditionally killing:

        * ``running`` — the remote outlived us (the Mac-reboot case). Re-adopt
          it: spawn a fresh supervisor that re-attaches instead of relaunching,
          so no training is lost and no attempt is burned.
        * ``exited`` — the remote finished while we were down. Spawn an adopt
          supervisor too; it finalises from the real exit code on its first
          probe (no rerun).
        * ``probe_failed`` — worker unreachable / inconclusive. The remote may
          still be alive, so killing + requeuing risks a duplicate run that
          clobbers its checkpoint. Leave the task in running/ and re-probe next
          tick.
        * ``lost`` — no live PID and no exit file: genuinely gone. Best-effort
          terminate (a no-op) + requeue, the original behaviour.
        """
        home = cfg.home_dir()
        task_path = self.queue.running / f"{state.task_id}.yaml"
        if not task_path.exists():
            supervisor_mod.cleanup_all(home, state.task_id)
            return

        probe = probe_remote(
            state.worker,
            state.task_id,
            timeout_s=float(self.cfg.daemon.ssh_probe_timeout_s),
        )

        if probe.kind in ("running", "exited"):
            try:
                supervisor_mod.spawn_supervisor(state.task_id, adopt=True)
            except Exception:
                logger.exception(
                    "supervisor_readopt_spawn_failed", extra={"task_id": state.task_id}
                )
                self._stale_terminate_and_requeue(state)
                return
            # Keep the slot accounted for this tick; next tick's
            # _refresh_running replaces this with the new supervisor's state.
            self._register_running_placeholder(state, task_path)
            logger.info(
                "supervisor_readopted",
                extra={
                    "task_id": state.task_id,
                    "worker": state.worker,
                    "remote": probe.kind,
                },
            )
            return

        if probe.kind == "probe_failed":
            # Inconclusive: never kill on ambiguity. Re-probe next tick.
            self._register_running_placeholder(state, task_path)
            logger.warning(
                "supervisor_stale_probe_inconclusive",
                extra={"task_id": state.task_id, "worker": state.worker},
            )
            return

        # probe.kind == "lost"
        self._stale_terminate_and_requeue(state)

    def _worker_name_for(self, ssh_host: str) -> str:
        """Map an ssh-host string to its logical worker name (else the host)."""
        return next(
            (w.name for w in self.cfg.workers if w.ssh_host == ssh_host),
            ssh_host,
        )

    def _register_running_placeholder(
        self, state: supervisor_mod.SupervisorState, task_path: Path
    ) -> None:
        """Add a slot-accounting placeholder for a stale task we did not kill.

        Used by both the re-adopt and inconclusive-probe branches so this
        tick's ``_admit`` sees the slot as taken. ``supervisor_pid=0`` marks it
        a daemon placeholder (see ``_refresh_running``'s preservation logic).
        """
        try:
            task = Task.from_yaml_path(task_path)
        except Exception:
            return
        try:
            started_dt = datetime.fromisoformat(state.started_at)
            elapsed = (datetime.now(timezone.utc) - started_dt).total_seconds()
            approx_monotonic = time.monotonic() - max(elapsed, 0.0)
        except Exception:
            approx_monotonic = time.monotonic()
        self.running[state.task_id] = _Running(
            task=task,
            worker=self._worker_name_for(state.worker),
            ssh_host=state.worker,
            supervisor_pid=0,
            started_monotonic=approx_monotonic,
        )

    def _stale_terminate_and_requeue(self, state: supervisor_mod.SupervisorState) -> None:
        """Original stale-supervisor behaviour: best-effort SSH kill + requeue."""
        logger.warning(
            "supervisor_stale",
            extra={
                "task_id": state.task_id,
                "worker": state.worker,
                "remote_pid": state.remote_pid,
            },
        )
        argv = build_terminate_command(state.worker, state.task_id)
        try:
            subprocess.run(argv, capture_output=True, text=True, timeout=30)
        except Exception:
            pass
        supervisor_mod.cleanup_all(cfg.home_dir(), state.task_id)
        try:
            self._requeue_or_abandon(
                state.task_id,
                reason="supervisor lost",
                exit_code=None,
            )
        except Exception:
            logger.exception(
                "stale_supervisor_requeue_failed",
                extra={"task_id": state.task_id},
            )

    def _maybe_archive(self) -> None:
        """Rolling archive sweep, gated by cfg.daemon.archive_after_days."""
        days = self.cfg.daemon.archive_after_days
        if days <= 0:
            return
        interval = max(self.cfg.daemon.archive_sweep_interval_s, 60)
        now = time.monotonic()
        if self._last_archive_sweep and (now - self._last_archive_sweep) < interval:
            return
        self._last_archive_sweep = now
        try:
            counts = self.queue.archive_older_than(days)
        except Exception:
            logger.exception("archive_sweep_failed")
            return
        if counts["done"] or counts["failed"] or counts["logs"]:
            logger.info("archive_swept", extra=counts)

    def _record_worker_samples(self) -> None:
        """One row per worker per tick into ~/.odysseus/metrics.sqlite.

        The ``running_task_count`` column is the **post-probe** view of the
        running set, which is what supervisors will later use for fair-share
        power attribution.
        """
        if self.metrics_store is None:
            return
        ts = int(time.time())
        per_worker_count: dict[str, int] = {}
        for r in self.running.values():
            per_worker_count[r.worker] = per_worker_count.get(r.worker, 0) + 1
        for w in self.cfg.workers:
            status = self.workers_status.get(w.name)
            if status is None or not status.reachable:
                # Skip unreachable workers — recording all-NULL rows would
                # poison the worker history sparkline with gaps drawn as zero.
                continue
            try:
                self.metrics_store.record_worker_sample(ts, status, per_worker_count.get(w.name, 0))
            except Exception:
                logger.exception("metrics_sample_record_failed", extra={"worker": w.name})

    def _maybe_scan_failure_patterns(self) -> None:
        """Aggregate failed/ tasks and write alert files for active patterns.

        Cheap (one directory scan + a hash group-by) but throttled to avoid
        re-rendering on every tick when nothing changes. Default cadence:
        every 30s. Disabled when the threshold is set to 0.
        """
        if self.cfg.daemon.failure_pattern_threshold <= 0:
            return
        interval = max(int(self.cfg.daemon.failure_pattern_scan_interval_s), 5)
        now = time.monotonic()
        if self._last_failure_scan and (now - self._last_failure_scan) < interval:
            return
        self._last_failure_scan = now
        try:
            failed: list[Task] = []
            for p in self.queue.failed.glob("*.yaml"):
                try:
                    failed.append(Task.from_yaml_path(p))
                except Exception:
                    continue
            alerts = failure_patterns.detect(
                failed,
                threshold=self.cfg.daemon.failure_pattern_threshold,
                prefix_len=self.cfg.daemon.failure_pattern_prefix_len,
            )
            failure_patterns.write_alerts(cfg.home_dir(), alerts)
            if alerts:
                logger.info("failure_patterns_active", extra={"count": len(alerts)})
        except Exception:
            logger.exception("failure_pattern_scan_failed")

    def _maybe_prune_metrics(self) -> None:
        """Delete worker_samples older than retention_days, throttled."""
        if self.metrics_store is None:
            return
        interval = max(int(self.cfg.metrics.prune_interval_s), 60)
        now = time.monotonic()
        if self._last_metrics_prune and (now - self._last_metrics_prune) < interval:
            return
        self._last_metrics_prune = now
        cutoff = int(time.time()) - max(int(self.cfg.metrics.retention_days), 0) * 86400
        try:
            deleted = self.metrics_store.prune_older_than(cutoff)
        except Exception:
            logger.exception("metrics_prune_failed")
            return
        if deleted:
            logger.info("metrics_pruned", extra={"rows": deleted, "before_ts": cutoff})

    def reload_config(self) -> dict[str, object]:
        """Re-read ~/.odysseus/config.yaml and apply safe fields in-place.

        Returns a summary dict for tests/logging. Leaves ``self.running`` and
        in-flight subprocesses untouched. Fields that cannot be changed
        without a restart (ui_host/ui_port) are logged and skipped.
        """
        new_cfg = cfg.load_config()
        changes: list[str] = []
        skipped: list[str] = []

        old_d, new_d = self.cfg.daemon, new_cfg.daemon
        for field_name in (
            "poll_interval_s",
            "reconcile_stale_hours",
            "down_after_fails",
            "ssh_probe_timeout_s",
            "max_task_attempts",
            "hook_timeout_s",
            "min_disk_free_gb",
            # Preemption knobs — documented as hot-reloadable but previously
            # omitted here (required a restart despite the docs). Now applied.
            "preemption_enabled",
            "preemption_min_gap",
            "preemption_min_runtime_s",
            # Active thermal relief.
            "thermal_eviction_enabled",
            "thermal_eviction_margin_c",
            "thermal_eviction_min_runtime_s",
            "thermal_eviction_cooldown_s",
            # Smart hardware-blip retry classifier (read per-supervisor at
            # spawn, but keep the live daemon config coherent on reload).
            "max_transient_attempts",
            "transient_retry_delay_s",
            "hw_anomaly_lookback_s",
            "hw_anomaly_baseline_s",
        ):
            old_v = getattr(old_d, field_name)
            new_v = getattr(new_d, field_name)
            if old_v != new_v:
                setattr(old_d, field_name, new_v)
                changes.append(f"{field_name} {old_v}->{new_v}")
        if self.hooks.timeout_s != old_d.hook_timeout_s:
            self.hooks.timeout_s = old_d.hook_timeout_s
        for field_name in ("ui_host", "ui_port"):
            if getattr(old_d, field_name) != getattr(new_d, field_name):
                skipped.append(f"{field_name} (restart required)")

        if self.cfg.projects != new_cfg.projects:
            self.cfg.projects = new_cfg.projects
            changes.append("projects")

        # Notifications is a mutable section owned by the /settings UI, so it
        # hot-swaps as a whole unit rather than diff'ing fields.
        if self.cfg.notifications != new_cfg.notifications:
            self.cfg.notifications = new_cfg.notifications
            changes.append("notifications")

        old_workers = {w.name: w for w in self.cfg.workers}
        new_workers = {w.name: w for w in new_cfg.workers}
        added = [n for n in new_workers if n not in old_workers]
        removed_candidates = [n for n in old_workers if n not in new_workers]
        in_use = {r.worker for r in self.running.values()}
        removed: list[str] = []
        kept_in_use: list[str] = []
        for name in removed_candidates:
            if name in in_use:
                kept_in_use.append(name)
                skipped.append(f"worker-remove {name} (in use)")
            else:
                removed.append(name)
                self.worker_health.pop(name, None)
                self.consecutive_fails.pop(name, None)
        for name in added:
            self.worker_health[name] = WorkerHealth.UP
            self.consecutive_fails[name] = 0
        # Keep removed-in-use workers in self.cfg.workers so admission still
        # sees them until their tasks finish; all other fields swap to new.
        self.cfg.workers = list(new_cfg.workers) + [old_workers[n] for n in kept_in_use]
        if added:
            changes.append(f"workers+[{','.join(added)}]")
        if removed:
            changes.append(f"workers-[{','.join(removed)}]")

        summary = {"changes": changes, "skipped": skipped}
        if changes:
            logger.info("config_reloaded", extra={"changes": ",".join(changes)})
        if skipped:
            logger.info("config_reload_skipped", extra={"skipped": ",".join(skipped)})
        if not changes and not skipped:
            logger.info("config_reloaded_noop")
        return summary

    def run_forever(self) -> None:
        # Signal handlers can only be installed from the main thread. When the
        # daemon is started in a background thread (the common path — uvicorn
        # owns main), uvicorn already handles SIGTERM/SIGINT and shuts the
        # process down; the daemon exits with it.
        try:
            signal.signal(signal.SIGTERM, lambda *_: self.stop())
            signal.signal(signal.SIGINT, lambda *_: self.stop())
            if hasattr(signal, "SIGHUP"):
                signal.signal(signal.SIGHUP, lambda *_: self._request_hup())
        except ValueError:
            pass
        # Rebuild self.running from supervisor sidecars BEFORE reconcile —
        # the stale-claim sweep must skip tasks whose supervisors are still
        # live on disk. Dead supervisors trigger _handle_stale_supervisor
        # inside _refresh_running, which terminates any surviving remote
        # and requeues with an ssh-drop tag.
        self._refresh_running()
        live_ids = set(self.running.keys())
        moved = self.queue.reconcile(
            stale_after_s=self.cfg.daemon.reconcile_stale_hours * 3600,
            skip=live_ids,
        )
        if moved:
            logger.info("reconciled_stale", extra={"count": len(moved)})
        while not self._stop:
            try:
                self.tick()
            except Exception:
                logger.exception("tick_error")
                self._maybe_notify_tick_error()
            time.sleep(self.cfg.daemon.poll_interval_s)
        logger.info("stopping", extra={"note": "leaving running tasks attached"})

    # --- steps ---

    def _read_log_tail(self, task_id: str) -> str:
        path = self.queue.log_path(task_id)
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

    def _append_retry_banner(
        self, task_id: str, attempt: int, worker: str | None, reason: str
    ) -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        banner = f"\n=== attempt {attempt} on {worker or '?'} at {now}: {reason} ===\n"
        try:
            with self.queue.log_path(task_id).open("a", encoding="utf-8") as f:
                f.write(banner)
        except OSError:
            pass

    async def _probe(self) -> set[str]:
        """Poll workers, update health state, return the set of DOWN->UP names."""
        self.workers_status = await watchman.poll_all(
            self.cfg.workers, ssh_probe_timeout_s=self.cfg.daemon.ssh_probe_timeout_s
        )
        recovered: set[str] = set()
        threshold = self.cfg.daemon.down_after_fails
        for w in self.cfg.workers:
            status = self.workers_status.get(w.name, WorkerStatus.unreachable(w.name))
            prev = self.worker_health.get(w.name, WorkerHealth.UP)
            if status.reachable:
                self.consecutive_fails[w.name] = 0
                if prev == WorkerHealth.DOWN:
                    self.worker_health[w.name] = WorkerHealth.UP
                    recovered.add(w.name)
                    logger.info("worker_up", extra={"worker": w.name})
            else:
                self.consecutive_fails[w.name] = self.consecutive_fails.get(w.name, 0) + 1
                if prev == WorkerHealth.UP and self.consecutive_fails[w.name] >= threshold:
                    self.worker_health[w.name] = WorkerHealth.DOWN
                    logger.warning(
                        "worker_down",
                        extra={
                            "worker": w.name,
                            "failed_probes": self.consecutive_fails[w.name],
                        },
                    )
                    notifications.dispatch(
                        "worker_down",
                        {
                            "worker": w.name,
                            "failed_probes": self.consecutive_fails[w.name],
                        },
                        self.cfg.notifications,
                    )
        return recovered

    def _orphan_sweep(self) -> None:
        """Request cancel of every supervisor whose worker is now DOWN.

        The daemon fires-and-forgets: the supervisor sees ``.cancel`` on
        its next poll, attempts a best-effort remote kill, classifies the
        exit as cancelled → transient, and calls ``queue.requeue`` itself.
        Supervisor exit removes the pidfile; the following tick's
        ``_refresh_running`` drops the _Running entry.
        """
        home = cfg.home_dir()
        requested: list[str] = []
        for tid, r in list(self.running.items()):
            if self.worker_health.get(r.worker) != WorkerHealth.DOWN:
                continue
            supervisor_mod.request_cancel(home, tid)
            requested.append(tid)
        if requested:
            logger.warning(
                "tasks_orphan_cancel_requested",
                extra={
                    "count": len(requested),
                    "task_ids": ",".join(requested),
                },
            )

    def _recover_on_up(self, recovered: set[str]) -> None:
        """On DOWN->UP, requeue failed/ tasks that match the SSH-drop signature."""
        for worker_name in recovered:
            count = 0
            for p in self.queue.failed.glob("*.yaml"):
                try:
                    t = Task.from_yaml_path(p)
                except Exception:
                    continue
                if t.worker != worker_name:
                    continue
                if t.exit_code not in (None, _SSH_DROP_EXIT):
                    continue
                if t.attempts >= self.cfg.max_attempts_for(t):
                    continue
                if t.failure_reason:
                    # Already abandoned with a reason — don't touch.
                    continue
                self._requeue_or_abandon(
                    t.id,
                    reason=f"recovered on {worker_name} up",
                    exit_code=t.exit_code,
                )
                count += 1
            if count:
                logger.info(
                    "tasks_recovered",
                    extra={"count": count, "worker": worker_name},
                )

    def _requeue_or_abandon(
        self,
        task_id: str,
        reason: str,
        exit_code: int | None = None,
    ) -> None:
        """Requeue with exponential backoff unless attempts have hit the cap."""
        # Peek at the task to decide without moving it first.
        src = self.queue._find_anywhere(task_id)  # noqa: SLF001 - internal lookup
        if src is None:
            return
        task = Task.from_yaml_path(src)
        max_attempts = self.cfg.max_attempts_for(task)
        attempt_number = task.attempts + 1
        if attempt_number >= max_attempts:
            self.queue.abandon(
                task_id,
                reason=f"{reason} (attempts={attempt_number} >= {max_attempts})",
                failure_class=retry.CLASS_TRANSIENT_SSH,
            )
            logger.warning(
                "task_abandoned",
                extra={"task_id": task_id, "reason": reason, "attempts": attempt_number},
            )
            notifications.dispatch(
                "task_abandoned",
                {
                    "task_id": task_id,
                    "project": task.project,
                    "reason": reason,
                    "attempts": attempt_number,
                },
                self.cfg.notifications,
            )
            self._fire_hook("on_failure", task, exit_code=exit_code)
            self._maybe_notify_campaign_completion(task_id)
            return
        delay = retry.compute_backoff(task.attempts, self.cfg.daemon.retry)
        next_at = retry.next_retry_iso(delay)
        self._append_retry_banner(task_id, attempt_number, task.worker, reason)
        self.queue.requeue(
            task_id,
            next_retry_at=next_at,
            last_error=reason,
            failure_class=retry.CLASS_TRANSIENT_SSH,
        )
        logger.info(
            "task_requeued",
            extra={
                "task_id": task_id,
                "reason": reason,
                "attempt": attempt_number,
                "max_attempts": max_attempts,
                "retry_in_s": int(delay),
            },
        )

    # --- notification helpers ---

    def _maybe_notify_campaign_completion(self, task_id: str) -> None:
        """If the task's campaign now has zero queued+running tasks, notify.

        Uses ``Task.campaign`` (which falls back to the ``_seed_NNNN`` suffix)
        rather than the raw ``campaign_id`` field, so seed-sweep tasks without
        an explicit ``--campaign`` flag still group correctly.

        Guarded by ``_notified_campaigns`` so two tasks finishing in the same
        tick don't produce two emails.
        """
        try:
            src = self.queue._find_anywhere(task_id)  # noqa: SLF001
            if src is None:
                return
            finished_task = Task.from_yaml_path(src)
            campaign = finished_task.campaign
            if not campaign:
                return
            if campaign in self._notified_campaigns:
                return
            by_state = self._collect_campaign(campaign)
            if by_state[TaskState.QUEUED] or by_state[TaskState.RUNNING]:
                return
            done_tasks = by_state[TaskState.DONE]
            failed_tasks = by_state[TaskState.FAILED]
            if not done_tasks and not failed_tasks:
                return
            all_tasks = done_tasks + failed_tasks
            project = all_tasks[0].project
            duration_s = _campaign_duration_seconds(all_tasks)
            self._notified_campaigns.add(campaign)
            notifications.dispatch(
                "campaign_completed",
                {
                    "campaign_id": campaign,
                    "project": project,
                    "done": len(done_tasks),
                    "failed": len(failed_tasks),
                    "duration_s": duration_s,
                },
                self.cfg.notifications,
            )
        except Exception:
            logger.exception("campaign_completion_check_failed")

    def _collect_campaign(self, campaign: str) -> dict[TaskState, list[Task]]:
        """Group all tasks in a campaign by state, using ``Task.campaign``.

        Unlike ``queue.list_by_campaign`` (which matches the raw
        ``campaign_id`` field), this also catches seed-sweep tasks whose
        campaign is derived from the ``_seed_NNNN`` id suffix.
        """
        out: dict[TaskState, list[Task]] = {s: [] for s in TaskState}
        dirs = (
            (TaskState.QUEUED, self.queue.queued),
            (TaskState.RUNNING, self.queue.running),
            (TaskState.DONE, self.queue.done),
            (TaskState.FAILED, self.queue.failed),
        )
        for state, d in dirs:
            for p in d.glob("*.yaml"):
                try:
                    t = Task.from_yaml_path(p)
                except Exception:
                    continue
                if t.campaign == campaign:
                    out[state].append(t)
        return out

    def _maybe_drain_complete(self) -> None:
        """When draining and the queue is fully idle, clear the flag + notify.

        Idempotent — safe to call every tick while draining. Uses the same
        ``notifications`` pathway as ``campaign_completed`` but under the
        ``drain_completed`` event key.
        """
        stats = self.queue.stats()
        if stats.queued or stats.running or self.running:
            return
        try:
            self.undrain()
        except OSError as e:
            logger.warning("drain_flag_clear_failed", extra={"error": str(e)})
        logger.info("drain_completed", extra={"done": stats.done, "failed": stats.failed})
        notifications.dispatch(
            "drain_completed",
            {"done": stats.done, "failed": stats.failed},
            self.cfg.notifications,
        )

    def _maybe_notify_tick_error(self) -> None:
        """Rate-limited daemon_error email. At most one per cooldown window."""
        now = time.monotonic()
        if now - self._last_tick_error_notified_at < _TICK_ERROR_EMAIL_COOLDOWN_S:
            return
        self._last_tick_error_notified_at = now
        notifications.dispatch(
            "daemon_error",
            {"traceback": _traceback.format_exc()},
            self.cfg.notifications,
        )

    def _disk_gate_open(self) -> bool:
        """Return True when disk free-space is at or above the configured gate.

        Logs exactly once on the closed/open transition so a sustained
        shortage doesn't fill the log file.
        """
        import shutil

        threshold_gb = self.cfg.daemon.min_disk_free_gb
        if threshold_gb <= 0:
            if self._disk_gate_closed:
                self._disk_gate_closed = False
            return True
        try:
            usage = shutil.disk_usage(cfg.home_dir())
        except OSError as e:
            # If we can't even stat the volume, play it safe and close the
            # gate once so the operator sees it, then fail open next tick.
            if not self._disk_gate_closed:
                logger.warning("admission_disk_stat_failed", extra={"error": str(e)})
                self._disk_gate_closed = True
            return False
        free_gb = usage.free / (1024**3)
        if free_gb < threshold_gb:
            if not self._disk_gate_closed:
                logger.warning(
                    "admission_disk_gate_closed",
                    extra={
                        "free_gb": round(free_gb, 2),
                        "threshold_gb": threshold_gb,
                    },
                )
                self._disk_gate_closed = True
            return False
        if self._disk_gate_closed:
            logger.info(
                "admission_disk_gate_open",
                extra={
                    "free_gb": round(free_gb, 2),
                    "threshold_gb": threshold_gb,
                },
            )
            self._disk_gate_closed = False
        return True

    def _update_thermal_throttle_state(
        self, worker_cfg: cfg.WorkerConfig, status: WorkerStatus
    ) -> None:
        """Edge-log thermal throttle engage/clear transitions per worker.

        Called on every admission check: if the worker's temps are now at/over
        its ceiling and we hadn't already flagged it, emit a single info log.
        When it later cools, emit a matching clear. This keeps the hot-loop
        log quiet (no per-tick spam) while still surfacing the throttle in
        ``~/.odysseus/logs/``.
        """
        reason = _thermal_throttle_reason(status, worker_cfg)
        if reason is not None:
            if worker_cfg.name not in self._thermally_throttled:
                self._thermally_throttled.add(worker_cfg.name)
                logger.info(
                    "dispatch_throttled",
                    extra={
                        "worker": worker_cfg.name,
                        "reason": reason,
                        "cpu_temp": status.cpu_temp,
                        "gpu_temp": status.gpu_temp,
                    },
                )
        elif worker_cfg.name in self._thermally_throttled:
            self._thermally_throttled.discard(worker_cfg.name)
            logger.info(
                "dispatch_throttle_cleared",
                extra={
                    "worker": worker_cfg.name,
                    "cpu_temp": status.cpu_temp,
                    "gpu_temp": status.gpu_temp,
                    "max_cpu_temp_c": worker_cfg.max_cpu_temp_c,
                    "max_gpu_temp_c": worker_cfg.max_gpu_temp_c,
                },
            )

    def _admit(self) -> None:
        if not self._disk_gate_open():
            return
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        queued = self.queue.list_queued_eligible(now_iso)
        if not queued:
            return
        running_by_worker: dict[str, list[Task]] = {}
        for r in self.running.values():
            running_by_worker.setdefault(r.worker, []).append(r.task)

        running_tasks_all = [r.task for r in self.running.values()]
        queued = _rate_limit_filter(queued, running_tasks_all, self.cfg.projects)
        if not queued:
            return

        # Pass 1: admit only tasks that prefer this worker (soft affinity).
        # Pass 2: admit any remaining eligible tasks. Two-pass ordering is
        # what makes `--prefer-worker` actually pin: a task preferring
        # worker-0 will sit queued while worker-1 has free slots, until
        # worker-0 frees up. `_eligible` itself is unchanged — prefer is a
        # soft preference, never a gate.
        for prefer_only in (True, False):
            for w in self.cfg.workers:
                if self.worker_health.get(w.name) != WorkerHealth.UP:
                    continue
                if self.worker_paused(w.name):
                    continue
                status = self.workers_status.get(w.name, WorkerStatus.unreachable(w.name))
                if not should_admit(status, w, min_gpu_free_mb=self.cfg.daemon.min_gpu_free_mb):
                    self._update_thermal_throttle_state(w, status)
                    continue
                self._update_thermal_throttle_state(w, status)
                slots = w.max_per_worker - len(running_by_worker.get(w.name, []))
                worker_tags = set(getattr(w, "tags", None) or [])
                running_tasks = list(running_tasks_all)
                while slots > 0:
                    task = priority.select_next(
                        queued,
                        running_tasks,
                        status,
                        slots,
                        worker_tags=worker_tags,
                        fairness=self.cfg.daemon.fairness,
                        priority_decay_per_hour=self.cfg.daemon.priority_decay_per_hour,
                        prefer_only=prefer_only,
                    )
                    if task is None:
                        break
                    self._start(task, w.ssh_host, w.name)
                    # Count the just-admitted task into load so subsequent loops in
                    # this tick see it (matters for weighted_rr fairness and for
                    # the rate-limit filter below).
                    running_by_worker.setdefault(w.name, []).append(task)
                    running_tasks.append(task)
                    running_tasks_all.append(task)
                    queued = [t for t in queued if t.id != task.id]
                    queued = _rate_limit_filter(queued, running_tasks_all, self.cfg.projects)
                    slots -= 1

    def _preempt(self) -> None:
        """Opt-in preemption: bump one low-priority running task per tick.

        Scans queued-eligible tasks in effective-priority order; for each,
        looks for a running task whose priority is at least ``min_gap`` below
        the candidate's effective priority, running on a worker that is also
        eligible for the candidate, and that has been running for at least
        ``min_runtime_s`` seconds. Terminates the victim and requeues it so
        the next tick can admit the higher-priority task on the freed slot.

        At most one preemption per tick. Default off — see
        ``DaemonConfig.preemption_enabled``.
        """
        if not self.running:
            return
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        queued = self.queue.list_queued_eligible(now_iso)
        if not queued:
            return
        gap = self.cfg.daemon.preemption_min_gap
        min_runtime_s = self.cfg.daemon.preemption_min_runtime_s
        decay = self.cfg.daemon.priority_decay_per_hour
        # Snapshot worker eligibility (status + tags) by name.
        worker_eligibility: dict[str, tuple[WorkerStatus, set[str]]] = {}
        for w in self.cfg.workers:
            if self.worker_health.get(w.name) != WorkerHealth.UP:
                continue
            if self.worker_paused(w.name):
                continue
            status = self.workers_status.get(w.name, WorkerStatus.unreachable(w.name))
            if not should_admit(status, w, min_gpu_free_mb=self.cfg.daemon.min_gpu_free_mb):
                continue
            worker_eligibility[w.name] = (status, set(getattr(w, "tags", None) or []))
        if not worker_eligibility:
            return
        running_triples = [(r.task, r.worker, r.started_monotonic) for r in self.running.values()]
        # Re-order queued by effective priority so highest wins.
        queued_sorted = sorted(
            queued,
            key=lambda t: -priority.effective_priority(t, decay_per_hour=decay),
        )
        for candidate in queued_sorted:
            victim = priority.find_preemption_candidate(
                candidate,
                running_triples,
                worker_eligibility=worker_eligibility,
                gap=gap,
                min_runtime_s=min_runtime_s,
                decay_per_hour=decay,
            )
            if victim is None:
                continue
            victim_task, _victim_worker = victim
            self._terminate_and_requeue(victim_task.id, reason=f"preempted by {candidate.id}")
            logger.warning(
                "task_preempted",
                extra={
                    "victim": victim_task.id,
                    "candidate": candidate.id,
                    "gap": gap,
                },
            )
            return  # one per tick

    def _process_evict_requests(self) -> None:
        """Consume per-worker `<name>.EVICT` flags and requeue in-flight tasks.

        Called once per tick before `_admit`. Reusing `_terminate_and_requeue`
        keeps the single-writer invariant intact: only the daemon ever drops
        entries from `self.running`.
        """
        workers_dir = self._workers_dir()
        if not workers_dir.exists():
            return
        for path in sorted(workers_dir.glob("*.EVICT")):
            name = path.stem
            victims = [tid for tid, r in self.running.items() if r.worker == name]
            for tid in victims:
                self._terminate_and_requeue(tid, reason=f"evicted from {name}")
            if victims:
                logger.warning(
                    "worker_evicted",
                    extra={"worker": name, "victims": victims},
                )
            try:
                path.unlink(missing_ok=True)
            except OSError as e:
                logger.warning(
                    "evict_flag_unlink_failed",
                    extra={"worker": name, "error": str(e)},
                )

    def _thermal_evict(self) -> None:
        """Active thermal relief: shed one running task per overheating worker.

        Where ``_process_evict_requests`` handles the manual ``<name>.EVICT``
        flag, this is the temperature-driven analogue. When a worker's live
        CPU or GPU temp exceeds its per-worker ceiling **plus**
        ``thermal_eviction_margin_c`` — i.e. it keeps climbing even though the
        admission gate already stopped feeding it new work — we SIGTERM and
        requeue one in-flight task via the shared ``_terminate_and_requeue``
        primitive, then back off on that worker for ``cooldown_s`` so the shed
        load has time to actually cool the box before another is considered.

        One victim per worker per tick; two hot workers may both shed in the
        same tick. Runs every tick regardless of pause/drain — protecting the
        hardware is independent of whether the queue is admitting work.
        """
        dcfg = self.cfg.daemon
        if not dcfg.thermal_eviction_enabled:
            return
        now = time.monotonic()
        for w in self.cfg.workers:
            status = self.workers_status.get(w.name)
            if status is None or not status.reachable:
                continue
            reason = _thermal_evict_reason(status, w, dcfg.thermal_eviction_margin_c)
            if reason is None:
                continue
            last = self._last_thermal_evict_at.get(w.name)
            if last is not None and (now - last) < dcfg.thermal_eviction_cooldown_s:
                continue
            victim = self._pick_thermal_victim(w.name, now)
            if victim is None:
                continue
            self._terminate_and_requeue(victim.task.id, reason=f"thermal eviction: {reason}")
            self._last_thermal_evict_at[w.name] = now
            logger.warning(
                "thermal_evicted",
                extra={
                    "worker": w.name,
                    "task_id": victim.task.id,
                    "reason": reason,
                    "cpu_temp": status.cpu_temp,
                    "gpu_temp": status.gpu_temp,
                },
            )
            notifications.dispatch(
                "thermal_eviction",
                {
                    "task_id": victim.task.id,
                    "project": victim.task.project,
                    "worker": w.name,
                    "reason": reason,
                    "cpu_temp": status.cpu_temp,
                    "gpu_temp": status.gpu_temp,
                },
                self.cfg.notifications,
            )

    def _pick_thermal_victim(self, worker_name: str, now: float) -> _Running | None:
        """Choose which running task on ``worker_name`` to shed for thermal relief.

        Policy: least-progress / newest first — evict the most-recently-started
        eligible task so the least training time is lost. Tasks running for
        less than ``thermal_eviction_min_runtime_s`` are immune (anti-thrash +
        a grace window so a task that just started has a chance to checkpoint).

        This selector is the one real policy knob of active relief; swap the
        ``key`` to change the order — e.g. lowest-priority-first would be
        ``min(victims, key=lambda r: (r.task.priority, -r.started_monotonic))``.
        """
        min_runtime = self.cfg.daemon.thermal_eviction_min_runtime_s
        victims = [
            r
            for r in self.running.values()
            if r.worker == worker_name and (now - r.started_monotonic) >= min_runtime
        ]
        if not victims:
            return None
        # Newest start = largest started_monotonic = least progress invested.
        return max(victims, key=lambda r: r.started_monotonic)

    def _terminate_and_requeue(self, task_id: str, *, reason: str) -> None:
        """Request cancel of a running task's supervisor and update last_error.

        Non-blocking: the supervisor observes the cancel file on its next
        poll (~5 s), kills the remote, and handles its own queue-state
        transition (requeue with ``last_error = reason``). We overwrite
        last_error here so the UI reflects the preemption reason even if
        the supervisor's own update arrives seconds later.
        """
        r = self.running.get(task_id)
        if r is None:
            return
        supervisor_mod.request_cancel(cfg.home_dir(), task_id)
        # Best-effort note on the running YAML so the dashboard shows
        # "preempted by …" before the supervisor's requeue lands.
        try:
            self.queue.update_task(task_id, last_error=reason)
        except Exception:
            pass
        # Drop the in-memory entry immediately so the current tick's
        # admission loop sees the slot as free. If the supervisor hasn't
        # exited yet, next tick's ``_refresh_running`` will re-add it
        # until the cancel actually takes effect.
        self.running.pop(task_id, None)

    def _start(self, task: Task, ssh_host: str, worker_name: str) -> None:
        """Claim ``task`` on ``ssh_host`` and spawn its supervisor.

        The supervisor is responsible for secret resolution (again —
        defence in depth), remote launch, tail pipeline, monitor loop,
        and finalisation. This method only has to: (1) abandon early if
        secrets are missing on the daemon side too, so we don't spawn a
        supervisor that immediately discovers the same problem; (2) claim
        the task atomically; (3) spawn the supervisor detached.

        The ``on_start`` hook is fired by the supervisor after it
        successfully launches the remote — not here, so a supervisor
        that fails to launch doesn't leave a spurious on_start in its
        wake.
        """
        try:
            secrets_mod.substitute(task.command)
        except secrets_mod.MissingSecretError as e:
            logger.error(
                "task_secret_unresolved",
                extra={"task_id": task.id, "names": e.names},
            )
            try:
                self.queue.abandon(task.id, reason=f"unresolved secret: {e.names}")
            except FileNotFoundError:
                pass
            return
        claimed = self.queue.claim(task.id, ssh_host)
        try:
            supervisor_mod.spawn_supervisor(task.id)
        except Exception as e:
            logger.exception(
                "supervisor_spawn_failed",
                extra={"task_id": task.id, "error": str(e)},
            )
            # The task is claimed but no supervisor will pick it up. Best
            # to requeue immediately so another worker/admission cycle
            # can try again.
            self._requeue_or_abandon(
                task.id,
                reason=f"supervisor spawn failed: {e}",
                exit_code=None,
            )
            return

        # Add to in-memory view immediately so this tick's admission loop
        # sees the slot as taken. Next tick's _refresh_running will replace
        # this entry with the authoritative version from the sidecar (once
        # the supervisor has written it).
        self.running[task.id] = _Running(
            task=claimed,
            worker=worker_name,
            ssh_host=ssh_host,
            # Placeholder: will be overwritten by _refresh_running once the
            # supervisor's .state sidecar lands. Using 0 here works because
            # pidfile_live() returns False for pid 0, so _refresh_running's
            # stale-sweep won't mistakenly kick in before the supervisor
            # has had a chance to write its own pidfile.
            supervisor_pid=0,
            started_monotonic=time.monotonic(),
        )
        logger.info(
            "task_started",
            extra={
                "task_id": task.id,
                "worker": worker_name,
                "ssh_host": ssh_host,
                "attempt": claimed.attempts + 1,
            },
        )

    def _fire_hook(
        self,
        event: hooks_mod.HookEvent,
        task: Task,
        *,
        exit_code: int | None = None,
    ) -> None:
        project_cfg = self.cfg.project(task.project)
        if not project_cfg:
            return
        try:
            self.hooks.fire(
                event,
                task,
                project_cfg,
                exit_code=exit_code,
                log_path=str(self.queue.log_path(task.id)),
            )
        except Exception:
            logger.exception("hook_dispatch_failed", extra={"task_id": task.id})


def _campaign_duration_seconds(tasks: list[Task]) -> float | None:
    """Elapsed seconds from the earliest created_at to the latest finished_at.

    Returns None if we can't parse enough timestamps to form an interval.
    """
    starts: list[datetime] = []
    ends: list[datetime] = []
    for t in tasks:
        if t.created_at:
            try:
                starts.append(datetime.fromisoformat(t.created_at))
            except ValueError:
                pass
        if t.finished_at:
            try:
                ends.append(datetime.fromisoformat(t.finished_at))
            except ValueError:
                pass
    if not starts or not ends:
        return None
    return max((max(ends) - min(starts)).total_seconds(), 0.0)


def _rate_limit_filter(
    queued: list[Task],
    running: list[Task],
    projects: dict,
) -> list[Task]:
    """Drop queued tasks whose project or campaign cap would be exceeded.

    Two knobs, both read from the untyped per-project config dict:
      * ``max_concurrent``                — cap for the whole project.
      * ``max_concurrent_per_campaign``   — cap applied separately to each
        campaign inside that project.

    Tasks with no matching project config, or with the caps absent, are
    always retained. The function is pure so callers can refresh it after
    each admission without worrying about side-effects.
    """
    if not projects:
        return queued
    project_running: dict[str, int] = {}
    campaign_running: dict[tuple[str, str], int] = {}
    for t in running:
        project_running[t.project] = project_running.get(t.project, 0) + 1
        camp = t.campaign
        if camp:
            key = (t.project, camp)
            campaign_running[key] = campaign_running.get(key, 0) + 1
    out: list[Task] = []
    for t in queued:
        pcfg = projects.get(t.project) or {}
        project_cap = pcfg.get("max_concurrent")
        campaign_cap = pcfg.get("max_concurrent_per_campaign")
        if isinstance(project_cap, int) and project_cap >= 0:
            if project_running.get(t.project, 0) >= project_cap:
                continue
        if isinstance(campaign_cap, int) and campaign_cap >= 0 and t.campaign:
            if campaign_running.get((t.project, t.campaign), 0) >= campaign_cap:
                continue
        out.append(t)
    return out


def _thermal_throttle_reason(worker: WorkerStatus, worker_cfg: cfg.WorkerConfig) -> str | None:
    """Return a human-readable reason if *worker* is at/over its thermal ceiling.

    Missing temperature metrics (``None``) fail open — a watchman hiccup should
    not freeze admission.
    """
    if worker.gpu_temp is not None and worker.gpu_temp >= worker_cfg.max_gpu_temp_c:
        return (
            f"gpu_temp {worker.gpu_temp:.0f}°C >= max_gpu_temp_c "
            f"{worker_cfg.max_gpu_temp_c:.0f}°C"
        )
    if worker.cpu_temp is not None and worker.cpu_temp >= worker_cfg.max_cpu_temp_c:
        return (
            f"cpu_temp {worker.cpu_temp:.0f}°C >= max_cpu_temp_c "
            f"{worker_cfg.max_cpu_temp_c:.0f}°C"
        )
    return None


def _thermal_evict_reason(
    worker: WorkerStatus, worker_cfg: cfg.WorkerConfig, margin_c: float
) -> str | None:
    """Return a reason if *worker* is at/over its thermal ceiling **plus margin**.

    This is the active-relief threshold: a strict second stage above the
    admission ceiling checked by :func:`_thermal_throttle_reason`. A worker
    only reaches it by continuing to climb after admission was already
    blocked, so crossing it justifies shedding running load. Missing
    temperature metrics (``None``) fail open, same as admission.
    """
    gpu_ceiling = worker_cfg.max_gpu_temp_c + margin_c
    if worker.gpu_temp is not None and worker.gpu_temp >= gpu_ceiling:
        return f"gpu_temp {worker.gpu_temp:.0f}°C >= {gpu_ceiling:.0f}°C (ceiling+margin)"
    cpu_ceiling = worker_cfg.max_cpu_temp_c + margin_c
    if worker.cpu_temp is not None and worker.cpu_temp >= cpu_ceiling:
        return f"cpu_temp {worker.cpu_temp:.0f}°C >= {cpu_ceiling:.0f}°C (ceiling+margin)"
    return None


def should_admit(
    worker: WorkerStatus,
    worker_cfg: cfg.WorkerConfig,
    *,
    min_gpu_free_mb: int = 0,
) -> bool:
    """Hard gate: reject only clearly-unsafe states.

    Checks:
      - reachability (unreachable is also handled upstream via worker_health;
        this is a metric-level safety check).
      - per-worker thermal ceilings (``max_cpu_temp_c`` / ``max_gpu_temp_c``).
        When either live temp is at/above its ceiling the worker is skipped
        for the tick, letting in-flight tasks drain and cool the box.
      - If ``min_gpu_free_mb > 0`` and we have both used+total VRAM metrics,
        skip when the free margin is below the threshold. Missing metrics
        fail open — a watchman hiccup should not freeze admission.
    """
    if not worker.reachable:
        return False
    if _thermal_throttle_reason(worker, worker_cfg) is not None:
        return False
    if min_gpu_free_mb > 0 and _gpu_free_mb(worker) is not None:
        free = _gpu_free_mb(worker)
        assert free is not None  # type narrowing for mypy
        if free < min_gpu_free_mb:
            return False
    return True


def _gpu_free_mb(worker: WorkerStatus) -> int | None:
    if worker.gpu_mem_total_mb is None or worker.gpu_mem_used_mb is None:
        return None
    return max(int(worker.gpu_mem_total_mb) - int(worker.gpu_mem_used_mb), 0)
