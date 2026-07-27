"""SQLite-backed time-series store for worker samples + per-task totals.

Two tables, both keyed for fast scans by worker and time window:

* ``worker_samples`` — one row per worker per daemon tick. Holds the
  instantaneous metrics from Watchman plus the count of running tasks on
  the worker at that moment, which is what enables fair per-task power
  attribution downstream.
* ``task_resource_totals`` — one row per finished task, written by the
  supervisor at finalize time. Aggregates the worker samples that fell
  within ``[claimed_at, finished_at)``.

Concurrency model: WAL mode. The daemon's tick is the sole writer for
``worker_samples`` and each supervisor is the sole writer for its own row
in ``task_resource_totals``. The web UI opens read-only connections.
``check_same_thread=False`` is enabled because uvicorn's worker threads
share a process with the daemon (when started via ``odysseus daemon``);
all callers that share an instance still funnel through Python's GIL for
each method call, which is enough given the write rate (~2 rows / 5 s).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .models import WorkerStatus

_SCHEMA = """
CREATE TABLE IF NOT EXISTS worker_samples (
    ts_unix             INTEGER NOT NULL,
    worker              TEXT NOT NULL,
    cpu_util            REAL,
    cpu_temp_c          REAL,
    cpu_power_w         REAL,
    gpu_util            REAL,
    gpu_temp_c          REAL,
    gpu_power_w         REAL,
    gpu_mem_used_mb     INTEGER,
    gpu_mem_total_mb    INTEGER,
    ram_used_pct        REAL,
    running_task_count  INTEGER NOT NULL,
    PRIMARY KEY (ts_unix, worker)
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS idx_samples_worker_ts
    ON worker_samples(worker, ts_unix);

CREATE TABLE IF NOT EXISTS task_resource_totals (
    task_id          TEXT PRIMARY KEY,
    cpu_seconds      REAL NOT NULL DEFAULT 0,
    gpu_seconds      REAL NOT NULL DEFAULT 0,
    cpu_wh           REAL NOT NULL DEFAULT 0,
    gpu_wh           REAL NOT NULL DEFAULT 0,
    peak_gpu_temp_c  REAL,
    peak_gpu_util    REAL,
    sample_count     INTEGER NOT NULL DEFAULT 0
);
"""


@dataclass
class WorkerSample:
    ts_unix: int
    worker: str
    cpu_util: float | None
    cpu_temp_c: float | None
    cpu_power_w: float | None
    gpu_util: float | None
    gpu_temp_c: float | None
    gpu_power_w: float | None
    gpu_mem_used_mb: int | None
    gpu_mem_total_mb: int | None
    ram_used_pct: float | None
    running_task_count: int


@dataclass
class TaskResourceTotals:
    cpu_seconds: float = 0.0
    gpu_seconds: float = 0.0
    cpu_wh: float = 0.0
    gpu_wh: float = 0.0
    peak_gpu_temp_c: float | None = None
    peak_gpu_util: float | None = None
    sample_count: int = 0


class MetricsStore:
    """Thin sync wrapper. One instance == one connection."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            isolation_level=None,  # autocommit; we manage transactions explicitly
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        try:
            self._conn.close()
        except sqlite3.Error:
            pass

    # --- writes ---

    def record_worker_sample(
        self, ts_unix: int, status: WorkerStatus, running_task_count: int
    ) -> None:
        """Insert (or replace) one sample. Idempotent on (ts_unix, worker)."""
        self._conn.execute(
            """
            INSERT OR REPLACE INTO worker_samples (
                ts_unix, worker,
                cpu_util, cpu_temp_c, cpu_power_w,
                gpu_util, gpu_temp_c, gpu_power_w,
                gpu_mem_used_mb, gpu_mem_total_mb,
                ram_used_pct, running_task_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(ts_unix),
                status.name,
                _f(status.cpu_util),
                _f(status.cpu_temp),
                _f(status.cpu_power_w),
                _f(status.gpu_util),
                _f(status.gpu_temp),
                _f(status.gpu_power_w),
                _i(status.gpu_mem_used_mb),
                _i(status.gpu_mem_total_mb),
                _f(status.ram_used_pct),
                int(running_task_count),
            ),
        )

    def record_task_totals(self, task_id: str, totals: TaskResourceTotals) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO task_resource_totals (
                task_id, cpu_seconds, gpu_seconds, cpu_wh, gpu_wh,
                peak_gpu_temp_c, peak_gpu_util, sample_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                task_id,
                float(totals.cpu_seconds),
                float(totals.gpu_seconds),
                float(totals.cpu_wh),
                float(totals.gpu_wh),
                _f(totals.peak_gpu_temp_c),
                _f(totals.peak_gpu_util),
                int(totals.sample_count),
            ),
        )

    def add_task_totals(self, task_id: str, totals: TaskResourceTotals) -> None:
        """Accumulate ``totals`` onto any existing row for ``task_id``.

        Used by the supervisor on every finalize, so a task that is
        requeued and re-runs ends up with the SUM of its attempts' energy
        and util-seconds rather than just the last one. ``peak_*`` fields
        are max-folded; ``sample_count`` is summed.
        """
        existing = self.task_totals(task_id)
        if existing is None:
            self.record_task_totals(task_id, totals)
            return
        merged = TaskResourceTotals(
            cpu_seconds=existing.cpu_seconds + totals.cpu_seconds,
            gpu_seconds=existing.gpu_seconds + totals.gpu_seconds,
            cpu_wh=existing.cpu_wh + totals.cpu_wh,
            gpu_wh=existing.gpu_wh + totals.gpu_wh,
            peak_gpu_temp_c=_max_opt(existing.peak_gpu_temp_c, totals.peak_gpu_temp_c),
            peak_gpu_util=_max_opt(existing.peak_gpu_util, totals.peak_gpu_util),
            sample_count=existing.sample_count + totals.sample_count,
        )
        self.record_task_totals(task_id, merged)

    def prune_older_than(self, before_ts_unix: int) -> int:
        """Delete worker_samples rows older than ``before_ts_unix``. Returns the
        number of rows deleted. ``task_resource_totals`` is never pruned —
        per-task aggregates are tiny and operators want long-tail accounting."""
        cur = self._conn.execute(
            "DELETE FROM worker_samples WHERE ts_unix < ?", (int(before_ts_unix),)
        )
        return cur.rowcount or 0

    # --- reads ---

    def task_totals(self, task_id: str) -> TaskResourceTotals | None:
        row = self._conn.execute(
            """
            SELECT cpu_seconds, gpu_seconds, cpu_wh, gpu_wh,
                   peak_gpu_temp_c, peak_gpu_util, sample_count
            FROM task_resource_totals WHERE task_id = ?
            """,
            (task_id,),
        ).fetchone()
        if row is None:
            return None
        return TaskResourceTotals(
            cpu_seconds=row[0],
            gpu_seconds=row[1],
            cpu_wh=row[2],
            gpu_wh=row[3],
            peak_gpu_temp_c=row[4],
            peak_gpu_util=row[5],
            sample_count=row[6],
        )

    def all_task_totals(self) -> dict[str, TaskResourceTotals]:
        rows = self._conn.execute("""
            SELECT task_id, cpu_seconds, gpu_seconds, cpu_wh, gpu_wh,
                   peak_gpu_temp_c, peak_gpu_util, sample_count
            FROM task_resource_totals
            """).fetchall()
        return {
            r[0]: TaskResourceTotals(
                cpu_seconds=r[1],
                gpu_seconds=r[2],
                cpu_wh=r[3],
                gpu_wh=r[4],
                peak_gpu_temp_c=r[5],
                peak_gpu_util=r[6],
                sample_count=r[7],
            )
            for r in rows
        }

    def worker_history(self, worker: str, since_ts_unix: int) -> list[WorkerSample]:
        rows = self._conn.execute(
            """
            SELECT ts_unix, worker, cpu_util, cpu_temp_c, cpu_power_w,
                   gpu_util, gpu_temp_c, gpu_power_w,
                   gpu_mem_used_mb, gpu_mem_total_mb,
                   ram_used_pct, running_task_count
            FROM worker_samples
            WHERE worker = ? AND ts_unix >= ?
            ORDER BY ts_unix ASC
            """,
            (worker, int(since_ts_unix)),
        ).fetchall()
        return [_row_to_sample(r) for r in rows]

    def samples_for_window(self, worker: str, t0_unix: int, t1_unix: int) -> list[WorkerSample]:
        """Return samples for ``worker`` in ``[t0_unix, t1_unix)`` (half-open)."""
        rows = self._conn.execute(
            """
            SELECT ts_unix, worker, cpu_util, cpu_temp_c, cpu_power_w,
                   gpu_util, gpu_temp_c, gpu_power_w,
                   gpu_mem_used_mb, gpu_mem_total_mb,
                   ram_used_pct, running_task_count
            FROM worker_samples
            WHERE worker = ? AND ts_unix >= ? AND ts_unix < ?
            ORDER BY ts_unix ASC
            """,
            (worker, int(t0_unix), int(t1_unix)),
        ).fetchall()
        return [_row_to_sample(r) for r in rows]


def aggregate_window(samples: Iterable[WorkerSample], tick_interval_s: float) -> TaskResourceTotals:
    """Aggregate per-task totals from a window of worker samples.

    Power attribution is fair-share: each sample's ``cpu_power_w`` /
    ``gpu_power_w`` is divided by ``running_task_count`` (clamped to ≥1)
    before being multiplied by the tick interval. The util-seconds figures
    reflect the same per-task slice (``util/100 × tick_interval / N``), so
    a task that ran while sharing a worker with one peer attributes half
    of the GPU's util-seconds to itself.
    """
    totals = TaskResourceTotals()
    peak_temp: float | None = None
    peak_util: float | None = None
    for s in samples:
        share = max(int(s.running_task_count), 1)
        if s.cpu_util is not None:
            totals.cpu_seconds += (s.cpu_util / 100.0) * tick_interval_s / share
        if s.gpu_util is not None:
            totals.gpu_seconds += (s.gpu_util / 100.0) * tick_interval_s / share
        if s.cpu_power_w is not None:
            totals.cpu_wh += (s.cpu_power_w * tick_interval_s / share) / 3600.0
        if s.gpu_power_w is not None:
            totals.gpu_wh += (s.gpu_power_w * tick_interval_s / share) / 3600.0
        if s.gpu_temp_c is not None:
            peak_temp = s.gpu_temp_c if peak_temp is None else max(peak_temp, s.gpu_temp_c)
        if s.gpu_util is not None:
            peak_util = s.gpu_util if peak_util is None else max(peak_util, s.gpu_util)
        totals.sample_count += 1
    totals.peak_gpu_temp_c = peak_temp
    totals.peak_gpu_util = peak_util
    return totals


# --- private helpers ---


def _f(v: float | int | None) -> float | None:
    return float(v) if v is not None else None


def _i(v: int | float | None) -> int | None:
    return int(v) if v is not None else None


def _max_opt(a: float | None, b: float | None) -> float | None:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)


def _row_to_sample(r: tuple) -> WorkerSample:
    return WorkerSample(
        ts_unix=int(r[0]),
        worker=r[1],
        cpu_util=r[2],
        cpu_temp_c=r[3],
        cpu_power_w=r[4],
        gpu_util=r[5],
        gpu_temp_c=r[6],
        gpu_power_w=r[7],
        gpu_mem_used_mb=r[8],
        gpu_mem_total_mb=r[9],
        ram_used_pct=r[10],
        running_task_count=int(r[11]),
    )
