"""Round-trip + aggregation behavior of MetricsStore."""

from __future__ import annotations

from odysseus.metrics_store import (
    MetricsStore,
    TaskResourceTotals,
    WorkerSample,
    aggregate_window,
)
from odysseus.models import WorkerStatus


def _status(name: str = "w0", **overrides) -> WorkerStatus:
    base = dict(
        name=name,
        reachable=True,
        cpu_util=10.0,
        cpu_temp=50.0,
        cpu_power_w=20.0,
        gpu_util=80.0,
        gpu_temp=70.0,
        gpu_power_w=200.0,
        gpu_mem_used_mb=4000,
        gpu_mem_total_mb=8000,
        ram_used_pct=30.0,
    )
    base.update(overrides)
    return WorkerStatus(**base)


def test_schema_init_is_idempotent(tmp_path):
    db = tmp_path / "metrics.sqlite"
    MetricsStore(db).close()
    # Second open MUST NOT raise — CREATE TABLE IF NOT EXISTS path.
    s = MetricsStore(db)
    assert s.task_totals("nope") is None


def test_record_and_read_back_worker_sample(tmp_path):
    s = MetricsStore(tmp_path / "metrics.sqlite")
    s.record_worker_sample(1000, _status(), running_task_count=2)
    samples = s.worker_history("w0", since_ts_unix=0)
    assert len(samples) == 1
    got = samples[0]
    assert got.ts_unix == 1000
    assert got.cpu_util == 10.0
    assert got.gpu_power_w == 200.0
    assert got.running_task_count == 2


def test_worker_history_returns_chronological_order(tmp_path):
    s = MetricsStore(tmp_path / "metrics.sqlite")
    for ts in (3000, 1000, 2000):
        s.record_worker_sample(ts, _status(), running_task_count=1)
    history = s.worker_history("w0", since_ts_unix=0)
    assert [h.ts_unix for h in history] == [1000, 2000, 3000]


def test_samples_for_window_is_half_open(tmp_path):
    s = MetricsStore(tmp_path / "metrics.sqlite")
    for ts in (100, 200, 300, 400):
        s.record_worker_sample(ts, _status(), running_task_count=1)
    got = s.samples_for_window("w0", t0_unix=200, t1_unix=400)
    # 200 included (>=t0), 400 excluded (<t1).
    assert [g.ts_unix for g in got] == [200, 300]


def test_samples_for_window_filters_by_worker(tmp_path):
    s = MetricsStore(tmp_path / "metrics.sqlite")
    s.record_worker_sample(100, _status("w0"), running_task_count=1)
    s.record_worker_sample(100, _status("w1"), running_task_count=1)
    only_w1 = s.samples_for_window("w1", 0, 1000)
    assert len(only_w1) == 1
    assert only_w1[0].worker == "w1"


def test_record_worker_sample_replaces_on_conflict(tmp_path):
    """(ts_unix, worker) is the primary key — a duplicate insert overwrites."""
    s = MetricsStore(tmp_path / "metrics.sqlite")
    s.record_worker_sample(100, _status(gpu_util=10.0), running_task_count=1)
    s.record_worker_sample(100, _status(gpu_util=99.0), running_task_count=1)
    samples = s.worker_history("w0", since_ts_unix=0)
    assert len(samples) == 1
    assert samples[0].gpu_util == 99.0


def test_prune_older_than_only_removes_old_rows(tmp_path):
    s = MetricsStore(tmp_path / "metrics.sqlite")
    for ts in (100, 200, 300):
        s.record_worker_sample(ts, _status(), running_task_count=1)
    deleted = s.prune_older_than(before_ts_unix=200)
    assert deleted == 1  # only ts=100 < 200
    remaining = [h.ts_unix for h in s.worker_history("w0", since_ts_unix=0)]
    assert remaining == [200, 300]


def test_record_handles_optional_metric_fields(tmp_path):
    s = MetricsStore(tmp_path / "metrics.sqlite")
    bare = WorkerStatus(name="w0", reachable=True)  # everything else None
    s.record_worker_sample(100, bare, running_task_count=0)
    got = s.worker_history("w0", 0)[0]
    assert got.cpu_power_w is None
    assert got.gpu_power_w is None
    assert got.running_task_count == 0


def test_task_totals_round_trip(tmp_path):
    s = MetricsStore(tmp_path / "metrics.sqlite")
    totals = TaskResourceTotals(
        cpu_seconds=12.5,
        gpu_seconds=120.0,
        cpu_wh=0.5,
        gpu_wh=8.4,
        peak_gpu_temp_c=78.0,
        peak_gpu_util=99.0,
        sample_count=24,
    )
    s.record_task_totals("task-A", totals)
    got = s.task_totals("task-A")
    assert got is not None
    assert got.gpu_wh == 8.4
    assert got.sample_count == 24


def test_all_task_totals_returns_full_map(tmp_path):
    s = MetricsStore(tmp_path / "metrics.sqlite")
    s.record_task_totals("a", TaskResourceTotals(gpu_wh=1.0, sample_count=1))
    s.record_task_totals("b", TaskResourceTotals(gpu_wh=2.0, sample_count=2))
    got = s.all_task_totals()
    assert set(got.keys()) == {"a", "b"}
    assert got["b"].gpu_wh == 2.0


def test_aggregate_window_attributes_power_fairly(tmp_path):
    """Two co-tenant tasks → each task gets half the gpu_power_w."""
    samples = [
        WorkerSample(
            ts_unix=ts,
            worker="w0",
            cpu_util=10.0,
            cpu_temp_c=50.0,
            cpu_power_w=20.0,
            gpu_util=100.0,
            gpu_temp_c=70.0,
            gpu_power_w=200.0,
            gpu_mem_used_mb=None,
            gpu_mem_total_mb=None,
            ram_used_pct=None,
            running_task_count=2,
        )
        for ts in (0, 5, 10)
    ]
    totals = aggregate_window(samples, tick_interval_s=5.0)
    # 3 samples × 5s tick × 200W / 2 tasks / 3600 s/h
    assert totals.gpu_wh == 200.0 * 5.0 / 2 / 3600.0 * 3
    # gpu_util 100 / 2 tasks × 5s × 3 samples → 7.5 gpu-seconds
    assert totals.gpu_seconds == 7.5
    assert totals.peak_gpu_temp_c == 70.0
    assert totals.peak_gpu_util == 100.0
    assert totals.sample_count == 3


def test_aggregate_window_handles_solo_tenant(tmp_path):
    samples = [
        WorkerSample(
            ts_unix=0,
            worker="w0",
            cpu_util=None,
            cpu_temp_c=None,
            cpu_power_w=None,
            gpu_util=50.0,
            gpu_temp_c=None,
            gpu_power_w=300.0,
            gpu_mem_used_mb=None,
            gpu_mem_total_mb=None,
            ram_used_pct=None,
            running_task_count=1,
        )
    ]
    totals = aggregate_window(samples, tick_interval_s=10.0)
    # Solo tenant → full power attributed: 300W × 10s / 3600 = 0.8333 Wh
    assert totals.gpu_wh == 300.0 * 10.0 / 3600.0
    assert totals.gpu_seconds == 5.0  # 50% util × 10s


def test_aggregate_window_empty_input_returns_zeros():
    totals = aggregate_window([], tick_interval_s=5.0)
    assert totals.gpu_wh == 0.0
    assert totals.cpu_wh == 0.0
    assert totals.sample_count == 0
    assert totals.peak_gpu_temp_c is None


def test_aggregate_window_clamps_zero_running_count():
    """If a sample claims 0 running tasks, treat as 1 (avoid div-by-zero)."""
    samples = [
        WorkerSample(
            ts_unix=0,
            worker="w0",
            cpu_util=None,
            cpu_temp_c=None,
            cpu_power_w=None,
            gpu_util=None,
            gpu_temp_c=None,
            gpu_power_w=100.0,
            gpu_mem_used_mb=None,
            gpu_mem_total_mb=None,
            ram_used_pct=None,
            running_task_count=0,
        )
    ]
    totals = aggregate_window(samples, tick_interval_s=10.0)
    assert totals.gpu_wh == 100.0 * 10.0 / 3600.0
