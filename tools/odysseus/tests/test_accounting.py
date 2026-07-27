"""Per-task accounting + bucketed power totals."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from odysseus import metrics
from odysseus.metrics_store import (
    MetricsStore,
    TaskResourceTotals,
    aggregate_window,
)
from odysseus.models import Constraints, Task, WorkerStatus


def _now_iso(offset_s: int = 0) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=offset_s)).isoformat(timespec="seconds")


def _task(
    tid: str = "t",
    project: str = "exp-x",
    worker: str = "w0",
    campaign: str = "c1",
    started: int = -120,
    finished: int = -10,
) -> Task:
    return Task(
        id=tid,
        project=project,
        command=".venv/bin/python run.py",
        priority=5,
        constraints=Constraints(),
        claimed_at=_now_iso(started),
        finished_at=_now_iso(finished),
        worker=worker,
        exit_code=0,
        campaign_id=campaign,
    )


def test_gpu_hours_by_worker_sums_runtime(tmp_path):
    tasks = [
        _task("a", worker="w0", started=-3600, finished=0),  # 1 h
        _task("b", worker="w0", started=-1800, finished=0),  # 0.5 h
        _task("c", worker="w1", started=-7200, finished=0),  # 2 h
    ]
    out = metrics.gpu_hours_by_worker(tasks)
    assert round(out["w0"], 4) == 1.5
    assert round(out["w1"], 4) == 2.0


def test_gpu_hours_by_worker_skips_unassigned():
    t = _task("a")
    t.worker = None
    assert metrics.gpu_hours_by_worker([t]) == {}


def test_power_totals_by_project_aggregates_attributed_tasks(tmp_path):
    s = MetricsStore(tmp_path / "metrics.sqlite")
    # Synthesize totals for two tasks on different projects.
    s.record_task_totals("exp-2_a", TaskResourceTotals(gpu_wh=10.0, cpu_wh=2.0, sample_count=5))
    s.record_task_totals("exp-2_b", TaskResourceTotals(gpu_wh=5.0, cpu_wh=1.0, sample_count=3))
    s.record_task_totals("exp-3_x", TaskResourceTotals(gpu_wh=3.0, cpu_wh=0.5, sample_count=2))

    tasks = [
        _task("exp-2_a", project="exp-2"),
        _task("exp-2_b", project="exp-2"),
        _task("exp-3_x", project="exp-3"),
    ]
    by_proj = metrics.power_totals_by(tasks, s.all_task_totals(), key="project")
    assert by_proj["exp-2"].gpu_wh == 15.0
    assert by_proj["exp-2"].cpu_wh == 3.0
    assert by_proj["exp-2"].n_tasks == 2
    assert by_proj["exp-3"].gpu_wh == 3.0
    assert by_proj["exp-3"].n_tasks == 1


def test_power_totals_by_campaign_buckets_correctly(tmp_path):
    s = MetricsStore(tmp_path / "metrics.sqlite")
    s.record_task_totals("u", TaskResourceTotals(gpu_wh=5.0, sample_count=1))
    s.record_task_totals("v", TaskResourceTotals(gpu_wh=7.0, sample_count=1))
    tasks = [
        _task("u", campaign="cmp-1"),
        _task("v", campaign="cmp-1"),
    ]
    by_camp = metrics.power_totals_by(tasks, s.all_task_totals(), key="campaign")
    assert by_camp["cmp-1"].gpu_wh == 12.0


def test_power_totals_skips_tasks_without_aggregate(tmp_path):
    """A task that finished before metrics were enabled has no row — skip it."""
    s = MetricsStore(tmp_path / "metrics.sqlite")
    s.record_task_totals("known", TaskResourceTotals(gpu_wh=5.0, sample_count=1))
    tasks = [_task("known"), _task("unknown")]
    by_proj = metrics.power_totals_by(tasks, s.all_task_totals(), key="project")
    assert by_proj["exp-x"].gpu_wh == 5.0
    assert by_proj["exp-x"].n_tasks == 1


def test_power_totals_unknown_key_raises():
    try:
        metrics.power_totals_by([_task()], {}, key="bogus")
    except ValueError as e:
        assert "bogus" in str(e)
    else:
        raise AssertionError("expected ValueError")


def _status(name="w0", **kw) -> WorkerStatus:
    base = dict(
        name=name,
        reachable=True,
        cpu_util=10.0,
        cpu_temp=40.0,
        cpu_power_w=20.0,
        gpu_util=80.0,
        gpu_temp=65.0,
        gpu_power_w=200.0,
    )
    base.update(kw)
    return WorkerStatus(**base)


def test_add_task_totals_accumulates_across_attempts(tmp_path):
    """Retried tasks: second attempt's totals add to the first."""
    s = MetricsStore(tmp_path / "metrics.sqlite")
    s.add_task_totals(
        "task-A",
        TaskResourceTotals(gpu_wh=2.0, cpu_wh=0.5, sample_count=4, peak_gpu_temp_c=70.0),
    )
    s.add_task_totals(
        "task-A",
        TaskResourceTotals(gpu_wh=3.0, cpu_wh=0.7, sample_count=6, peak_gpu_temp_c=75.0),
    )
    final = s.task_totals("task-A")
    assert final is not None
    assert final.gpu_wh == 5.0
    assert final.cpu_wh == 1.2
    assert final.sample_count == 10
    assert final.peak_gpu_temp_c == 75.0  # max-fold


def test_add_task_totals_handles_first_call(tmp_path):
    s = MetricsStore(tmp_path / "metrics.sqlite")
    s.add_task_totals("new", TaskResourceTotals(gpu_wh=1.0, sample_count=1))
    assert s.task_totals("new").gpu_wh == 1.0


def test_end_to_end_supervisor_attribution(tmp_path):
    """Simulate a supervisor finalize: write samples, aggregate over the
    [claimed_at, finished_at) window, persist totals, read back."""
    s = MetricsStore(tmp_path / "metrics.sqlite")
    base = 1_000_000
    # 5 samples × 5s tick = 25s of work, solo tenant.
    for i, ts in enumerate(range(base, base + 25, 5)):
        s.record_worker_sample(ts, _status(), running_task_count=1)
    samples = s.samples_for_window("w0", base, base + 25 + 1)
    totals = aggregate_window(samples, tick_interval_s=5.0)
    s.add_task_totals("end2end", totals)
    got = s.task_totals("end2end")
    assert got.sample_count == 5
    # 5 samples × 200W × 5s / 3600 = 1.3889 Wh
    assert round(got.gpu_wh, 4) == round(5 * 200.0 * 5 / 3600.0, 4)
