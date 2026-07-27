"""Smart hardware-blip retry: anomaly detector + supervisor integration."""

from __future__ import annotations

from datetime import datetime, timezone

from odysseus import config as cfg_mod
from odysseus import retry, supervisor
from odysseus.metrics_store import MetricsStore, WorkerSample
from odysseus.models import Constraints, Task
from odysseus.queue import Queue

# ---------- pure anomaly-detector tests (no I/O) ----------


def _sample(ts, gpu_temp=None, gpu_power=None, cpu_temp=None) -> WorkerSample:
    return WorkerSample(
        ts_unix=ts,
        worker="w0",
        cpu_util=None,
        cpu_temp_c=cpu_temp,
        cpu_power_w=None,
        gpu_util=None,
        gpu_temp_c=gpu_temp,
        gpu_power_w=gpu_power,
        gpu_mem_used_mb=None,
        gpu_mem_total_mb=None,
        ram_used_pct=None,
        running_task_count=1,
    )


def test_anomaly_temp_spike_above_baseline_median():
    baseline = [_sample(t, gpu_temp=60.0) for t in range(100)]
    recent = [_sample(t + 1000, gpu_temp=68.0) for t in range(5)]
    is_anom, reason = retry.is_hardware_anomaly(recent, baseline, temp_excess_c=5.0)
    assert is_anom is True
    assert "gpu_temp_spike" in reason
    assert "+8.0C" in reason


def test_anomaly_cpu_temp_spike_above_baseline_median():
    """CPU temp spike is flagged symmetrically to GPU (gpu metrics absent)."""
    baseline = [_sample(t, cpu_temp=45.0) for t in range(100)]
    recent = [_sample(t + 1000, cpu_temp=54.0) for t in range(5)]
    is_anom, reason = retry.is_hardware_anomaly(recent, baseline, temp_excess_c=5.0)
    assert is_anom is True
    assert "cpu_temp_spike" in reason
    assert "+9.0C" in reason


def test_anomaly_cpu_temp_within_baseline_is_not_flagged():
    baseline = [_sample(t, cpu_temp=45.0) for t in range(100)]
    recent = [_sample(t + 1000, cpu_temp=48.0) for t in range(5)]  # +3 < 5
    is_anom, _ = retry.is_hardware_anomaly(recent, baseline, temp_excess_c=5.0)
    assert is_anom is False


def test_anomaly_temp_within_baseline_is_not_flagged():
    baseline = [_sample(t, gpu_temp=60.0) for t in range(100)]
    recent = [_sample(t + 1000, gpu_temp=63.0) for t in range(5)]  # +3 < 5
    is_anom, _ = retry.is_hardware_anomaly(recent, baseline, temp_excess_c=5.0)
    assert is_anom is False


def test_anomaly_worker1_baseline_is_relative_not_absolute():
    """Worker-1 runs hot under lockdown — its baseline is naturally elevated.
    Absolute thresholds would over-flag; relative (median + 5) does not."""
    baseline = [_sample(t, gpu_temp=82.0) for t in range(100)]
    recent = [_sample(t + 1000, gpu_temp=84.0) for t in range(5)]  # +2, normal
    is_anom, _ = retry.is_hardware_anomaly(recent, baseline, temp_excess_c=5.0)
    assert is_anom is False  # baseline-relative — no false positive


def test_anomaly_power_drop_streak_detected():
    # Baseline: stable 200W. Recent: 100W (50% drop) for 3 samples in a row.
    baseline = [_sample(t, gpu_power=200.0) for t in range(100)]
    recent = [
        _sample(1000, gpu_power=200.0),
        _sample(1005, gpu_power=100.0),
        _sample(1010, gpu_power=100.0),
        _sample(1015, gpu_power=100.0),
    ]
    is_anom, reason = retry.is_hardware_anomaly(
        recent, baseline, power_drop_pct=30.0, power_drop_min_streak=2
    )
    assert is_anom is True
    assert "power_drop" in reason


def test_anomaly_power_drop_too_short_not_flagged():
    baseline = [_sample(t, gpu_power=200.0) for t in range(100)]
    recent = [
        _sample(1000, gpu_power=200.0),
        _sample(1005, gpu_power=50.0),  # one-off dip — could be anything
        _sample(1010, gpu_power=200.0),
    ]
    is_anom, _ = retry.is_hardware_anomaly(
        recent, baseline, power_drop_pct=30.0, power_drop_min_streak=2
    )
    assert is_anom is False


def test_anomaly_empty_recent_returns_false():
    baseline = [_sample(t, gpu_temp=60.0) for t in range(100)]
    is_anom, _ = retry.is_hardware_anomaly([], baseline)
    assert is_anom is False


def test_anomaly_no_baseline_returns_false():
    recent = [_sample(1000, gpu_temp=80.0)]
    is_anom, _ = retry.is_hardware_anomaly(recent, [])
    assert is_anom is False


# ---------- supervisor integration tests ----------


def _now_iso(offset_s=0):
    return (
        datetime.now(timezone.utc).timestamp() + offset_s
    )  # raw float — use freezegun-style helpers if needed


def _make_config(tmp_path, *, max_transient=5, retry_delay_s=30) -> cfg_mod.Config:
    return cfg_mod.Config(
        workers=[
            cfg_mod.WorkerConfig(name="w0", ssh_host="w0", metrics_url="http://w0:8085/metrics")
        ],
        daemon=cfg_mod.DaemonConfig(
            poll_interval_s=5,
            max_transient_attempts=max_transient,
            transient_retry_delay_s=retry_delay_s,
            hw_anomaly_lookback_s=60,
            hw_anomaly_baseline_s=600,
        ),
        metrics=cfg_mod.MetricsConfig(enabled=True),
    )


def _make_task(tid="t1", finish_offset_s=0, attempts=0, transient_attempts=0) -> Task:
    now = datetime.now(timezone.utc).timestamp()
    return Task(
        id=tid,
        project="exp-x",
        command="run",
        priority=5,
        constraints=Constraints(),
        worker="w0",
        claimed_at=datetime.fromtimestamp(now - 30, tz=timezone.utc).isoformat(timespec="seconds"),
        finished_at=datetime.fromtimestamp(now + finish_offset_s, tz=timezone.utc).isoformat(
            timespec="seconds"
        ),
        attempts=attempts,
        transient_attempts=transient_attempts,
    )


def _seed_thermal_anomaly(
    home,
    finish_unix,
    *,
    gpu_baseline=60.0,
    gpu_spike=75.0,
    cpu_baseline=40.0,
    cpu_spike=40.0,
):
    """Populate metrics.sqlite with a baseline + hot lookback window.

    Defaults spike the GPU (60→75°C) and hold the CPU flat. Override
    ``cpu_spike`` (and keep ``gpu_spike == gpu_baseline``) to exercise the
    CPU branch in isolation.
    """
    from odysseus.models import WorkerStatus

    store = MetricsStore(home / "metrics.sqlite")
    try:
        # Baseline window: -600s to -60s.
        for ts in range(finish_unix - 600, finish_unix - 60, 5):
            status = WorkerStatus(
                name="w0",
                reachable=True,
                cpu_util=10.0,
                cpu_temp=cpu_baseline,
                cpu_power_w=20.0,
                gpu_util=80.0,
                gpu_temp=gpu_baseline,
                gpu_power_w=200.0,
            )
            store.record_worker_sample(ts, status, 1)
        # Lookback window: last 30s, at the (possibly spiked) levels.
        for ts in range(finish_unix - 30, finish_unix + 1, 5):
            status = WorkerStatus(
                name="w0",
                reachable=True,
                cpu_util=10.0,
                cpu_temp=cpu_spike,
                cpu_power_w=20.0,
                gpu_util=80.0,
                gpu_temp=gpu_spike,
                gpu_power_w=200.0,
            )
            store.record_worker_sample(ts, status, 1)
    finally:
        store.close()


def test_classify_hardware_blip_detects_thermal_anomaly(tmp_path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    config = _make_config(tmp_path)
    task = _make_task()
    finish_unix = int(datetime.fromisoformat(task.finished_at).timestamp())
    _seed_thermal_anomaly(tmp_path, finish_unix)

    is_blip, reason = supervisor._classify_hardware_blip(
        task, config, exit_code=retry.SSH_DROP_EXIT
    )
    assert is_blip is True
    assert "gpu_temp_spike" in reason


def test_classify_hardware_blip_detects_cpu_thermal_anomaly(tmp_path, monkeypatch):
    """A CPU thermal spike around the crash is excused symmetrically to GPU."""
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    config = _make_config(tmp_path)
    task = _make_task()
    finish_unix = int(datetime.fromisoformat(task.finished_at).timestamp())
    # CPU 40→70°C spike; GPU held flat so only the CPU branch can fire.
    _seed_thermal_anomaly(tmp_path, finish_unix, gpu_spike=60.0, cpu_spike=70.0)

    is_blip, reason = supervisor._classify_hardware_blip(
        task, config, exit_code=retry.SSH_DROP_EXIT
    )
    assert is_blip is True
    assert "cpu_temp_spike" in reason


def test_classify_hardware_blip_disabled_when_metrics_off(tmp_path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    config = _make_config(tmp_path)
    config.metrics.enabled = False
    task = _make_task()
    is_blip, _ = supervisor._classify_hardware_blip(task, config, retry.SSH_DROP_EXIT)
    assert is_blip is False


def test_classify_hardware_blip_skips_implausible_exit(tmp_path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    config = _make_config(tmp_path)
    task = _make_task()
    finish_unix = int(datetime.fromisoformat(task.finished_at).timestamp())
    _seed_thermal_anomaly(tmp_path, finish_unix)
    # Exit code 42 isn't in _HW_BLIP_PLAUSIBLE_EXITS — don't excuse it as a blip.
    is_blip, _ = supervisor._classify_hardware_blip(task, config, exit_code=42)
    assert is_blip is False


def test_classify_hardware_blip_skips_exhausted_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    config = _make_config(tmp_path, max_transient=3)
    task = _make_task(transient_attempts=3)  # already at cap
    finish_unix = int(datetime.fromisoformat(task.finished_at).timestamp())
    _seed_thermal_anomaly(tmp_path, finish_unix)
    is_blip, _ = supervisor._classify_hardware_blip(task, config, retry.SSH_DROP_EXIT)
    assert is_blip is False


def test_finalize_requeue_uses_separate_counter_for_hw_blip(tmp_path):
    """End-to-end: a TRANSIENT_HW failure increments transient_attempts, not attempts."""
    queue_root = tmp_path / "queue"
    for sub in ("queued", "running", "done", "failed", "archive"):
        (queue_root / sub).mkdir(parents=True)
    queue = Queue(queue_root)
    config = _make_config(tmp_path)

    task = Task(
        id="t-blip",
        project="exp-x",
        command="run",
        priority=5,
        constraints=Constraints(),
        worker="w0",
        claimed_at=(datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        attempts=2,
        transient_attempts=0,
    )
    (queue_root / "running" / "t-blip.yaml").write_text(task.to_yaml())

    supervisor._finalize_requeue_or_abandon(
        queue,
        config,
        task,
        reason="hw-blip:test",
        exit_code=retry.SSH_DROP_EXIT,
        failure_class=retry.CLASS_TRANSIENT_HW,
    )

    requeued_path = queue_root / "queued" / "t-blip.yaml"
    assert requeued_path.exists()
    after = Task.from_yaml_path(requeued_path)
    assert after.attempts == 2  # untouched
    assert after.transient_attempts == 1  # incremented
    assert after.failure_class == retry.CLASS_TRANSIENT_HW


def test_finalize_abandons_after_transient_cap(tmp_path):
    queue_root = tmp_path / "queue"
    for sub in ("queued", "running", "done", "failed", "archive"):
        (queue_root / sub).mkdir(parents=True)
    queue = Queue(queue_root)
    config = _make_config(tmp_path, max_transient=3)

    task = Task(
        id="t-cap",
        project="exp-x",
        command="run",
        priority=5,
        constraints=Constraints(),
        worker="w0",
        attempts=0,
        transient_attempts=2,  # one more will hit the cap
    )
    (queue_root / "running" / "t-cap.yaml").write_text(task.to_yaml())

    supervisor._finalize_requeue_or_abandon(
        queue,
        config,
        task,
        reason="hw-blip:test",
        exit_code=retry.SSH_DROP_EXIT,
        failure_class=retry.CLASS_TRANSIENT_HW,
    )

    abandoned_path = queue_root / "failed" / "t-cap.yaml"
    assert abandoned_path.exists()
    after = Task.from_yaml_path(abandoned_path)
    assert after.failure_reason is not None
    assert "transient_attempts" in after.failure_reason


def test_queue_requeue_transient_increments_only_transient_attempts(tmp_path):
    queue_root = tmp_path / "queue"
    for sub in ("queued", "running", "done", "failed", "archive"):
        (queue_root / sub).mkdir(parents=True)
    queue = Queue(queue_root)
    task = Task(
        id="t-req",
        project="exp-x",
        command="run",
        priority=5,
        constraints=Constraints(),
        attempts=4,
        transient_attempts=1,
    )
    (queue_root / "running" / "t-req.yaml").write_text(task.to_yaml())
    after = queue.requeue("t-req", transient=True)
    assert after.attempts == 4
    assert after.transient_attempts == 2
