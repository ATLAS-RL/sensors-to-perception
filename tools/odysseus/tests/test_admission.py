"""Tests for the per-worker thermal admission gate in daemon.should_admit."""

from __future__ import annotations

from odysseus.config import WorkerConfig
from odysseus.daemon import _thermal_throttle_reason, should_admit
from odysseus.models import WorkerStatus


def _wcfg(**kw) -> WorkerConfig:
    defaults = dict(
        name="w",
        ssh_host="w",
        metrics_url="http://w/metrics",
    )
    defaults.update(kw)
    return WorkerConfig(**defaults)


def test_cool_worker_admitted():
    status = WorkerStatus(name="w", reachable=True, cpu_temp=50.0, gpu_temp=60.0)
    assert should_admit(status, _wcfg()) is True
    assert _thermal_throttle_reason(status, _wcfg()) is None


def test_gpu_over_ceiling_rejected():
    status = WorkerStatus(name="w", reachable=True, cpu_temp=50.0, gpu_temp=91.0)
    assert should_admit(status, _wcfg()) is False
    assert "gpu_temp" in _thermal_throttle_reason(status, _wcfg())


def test_cpu_over_ceiling_rejected():
    status = WorkerStatus(name="w", reachable=True, cpu_temp=91.0, gpu_temp=60.0)
    assert should_admit(status, _wcfg()) is False
    assert "cpu_temp" in _thermal_throttle_reason(status, _wcfg())


def test_per_worker_ceilings_honoured():
    # Lower the gpu ceiling below the observed temp — this alone should
    # reject, proving the gate reads per-worker config rather than a constant.
    status = WorkerStatus(name="w", reachable=True, cpu_temp=50.0, gpu_temp=70.0)
    cfg = _wcfg(max_gpu_temp_c=65.0)
    assert should_admit(status, cfg) is False
    # Raise it and the same temp now passes.
    assert should_admit(status, _wcfg(max_gpu_temp_c=95.0)) is True


def test_unreachable_rejected_regardless_of_temps():
    status = WorkerStatus(name="w", reachable=False)
    assert should_admit(status, _wcfg()) is False


def test_missing_temps_fail_open():
    # Watchman hiccup: temps are None. Gate should admit — freezing admission
    # on missing metrics would be worse than the risk.
    status = WorkerStatus(name="w", reachable=True, cpu_temp=None, gpu_temp=None)
    assert should_admit(status, _wcfg()) is True
    assert _thermal_throttle_reason(status, _wcfg()) is None


def test_at_ceiling_exactly_rejected():
    # The gate is ">=" — temperature exactly at the ceiling should reject,
    # not narrowly slip through.
    status = WorkerStatus(name="w", reachable=True, gpu_temp=90.0)
    assert should_admit(status, _wcfg()) is False
