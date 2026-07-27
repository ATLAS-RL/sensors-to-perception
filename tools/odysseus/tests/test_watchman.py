"""Watchman poll: Watchman agent + SSH fallback."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from odysseus import watchman
from odysseus.config import WorkerConfig


def _worker(name: str = "w0") -> WorkerConfig:
    return WorkerConfig(
        name=name,
        ssh_host=name,
        metrics_url=f"http://{name}:8085/metrics",
        max_per_worker=2,
    )


def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


def test_poll_returns_unreachable_when_both_fail(monkeypatch):
    # Force Watchman to raise.
    async def _raise(*_a, **_kw):
        raise httpx.ConnectError("boom")

    monkeypatch.setattr("httpx.AsyncClient.get", _raise)

    async def _probe_false(*_a, **_kw):
        return False

    monkeypatch.setattr(watchman, "_ssh_alive", _probe_false)

    status = asyncio.run(watchman.poll(_worker()))
    assert status.reachable is False


def test_poll_flags_reachable_when_ssh_probe_succeeds(monkeypatch):
    async def _raise(*_a, **_kw):
        raise httpx.ConnectError("boom")

    monkeypatch.setattr("httpx.AsyncClient.get", _raise)

    async def _probe_true(*_a, **_kw):
        return True

    monkeypatch.setattr(watchman, "_ssh_alive", _probe_true)

    status = asyncio.run(watchman.poll(_worker()))
    assert status.reachable is True
    # No metrics were returned — util/temp remain None.
    assert status.gpu_util is None
    assert status.gpu_temp is None
    assert status.cpu_temp is None


def test_poll_uses_metrics_when_watchman_succeeds(monkeypatch):
    payload = {
        "gpu": {"usage_percent": 42, "temp_c": 65, "vram_used_mb": 1024, "vram_total_mb": 8192},
        "memory": {"used_mb": 4000, "total_mb": 16000},
        "cpu": {"usage_percent": 10},
        "temps": {"cpu_temp_c": 55.5},
        "power": {"cpu_w": 28.3, "gpu_w": 175.2},
    }

    class _FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return payload

    class _FakeClient:
        def __init__(self, *_a, **_kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a, **_kw):
            return None

        async def get(self, *_a, **_kw):
            return _FakeResp()

    monkeypatch.setattr(watchman.httpx, "AsyncClient", _FakeClient)

    status = asyncio.run(watchman.poll(_worker()))
    assert status.reachable is True
    assert status.gpu_util == 42
    assert status.gpu_temp == 65
    assert status.cpu_temp == pytest.approx(55.5)
    assert status.cpu_power_w == pytest.approx(28.3)
    assert status.gpu_power_w == pytest.approx(175.2)
    assert status.gpu_mem_used_mb == 1024
    assert status.gpu_mem_total_mb == 8192
    assert status.ram_used_pct == pytest.approx(25.0)


def test_poll_handles_missing_power_block_gracefully(monkeypatch):
    # A watchman build without the RAPL/NVML power sampler still answers,
    # just without a "power" key. Should yield None, not crash.
    payload = {
        "gpu": {"usage_percent": 10, "temp_c": 50},
        "cpu": {"usage_percent": 5},
        "temps": {"cpu_temp_c": 40},
    }

    class _FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return payload

    class _FakeClient:
        def __init__(self, *_a, **_kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a, **_kw):
            return None

        async def get(self, *_a, **_kw):
            return _FakeResp()

    monkeypatch.setattr(watchman.httpx, "AsyncClient", _FakeClient)

    status = asyncio.run(watchman.poll(_worker()))
    assert status.reachable is True
    assert status.cpu_power_w is None
    assert status.gpu_power_w is None


def test_ssh_alive_runs_ssh_with_connect_timeout(monkeypatch):
    captured: list[list[str]] = []

    class _R:
        returncode = 0

    def _fake_run(argv, **_kw):
        captured.append(argv)
        return _R()

    monkeypatch.setattr(watchman.subprocess, "run", _fake_run)

    ok = asyncio.run(watchman._ssh_alive("w0", timeout_s=3))
    assert ok is True
    assert captured, "ssh was not invoked"
    argv = captured[0]
    assert argv[0] == "ssh"
    assert "BatchMode=yes" in argv
    assert any(a.startswith("ConnectTimeout=") for a in argv)
    assert argv[-2] == "w0"
    assert argv[-1] == "true"
