"""Async client for Watchman agent /metrics endpoints.

Two-stage liveness: hit Watchman on :8085; if that fails, fall back to a short
``ssh … true`` probe. Only after *both* fail does the daemon treat the worker
as unreachable. This distinguishes a flaky Watchman agent (worker still up)
from a fully-down worker.
"""

from __future__ import annotations

import asyncio
import subprocess
from typing import Any

import httpx

from .config import WorkerConfig
from .models import WorkerStatus


async def poll(
    worker: WorkerConfig, timeout_s: float = 2.0, ssh_probe_timeout_s: float = 3.0
) -> WorkerStatus:
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            r = await client.get(worker.metrics_url)
            r.raise_for_status()
            data = r.json()
    except Exception:
        if await _ssh_alive(worker.ssh_host, ssh_probe_timeout_s):
            # Worker is reachable over SSH but Watchman is flaky — reachable,
            # no metrics. Daemon treats this as healthy enough to dispatch.
            return WorkerStatus(name=worker.name, reachable=True)
        return WorkerStatus.unreachable(worker.name)

    return _parse(worker.name, data)


async def poll_all(
    workers: list[WorkerConfig], ssh_probe_timeout_s: float = 3.0
) -> dict[str, WorkerStatus]:
    results = await asyncio.gather(
        *(poll(w, ssh_probe_timeout_s=ssh_probe_timeout_s) for w in workers),
        return_exceptions=True,
    )
    out: dict[str, WorkerStatus] = {}
    for w, r in zip(workers, results):
        if isinstance(r, Exception):
            out[w.name] = WorkerStatus.unreachable(w.name)
        else:
            out[w.name] = r
    return out


async def _ssh_alive(host: str, timeout_s: float) -> bool:
    def _probe() -> bool:
        try:
            r = subprocess.run(
                [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    f"ConnectTimeout={int(timeout_s)}",
                    host,
                    "true",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_s + 2,
            )
            return r.returncode == 0
        except Exception:
            return False

    return await asyncio.to_thread(_probe)


def _parse(name: str, data: dict[str, Any]) -> WorkerStatus:
    gpu = data.get("gpu") or {}
    mem = data.get("memory") or data.get("ram") or {}
    cpu = data.get("cpu") or {}
    temps = data.get("temps") or {}
    # Watchman Rust agent (watchman/agent/src/main.rs) emits a top-level
    # "power" block with cpu_w (RAPL) and gpu_w (NVML). Both are Option<f32>
    # in Rust → null in JSON when the sensor is unavailable.
    power = data.get("power") or {}

    ram_used_pct = _first(mem, "used_pct", "util")
    if ram_used_pct is None:
        used = _first(mem, "used_mb", "used")
        total = _first(mem, "total_mb", "total")
        if used is not None and total:
            ram_used_pct = 100.0 * used / total

    return WorkerStatus(
        name=name,
        reachable=True,
        cpu_util=_first(cpu, "usage_percent", "util_pct", "util", "usage"),
        cpu_temp=_first(temps, "cpu_temp_c", "cpu_temp", "temp_c"),
        cpu_power_w=_first(power, "cpu_w", "cpu_watts"),
        gpu_util=_first(gpu, "usage_percent", "util_pct", "util", "usage"),
        gpu_temp=_first(gpu, "temp_c", "temp"),
        gpu_power_w=_first(power, "gpu_w", "gpu_watts"),
        gpu_mem_used_mb=_first(gpu, "vram_used_mb", "mem_used_mb", "mem_used"),
        gpu_mem_total_mb=_first(gpu, "vram_total_mb", "mem_total_mb", "mem_total"),
        ram_used_pct=ram_used_pct,
    )


def _first(d: dict, *keys: str) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None
