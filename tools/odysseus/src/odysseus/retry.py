"""Transient-failure classification and exponential backoff.

Pure functions. The daemon calls ``classify`` on every non-zero exit and
``compute_backoff`` when it decides to requeue, so these must stay
side-effect-free and cheap.
"""

from __future__ import annotations

import random
import re
import statistics
from datetime import datetime, timedelta, timezone

from .config import RetryConfig

SSH_DROP_EXIT = 255
SIGKILL_EXIT = 137

# Failure classes — kept as plain strings (no enum) so they round-trip
# cleanly through Task YAML and template rendering.
CLASS_TRANSIENT_SSH = "transient_ssh"
CLASS_TRANSIENT_HW = "transient_hw"
CLASS_OOM = "oom"
CLASS_DISK_FULL = "disk_full"
CLASS_CODE_ERROR = "code_error"
CLASS_KILLED_BY_USER = "killed_by_user"
CLASS_UNKNOWN = "unknown"

# Only these classes get retried by default. Everything else is deterministic
# enough that retrying just wastes compute (OOM rarely recovers, code errors
# don't fix themselves, disk doesn't auto-clear).
_TRANSIENT_CLASSES: frozenset[str] = frozenset({CLASS_TRANSIENT_SSH, CLASS_TRANSIENT_HW})

# Log-tail patterns. Order matters — first match wins. Each row gives the
# (failure_class, short_tag, regex). The short_tag is the same user-facing
# label the dashboard already showed for the legacy classifier, so the UI
# stays familiar; failure_class is what drives retry policy.
_LOG_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (CLASS_OOM, "cuda-oom", re.compile(r"CUDA out of memory", re.IGNORECASE)),
    (CLASS_OOM, "torch-oom", re.compile(r"torch\.cuda\.OutOfMemoryError")),
    (CLASS_OOM, "cublas", re.compile(r"cuBLAS.*(CUBLAS_STATUS_|ALLOC_FAILED)")),
    (CLASS_OOM, "nccl", re.compile(r"NCCL.*(timeout|unhandled)", re.IGNORECASE)),
    (CLASS_OOM, "py-memory-error", re.compile(r"^MemoryError\b", re.MULTILINE)),
    (
        CLASS_DISK_FULL,
        "disk-full",
        re.compile(r"No space left on device|disk quota exceeded|\[Errno 28\]", re.IGNORECASE),
    ),
    (CLASS_TRANSIENT_SSH, "conn-refused", re.compile(r"Connection refused", re.IGNORECASE)),
    (CLASS_TRANSIENT_SSH, "conn-reset", re.compile(r"Connection reset", re.IGNORECASE)),
    (
        CLASS_CODE_ERROR,
        "py-traceback",
        re.compile(r"^Traceback \(most recent call last\):", re.MULTILINE),
    ),
)


def classify(exit_code: int, log_tail: str) -> tuple[str, bool, str]:
    """Return ``(failure_class, is_transient, short_tag)``.

    ``failure_class`` is one of the ``CLASS_*`` constants; the daemon stamps
    it onto ``task.failure_class`` and uses it to decide whether to retry.
    ``short_tag`` is the existing user-facing label (``"ssh-drop"``,
    ``"cuda-oom"``, ``"py-traceback"``, ...) that ends up on
    ``task.last_error`` for dashboard display.
    """
    if exit_code == SSH_DROP_EXIT:
        return CLASS_TRANSIENT_SSH, True, "ssh-drop"
    if exit_code == SIGKILL_EXIT:
        return CLASS_TRANSIENT_SSH, True, "sigkill"
    for cls, tag, pattern in _LOG_PATTERNS:
        if pattern.search(log_tail):
            return cls, cls in _TRANSIENT_CLASSES, tag
    return CLASS_UNKNOWN, False, f"exit={exit_code}"


def is_hardware_anomaly(
    recent_samples,
    baseline_samples,
    *,
    temp_excess_c: float = 5.0,
    power_drop_pct: float = 30.0,
    power_drop_min_streak: int = 2,
) -> tuple[bool, str]:
    """Decide whether the worker had a hardware blip in the lookback window.

    ``recent_samples`` is the list of ``WorkerSample`` rows immediately
    preceding the failure; ``baseline_samples`` is a wider window the
    caller picked to derive the worker's "normal" thermal profile (e.g.,
    last hour). Both are expected ordered chronologically.

    Returns ``(True, reason)`` if any of:

    * GPU temp at the tail of the lookback exceeds the baseline median by
      ``temp_excess_c`` — points at a thermal spike that may have caused
      a CUDA hiccup.
    * CPU temp at the tail of the lookback exceeds the baseline median by
      ``temp_excess_c`` — a CPU thermal spike (e.g. host-side throttle or a
      cooling fault) correlated with the crash, treated symmetrically to GPU.
    * GPU power dropped by ≥ ``power_drop_pct`` % vs the baseline median
      for at least ``power_drop_min_streak`` consecutive samples — the
      classic signature of a thermal/power-cap throttle.

    Worker-1's documented lockdown (CPU governor + GPU clock cap) is
    naturally absorbed by using the worker's own median as the baseline,
    not an absolute threshold — its low-temp/low-clock baseline is just
    a different normal.
    """
    if not recent_samples:
        return False, ""

    baseline_temps = [s.gpu_temp_c for s in baseline_samples if s.gpu_temp_c is not None]
    baseline_cpu_temps = [s.cpu_temp_c for s in baseline_samples if s.cpu_temp_c is not None]
    baseline_powers = [s.gpu_power_w for s in baseline_samples if s.gpu_power_w is not None]

    # GPU temp-spike check: compare the most recent temp to the baseline median.
    if baseline_temps:
        median_temp = statistics.median(baseline_temps)
        latest_temps = [s.gpu_temp_c for s in recent_samples if s.gpu_temp_c is not None]
        if latest_temps:
            spike = max(latest_temps) - median_temp
            if spike >= temp_excess_c:
                return True, f"gpu_temp_spike +{spike:.1f}C"

    # CPU temp-spike check: symmetric to the GPU branch above.
    if baseline_cpu_temps:
        median_cpu_temp = statistics.median(baseline_cpu_temps)
        latest_cpu_temps = [s.cpu_temp_c for s in recent_samples if s.cpu_temp_c is not None]
        if latest_cpu_temps:
            spike = max(latest_cpu_temps) - median_cpu_temp
            if spike >= temp_excess_c:
                return True, f"cpu_temp_spike +{spike:.1f}C"

    # Power-drop streak check: only meaningful when we have a baseline to
    # compare against. Drop >= power_drop_pct relative to baseline median
    # for power_drop_min_streak consecutive samples.
    if baseline_powers:
        median_power = statistics.median(baseline_powers)
        if median_power > 0:
            threshold = median_power * (1.0 - power_drop_pct / 100.0)
            streak = 0
            max_streak = 0
            for s in recent_samples:
                if s.gpu_power_w is not None and s.gpu_power_w < threshold:
                    streak += 1
                    max_streak = max(max_streak, streak)
                else:
                    streak = 0
            if max_streak >= power_drop_min_streak:
                return True, f"gpu_power_drop>={power_drop_pct:.0f}%×{max_streak}"

    return False, ""


def compute_backoff(attempts: int, cfg: RetryConfig) -> float:
    """Exponential backoff with +/- jitter, capped at ``cfg.max_delay_s``.

    ``attempts`` is the count BEFORE this retry (so first retry uses base).
    """
    raw = cfg.base_delay_s * (cfg.backoff_factor ** max(attempts, 0))
    raw = min(raw, cfg.max_delay_s)
    jitter = raw * cfg.jitter_pct
    delay = raw + random.uniform(-jitter, jitter)
    return max(0.0, delay)


def next_retry_iso(delay_s: float, *, now: datetime | None = None) -> str:
    base = now or datetime.now(timezone.utc)
    return (base + timedelta(seconds=delay_s)).isoformat(timespec="seconds")
