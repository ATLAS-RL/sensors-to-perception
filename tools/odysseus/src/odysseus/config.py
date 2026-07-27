"""Odysseus configuration loader.

Reads ``ODYSSEUS_HOME/config.yaml`` (defaults to ``~/.odysseus``) and provides
typed access to worker definitions and per-project overrides. Sane defaults
baked in so the daemon can run with a missing config file on first launch.

Secrets (currently just the Resend API key for email notifications) are read
from ``ODYSSEUS_HOME/.env`` via ``python-dotenv``. They are attached to the
in-memory Config but never written back to ``config.yaml``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from dotenv import load_dotenv

if TYPE_CHECKING:
    from .models import Task

DEFAULT_CONFIG = {
    "workers": [
        {
            "name": "ivantha-worker-0",
            "ssh_host": "ivantha-worker-0",
            "metrics_url": "http://ivantha-worker-0.local:8085/metrics",
            "max_per_worker": 4,
            "max_cpu_temp_c": 90.0,
            "max_gpu_temp_c": 90.0,
        },
        {
            "name": "ivantha-worker-1",
            "ssh_host": "ivantha-worker-1",
            "metrics_url": "http://ivantha-worker-1.local:8085/metrics",
            "max_per_worker": 4,
            "max_cpu_temp_c": 90.0,
            "max_gpu_temp_c": 90.0,
        },
    ],
    "daemon": {
        "ui_host": "0.0.0.0",
        "ui_port": 8787,
        "poll_interval_s": 5,
        "reconcile_stale_hours": 24,
        "down_after_fails": 3,
        "ssh_probe_timeout_s": 3,
        "max_task_attempts": 3,
        # Retries triggered by detected hardware blips (thermal spike or
        # power-cap throttle correlated with the failure window) get this
        # separate budget. Each transient retry waits transient_retry_delay_s
        # rather than running through the exponential backoff. Set
        # max_transient_attempts to 0 to disable the smart classifier
        # entirely (failures fall back to the default retry path).
        "max_transient_attempts": 5,
        "transient_retry_delay_s": 30,
        "hw_anomaly_lookback_s": 60,
        "hw_anomaly_baseline_s": 3600,
        # Failure-pattern detector: emit a dashboard alert when N+ tasks in
        # the same campaign share the same `last_error` prefix. Set
        # threshold to 0 to disable.
        "failure_pattern_threshold": 3,
        "failure_pattern_prefix_len": 80,
        "failure_pattern_scan_interval_s": 30,
        "archive_after_days": 0,
        "archive_sweep_interval_s": 21600,
        "min_gpu_free_mb": 0,
        "min_disk_free_gb": 0.0,
        "fairness": "fifo",
        "priority_decay_per_hour": 0.0,
        "preemption_enabled": True,
        "preemption_min_gap": 5,
        "preemption_min_runtime_s": 60,
        # Active thermal relief — evict a running task when a worker exceeds
        # its per-worker ceiling + margin. See DaemonConfig for semantics.
        "thermal_eviction_enabled": True,
        "thermal_eviction_margin_c": 5.0,
        "thermal_eviction_min_runtime_s": 60,
        "thermal_eviction_cooldown_s": 120,
        "hook_timeout_s": 60.0,
        "wandb_poll_interval_s": 90,
        "retry": {
            "base_delay_s": 30.0,
            "max_delay_s": 900.0,
            "backoff_factor": 2.0,
            "jitter_pct": 0.2,
        },
        # Per-task disk-quota guard. The supervisor periodically probes
        # combined size of /tmp/odysseus/<task_id>.* on the remote worker.
        # ``hard_gb=0`` disables both checks. Soft fires a notification +
        # WARN log; hard SIGKILLs the task and abandons it without retry.
        "disk_quota": {
            "soft_gb": 10.0,
            "hard_gb": 20.0,
            "probe_every_n_ticks": 6,
            "probe_timeout_s": 10.0,
        },
    },
    "notifications": {
        "enabled": False,
        "from_address": "onboarding@resend.dev",
        "recipients": ["oshan.ivantha@gmail.com"],
        "dashboard_url": "http://mac.local:8787",
        "events": {
            "campaign_completed": True,
            "task_abandoned": False,
            "worker_down": False,
            "daemon_error": False,
            "drain_completed": True,
            "disk_quota_warning": True,
            "thermal_eviction": True,
        },
    },
    "metrics": {
        # Per-tick worker sampling into ~/.odysseus/metrics.sqlite, plus
        # per-task power/util attribution at supervisor finalize time.
        # Disabling stops new samples; existing rows are left in place so
        # historical accounting/sparklines remain queryable.
        "enabled": True,
        "retention_days": 30,
        # How often the daemon prunes samples older than retention_days.
        # Cheap (one DELETE) — but no point doing it on every tick.
        "prune_interval_s": 21600,
    },
    # Per-project overrides. Keys are free-form dicts; consumers (admission,
    # supervisor, hooks) read whichever sub-keys they care about. Recognized:
    #
    #   default_exclude_workers: list[str]      — admission constraint default.
    #   aux_conditions_device:   "cpu" | "gpu"  — exp-2 deadlock workaround.
    #   max_task_attempts:       int            — per-project override of the
    #                                              daemon-wide default; e.g.
    #                                              set to 1 for projects whose
    #                                              failures are deterministic
    #                                              (CUDA deadlocks etc) so
    #                                              retries don't waste compute.
    #   disk_quota:              dict            — per-project override of
    #                                              daemon.disk_quota; same
    #                                              shape (soft_gb, hard_gb).
    #   hooks: { on_start, on_success, on_failure } — shell-hook templates.
    #   progress:                                — drives the WandB-polled
    #                                              percent + ETA columns. The
    #                                              supervisor reads three keys:
    #     total_key:   str                       — path in run.config (dot-
    #                                              notation OK, e.g.
    #                                              "train.total_steps").
    #     step_key:    str = "_step"             — key in run.summary.
    #     runtime_key: str = "_runtime"          — key in run.summary; for ETA.
    #
    # Projects without a ``progress`` block render "—" and skip the API call.
    "projects": {
        "exp-3-foveated-vision": {"default_exclude_workers": ["ivantha-worker-0"]},
        "exp-2-progressive-sensory-development": {"aux_conditions_device": "cpu"},
    },
}


@dataclass
class WorkerConfig:
    name: str
    ssh_host: str
    metrics_url: str
    max_per_worker: int = 4
    tags: list[str] = field(default_factory=list)
    # Admission thermal ceilings. When a worker's live CPU or GPU temperature
    # is at/above its respective ceiling, the daemon stops admitting new
    # tasks onto it until it cools — running tasks are left alone so load
    # drains naturally as they finish.
    max_cpu_temp_c: float = 90.0
    max_gpu_temp_c: float = 90.0


@dataclass
class RetryConfig:
    base_delay_s: float = 30.0
    max_delay_s: float = 900.0
    backoff_factor: float = 2.0
    jitter_pct: float = 0.2


@dataclass
class DiskQuotaConfig:
    """Bounds on combined remote disk usage of a task's sidecar files.

    The supervisor probes :data:`~odysseus.ssh.REMOTE_WORK_DIR`/<task_id>.*
    on each worker. ``hard_gb == 0`` disables the check entirely.
    """

    soft_gb: float = 10.0
    hard_gb: float = 20.0
    probe_every_n_ticks: int = 6
    probe_timeout_s: float = 10.0

    @property
    def enabled(self) -> bool:
        return self.hard_gb > 0


@dataclass
class DaemonConfig:
    ui_host: str = "0.0.0.0"
    ui_port: int = 8787
    poll_interval_s: int = 5
    reconcile_stale_hours: int = 24
    down_after_fails: int = 3
    ssh_probe_timeout_s: int = 3
    max_task_attempts: int = 3
    # Smart hardware-blip retry budget — applied separately from the regular
    # max_task_attempts so a thermally-throttled CUDA-init failure doesn't
    # eat into the user's intended retry envelope. Set to 0 to disable.
    max_transient_attempts: int = 5
    # Fixed delay between hardware-blip retries (seconds). Short by design:
    # the worker just stabilised, so waiting on exponential backoff only
    # delays the resumption.
    transient_retry_delay_s: int = 30
    # Window the supervisor inspects for anomaly correlation.
    hw_anomaly_lookback_s: int = 60
    # Wider window the supervisor uses to derive the worker's "normal"
    # thermal/power profile against which the lookback is compared.
    hw_anomaly_baseline_s: int = 3600
    # Failure-pattern detector — see daemon._maybe_scan_failure_patterns.
    # Set threshold to 0 to disable scanning entirely.
    failure_pattern_threshold: int = 3
    failure_pattern_prefix_len: int = 80
    failure_pattern_scan_interval_s: int = 30
    # Archive done/failed tasks + logs older than this many days; 0 = disabled.
    archive_after_days: int = 0
    # Seconds between archive sweeps in the daemon. Default 6h.
    archive_sweep_interval_s: int = 21600
    # Require this many MB of free VRAM on a worker before admitting a task
    # (global gate). 0 = disabled. Fails open when metrics are missing.
    min_gpu_free_mb: int = 0
    # Require at least this many GB free on the Mac filesystem hosting
    # ODYSSEUS_HOME before admitting new tasks. Running tasks keep going —
    # this only gates new admissions. 0 disables the gate.
    min_disk_free_gb: float = 0.0
    # Scheduling fairness. "fifo" (default) = strictly highest-priority-first,
    # ties by created_at. "weighted_rr" = within the highest priority tier
    # (still tier-respecting), prefer tasks from the project with the fewest
    # currently-running tasks.
    fairness: str = "fifo"
    # Age-based priority decay. A queued task's *effective* priority is
    # task.priority + floor(age_hours * priority_decay_per_hour). 0 = off.
    # Prevents forever-queued tasks when new higher-priority work keeps
    # arriving.
    priority_decay_per_hour: float = 0.0
    # Preemption: if a queued task's effective priority exceeds a running
    # task's priority by >= preemption_min_gap, SIGTERM the running task and
    # requeue it so the higher-priority work can start on the freed slot.
    # Safe only because thesis seed runners are idempotent (skip completed
    # results.json). Enabled by default.
    preemption_enabled: bool = True
    preemption_min_gap: int = 5
    preemption_min_runtime_s: int = 60
    # Active thermal relief. The admission gate (max_{cpu,gpu}_temp_c, on each
    # WorkerConfig) already blocks *new* tasks on an over-ceiling worker. When
    # a worker keeps climbing past ceiling + thermal_eviction_margin_c despite
    # that, the daemon SIGTERM-and-requeues one running task per tick to shed
    # load and let the box cool — covering CPU and GPU symmetrically. The
    # margin keeps this a strict second stage above admission-throttling, so
    # the gentle "block new, let running drain" band is preserved. Enabled by
    # default; set thermal_eviction_enabled to false to fall back to
    # admission-only protection.
    thermal_eviction_enabled: bool = True
    thermal_eviction_margin_c: float = 5.0
    # Tasks running for less than this are immune (anti-thrash; don't kill a
    # task that just started and hasn't had a chance to checkpoint).
    thermal_eviction_min_runtime_s: int = 60
    # Per-worker wait after an eviction before another is allowed, giving the
    # shed load time to actually reduce temperature instead of evicting every
    # task on the worker over successive ticks.
    thermal_eviction_cooldown_s: int = 120
    # Hard timeout (seconds) for each project lifecycle hook. Hooks run on the
    # Mac in a small background pool and never block the tick, but a runaway
    # script still needs a ceiling.
    hook_timeout_s: float = 60.0
    # Cadence at which each running task's supervisor polls the WandB API for
    # the run's current step / runtime, when the project declares a
    # ``progress`` config block (see Config.projects below). Independent of
    # ``poll_interval_s`` (which paces the SSH exit-probe). Free-tier WandB
    # rate limits ~200 req/hr/IP — 90s × 8 concurrent tasks = ~320/hr, well
    # under the limit while keeping the dashboard fresh enough to be useful.
    wandb_poll_interval_s: int = 90
    retry: RetryConfig = field(default_factory=RetryConfig)
    disk_quota: DiskQuotaConfig = field(default_factory=DiskQuotaConfig)


@dataclass
class NotificationsConfig:
    enabled: bool = False
    from_address: str = "onboarding@resend.dev"
    recipients: list[str] = field(default_factory=list)
    dashboard_url: str = "http://mac.local:8787"
    events: dict[str, bool] = field(default_factory=dict)
    # Populated from ~/.odysseus/.env — never persisted to YAML.
    resend_api_key: str | None = None

    def event_enabled(self, event: str) -> bool:
        return bool(self.events.get(event, False))

    def ready(self) -> bool:
        """True when we have enough config to actually send an email."""
        return bool(self.enabled and self.resend_api_key and self.recipients)


@dataclass
class MetricsConfig:
    """SQLite-backed worker-sample store + per-task accounting."""

    enabled: bool = True
    retention_days: int = 30
    prune_interval_s: int = 21600


@dataclass
class Config:
    workers: list[WorkerConfig]
    daemon: DaemonConfig
    notifications: NotificationsConfig = field(default_factory=NotificationsConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    projects: dict[str, dict[str, Any]] = field(default_factory=dict)

    def worker(self, name: str) -> WorkerConfig | None:
        return next((w for w in self.workers if w.name == name), None)

    def project(self, name: str) -> dict[str, Any]:
        return self.projects.get(name, {})

    def disk_quota_for(self, task: Task) -> "DiskQuotaConfig":
        """Resolve the effective disk-quota config for ``task``.

        Per-project ``projects.<name>.disk_quota`` keys override the
        daemon-wide defaults; missing keys fall back to the daemon block.
        """
        proj = self.project(task.project)
        override = proj.get("disk_quota") if isinstance(proj, dict) else None
        if not isinstance(override, dict):
            return self.daemon.disk_quota
        base = self.daemon.disk_quota
        return DiskQuotaConfig(
            soft_gb=float(override.get("soft_gb", base.soft_gb)),
            hard_gb=float(override.get("hard_gb", base.hard_gb)),
            probe_every_n_ticks=int(override.get("probe_every_n_ticks", base.probe_every_n_ticks)),
            probe_timeout_s=float(override.get("probe_timeout_s", base.probe_timeout_s)),
        )

    def max_attempts_for(self, task: Task) -> int:
        """Resolve the effective ``max_task_attempts`` for ``task``.

        Per-project ``projects.<name>.max_task_attempts`` wins over the
        daemon-wide default. Used by both the supervisor's finalize path and
        the daemon's orphan-sweep path so the cap is consistent.
        """
        proj = self.project(task.project)
        override = proj.get("max_task_attempts")
        if override is None:
            return int(self.daemon.max_task_attempts)
        try:
            return int(override)
        except (TypeError, ValueError):
            return int(self.daemon.max_task_attempts)


def home_dir() -> Path:
    return Path(os.environ.get("ODYSSEUS_HOME", str(Path.home() / ".odysseus")))


def queue_root() -> Path:
    return home_dir() / "queue"


def config_path() -> Path:
    return home_dir() / "config.yaml"


def env_path() -> Path:
    return home_dir() / ".env"


def _load_env() -> None:
    """Load ODYSSEUS_HOME/.env into os.environ if present.

    ``override=False`` means an existing env var (e.g. set by launchd) wins over
    the .env file, which matches standard dotenv behaviour.
    """
    path = env_path()
    if path.exists():
        load_dotenv(path, override=False)


def load_config() -> Config:
    _load_env()
    path = config_path()
    if path.exists():
        raw = yaml.safe_load(path.read_text()) or {}
    else:
        raw = {}
    merged = _merge(DEFAULT_CONFIG, raw)
    daemon_raw = dict(merged["daemon"])
    retry_raw = daemon_raw.pop("retry", {}) or {}
    disk_quota_raw = daemon_raw.pop("disk_quota", {}) or {}
    daemon = DaemonConfig(
        **daemon_raw,
        retry=RetryConfig(**retry_raw),
        disk_quota=DiskQuotaConfig(**disk_quota_raw),
    )

    notif_raw = dict(merged.get("notifications", {}))
    # Strip any resend_api_key that may have leaked into YAML — secrets only
    # come from the .env path.
    notif_raw.pop("resend_api_key", None)
    notifications = NotificationsConfig(
        **notif_raw,
        resend_api_key=os.environ.get("RESEND_API_KEY"),
    )

    metrics_raw = dict(merged.get("metrics", {}))
    metrics = MetricsConfig(**metrics_raw)

    return Config(
        workers=[WorkerConfig(**w) for w in merged["workers"]],
        daemon=daemon,
        notifications=notifications,
        metrics=metrics,
        projects=merged.get("projects", {}),
    )


def ensure_home() -> None:
    home = home_dir()
    home.mkdir(parents=True, exist_ok=True)
    (home / "logs").mkdir(exist_ok=True)
    queue_root().mkdir(exist_ok=True)
    if not config_path().exists():
        config_path().write_text(yaml.safe_dump(DEFAULT_CONFIG, sort_keys=False))


def save_notifications(notif: NotificationsConfig) -> None:
    """Persist the notifications section back to config.yaml.

    Reads the raw YAML, mutates only the ``notifications`` block (so any
    hand-edited sections like ``projects`` are preserved byte-for-byte apart
    from pyyaml's round-trip), and writes atomically via tmp + rename.
    The ``resend_api_key`` is intentionally never written.
    """
    path = config_path()
    raw = yaml.safe_load(path.read_text()) if path.exists() else {}
    if not isinstance(raw, dict):
        raw = {}
    raw["notifications"] = {
        "enabled": notif.enabled,
        "from_address": notif.from_address,
        "recipients": list(notif.recipients),
        "dashboard_url": notif.dashboard_url,
        "events": dict(notif.events),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(yaml.safe_dump(raw, sort_keys=False))
    os.replace(tmp, path)


def save_worker_settings(workers: list[WorkerConfig]) -> None:
    """Persist per-worker tunables (slots + thermal ceilings) to config.yaml.

    Updates ``max_per_worker``, ``max_cpu_temp_c``, and ``max_gpu_temp_c`` for
    each worker in ``workers``, matched by ``name``. All other fields on each
    worker entry (``ssh_host``, ``metrics_url``, ``tags``, any hand-edited
    keys) and all other top-level sections are left intact. Workers present
    in-memory but absent from the YAML are appended with a minimal entry.
    Atomic tmp + rename write, same pattern as save_notifications.
    """
    path = config_path()
    raw = yaml.safe_load(path.read_text()) if path.exists() else {}
    if not isinstance(raw, dict):
        raw = {}
    existing = raw.get("workers")
    if not isinstance(existing, list):
        existing = []
    by_name = {w.get("name"): w for w in existing if isinstance(w, dict)}
    for w in workers:
        entry = by_name.get(w.name)
        if entry is None:
            entry = {
                "name": w.name,
                "ssh_host": w.ssh_host,
                "metrics_url": w.metrics_url,
            }
            existing.append(entry)
            by_name[w.name] = entry
        entry["max_per_worker"] = int(w.max_per_worker)
        entry["max_cpu_temp_c"] = float(w.max_cpu_temp_c)
        entry["max_gpu_temp_c"] = float(w.max_gpu_temp_c)
    raw["workers"] = existing
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(yaml.safe_dump(raw, sort_keys=False))
    os.replace(tmp, path)


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out
