from __future__ import annotations

from pathlib import Path

import yaml

from odysseus import config as cfg
from odysseus.daemon import Daemon
from odysseus.models import WorkerHealth
from odysseus.queue import Queue


def _write_config(path: Path, **overrides) -> None:
    base = dict(cfg.DEFAULT_CONFIG)
    base.update(overrides)
    path.write_text(yaml.safe_dump(base, sort_keys=False))


def _make(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    return Queue(cfg.queue_root())


def test_reload_applies_safe_daemon_fields(tmp_path, monkeypatch, capsys):
    q = _make(tmp_path, monkeypatch)
    config = cfg.load_config()
    daemon = Daemon(config, q)
    assert daemon.cfg.daemon.poll_interval_s == 5

    overrides = {
        "daemon": {
            **cfg.DEFAULT_CONFIG["daemon"],
            "poll_interval_s": 2,
            "down_after_fails": 7,
        }
    }
    _write_config(tmp_path / "config.yaml", **overrides)
    summary = daemon.reload_config()

    assert daemon.cfg.daemon.poll_interval_s == 2
    assert daemon.cfg.daemon.down_after_fails == 7
    assert any("poll_interval_s 5->2" in c for c in summary["changes"])
    assert any("down_after_fails 3->7" in c for c in summary["changes"])


def test_reload_applies_thermal_and_preemption_knobs(tmp_path, monkeypatch):
    """The thermal-eviction knobs hot-reload, and so do the preemption knobs
    (previously documented as reloadable but omitted from the copy loop)."""
    q = _make(tmp_path, monkeypatch)
    daemon = Daemon(cfg.load_config(), q)
    assert daemon.cfg.daemon.thermal_eviction_enabled is True
    assert daemon.cfg.daemon.thermal_eviction_margin_c == 5.0
    assert daemon.cfg.daemon.preemption_min_gap == 5

    overrides = {
        "daemon": {
            **cfg.DEFAULT_CONFIG["daemon"],
            "thermal_eviction_enabled": False,
            "thermal_eviction_margin_c": 8.0,
            "thermal_eviction_min_runtime_s": 120,
            "thermal_eviction_cooldown_s": 300,
            "preemption_enabled": False,
            "preemption_min_gap": 9,
            "preemption_min_runtime_s": 90,
        }
    }
    _write_config(tmp_path / "config.yaml", **overrides)
    daemon.reload_config()

    d = daemon.cfg.daemon
    assert d.thermal_eviction_enabled is False
    assert d.thermal_eviction_margin_c == 8.0
    assert d.thermal_eviction_min_runtime_s == 120
    assert d.thermal_eviction_cooldown_s == 300
    assert d.preemption_enabled is False
    assert d.preemption_min_gap == 9
    assert d.preemption_min_runtime_s == 90


def test_reload_skips_ui_port_with_warning(tmp_path, monkeypatch, capsys):
    q = _make(tmp_path, monkeypatch)
    config = cfg.load_config()
    daemon = Daemon(config, q)
    original_port = daemon.cfg.daemon.ui_port

    overrides = {
        "daemon": {
            **cfg.DEFAULT_CONFIG["daemon"],
            "ui_port": 9999,
        }
    }
    _write_config(tmp_path / "config.yaml", **overrides)
    summary = daemon.reload_config()

    # Port does not change; skipped list records the reason.
    assert daemon.cfg.daemon.ui_port == original_port
    assert any("ui_port" in s for s in summary["skipped"])


def test_reload_adds_new_worker(tmp_path, monkeypatch):
    q = _make(tmp_path, monkeypatch)
    config = cfg.load_config()
    daemon = Daemon(config, q)
    assert "ivantha-worker-2" not in daemon.worker_health

    overrides = {
        "workers": cfg.DEFAULT_CONFIG["workers"]
        + [
            {
                "name": "ivantha-worker-2",
                "ssh_host": "ivantha-worker-2",
                "metrics_url": "http://ivantha-worker-2.local:8085/metrics",
                "max_per_worker": 2,
            }
        ]
    }
    _write_config(tmp_path / "config.yaml", **overrides)
    daemon.reload_config()

    assert daemon.worker_health["ivantha-worker-2"] == WorkerHealth.UP
    assert daemon.consecutive_fails["ivantha-worker-2"] == 0


def test_reload_applies_per_worker_thermal_ceilings(tmp_path, monkeypatch):
    q = _make(tmp_path, monkeypatch)
    config = cfg.load_config()
    daemon = Daemon(config, q)
    # Defaults from DEFAULT_CONFIG.
    worker0 = daemon.cfg.worker("ivantha-worker-0")
    assert worker0 is not None
    assert worker0.max_cpu_temp_c == 90.0
    assert worker0.max_gpu_temp_c == 90.0

    # Override only worker-0's ceilings and reload.
    new_workers = []
    for w in cfg.DEFAULT_CONFIG["workers"]:
        entry = dict(w)
        if entry["name"] == "ivantha-worker-0":
            entry["max_cpu_temp_c"] = 80.0
            entry["max_gpu_temp_c"] = 75.0
        new_workers.append(entry)
    _write_config(tmp_path / "config.yaml", workers=new_workers)
    daemon.reload_config()

    reloaded = daemon.cfg.worker("ivantha-worker-0")
    assert reloaded is not None
    assert reloaded.max_cpu_temp_c == 80.0
    assert reloaded.max_gpu_temp_c == 75.0
    # Worker-1 untouched — still uses defaults.
    worker1 = daemon.cfg.worker("ivantha-worker-1")
    assert worker1 is not None
    assert worker1.max_cpu_temp_c == 90.0
    assert worker1.max_gpu_temp_c == 90.0


def test_reload_does_not_touch_running(tmp_path, monkeypatch):
    from types import SimpleNamespace

    q = _make(tmp_path, monkeypatch)
    config = cfg.load_config()
    daemon = Daemon(config, q)
    sentinel = SimpleNamespace(worker="ivantha-worker-0")
    daemon.running["sentinel"] = sentinel  # type: ignore[assignment]
    overrides = {
        "daemon": {**cfg.DEFAULT_CONFIG["daemon"], "poll_interval_s": 8},
    }
    _write_config(tmp_path / "config.yaml", **overrides)
    daemon.reload_config()
    assert daemon.running["sentinel"] is sentinel


def test_reload_picks_up_per_project_max_attempts(tmp_path, monkeypatch):
    """SIGHUP-style reload propagates a new per-project max_task_attempts."""
    from odysseus.models import Task

    q = _make(tmp_path, monkeypatch)
    config = cfg.load_config()
    daemon = Daemon(config, q)
    t = Task.new(project="exp-2-progressive-sensory-development", command="echo hi")
    # Default before override = global daemon default (3).
    assert daemon.cfg.max_attempts_for(t) == 3

    overrides = {
        "projects": {
            "exp-2-progressive-sensory-development": {
                "aux_conditions_device": "cpu",
                "max_task_attempts": 1,
            }
        }
    }
    _write_config(tmp_path / "config.yaml", **overrides)
    summary = daemon.reload_config()

    assert "projects" in summary["changes"]
    assert daemon.cfg.max_attempts_for(t) == 1


def test_tick_consumes_hup_flag(tmp_path, monkeypatch):
    q = _make(tmp_path, monkeypatch)
    config = cfg.load_config()
    daemon = Daemon(config, q)
    calls = []
    daemon.reload_config = lambda: calls.append(True) or {"changes": [], "skipped": []}
    # Stub out the expensive parts of tick so the test stays focused.
    daemon._reap = lambda: None
    daemon._probe = None  # type: ignore[assignment]

    async def _noop():
        return set()

    daemon._probe = _noop  # type: ignore[assignment]
    daemon._orphan_sweep = lambda: None
    daemon._admit = lambda: None

    daemon._request_hup()
    assert daemon._hup_requested is True
    daemon.tick()
    assert calls == [True]
    assert daemon._hup_requested is False
