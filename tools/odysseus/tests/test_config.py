"""Tests for config.load_config() around the new notifications section."""

from __future__ import annotations

from pathlib import Path

import yaml

from odysseus import config as cfg


def test_load_config_reads_resend_key_from_env_file(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    monkeypatch.delenv("RESEND_API_KEY", raising=False)
    cfg.ensure_home()
    (tmp_path / ".env").write_text("RESEND_API_KEY=re_from_dotenv\n")

    loaded = cfg.load_config()

    assert loaded.notifications.resend_api_key == "re_from_dotenv"


def test_load_config_without_env_file_has_no_key(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    monkeypatch.delenv("RESEND_API_KEY", raising=False)
    cfg.ensure_home()

    loaded = cfg.load_config()
    assert loaded.notifications.resend_api_key is None
    # Defaults: disabled, but campaign_completed toggle on so the UI shows the
    # sensible default.
    assert loaded.notifications.enabled is False
    assert loaded.notifications.events["campaign_completed"] is True


def test_load_config_never_persists_api_key_back_to_yaml(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    monkeypatch.setenv("RESEND_API_KEY", "re_secret")
    cfg.ensure_home()
    loaded = cfg.load_config()

    cfg.save_notifications(loaded.notifications)
    raw = yaml.safe_load((tmp_path / "config.yaml").read_text())
    assert "resend_api_key" not in raw["notifications"]


def test_save_notifications_round_trips_events(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    monkeypatch.delenv("RESEND_API_KEY", raising=False)
    cfg.ensure_home()

    loaded = cfg.load_config()
    loaded.notifications.enabled = True
    loaded.notifications.events = {
        "campaign_completed": True,
        "task_abandoned": True,
        "worker_down": False,
        "daemon_error": False,
    }
    loaded.notifications.recipients = ["oshan@example.com", "ops@example.com"]
    cfg.save_notifications(loaded.notifications)

    reloaded = cfg.load_config()
    assert reloaded.notifications.enabled is True
    assert reloaded.notifications.events["task_abandoned"] is True
    assert reloaded.notifications.recipients == ["oshan@example.com", "ops@example.com"]


def test_save_notifications_preserves_unrelated_yaml_sections(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    monkeypatch.delenv("RESEND_API_KEY", raising=False)
    cfg.ensure_home()
    path = cfg.config_path()
    raw = yaml.safe_load(path.read_text())
    raw["projects"]["my-custom-exp"] = {"default_exclude_workers": ["w1"]}
    path.write_text(yaml.safe_dump(raw, sort_keys=False))

    loaded = cfg.load_config()
    loaded.notifications.enabled = True
    cfg.save_notifications(loaded.notifications)

    after = yaml.safe_load(path.read_text())
    assert after["projects"]["my-custom-exp"] == {"default_exclude_workers": ["w1"]}


def test_save_worker_settings_round_trips(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()

    loaded = cfg.load_config()
    loaded.workers[0].max_per_worker = 3
    loaded.workers[0].max_cpu_temp_c = 83.5
    loaded.workers[0].max_gpu_temp_c = 80.0
    loaded.workers[1].max_per_worker = 6
    cfg.save_worker_settings(loaded.workers)

    reloaded = cfg.load_config()
    assert reloaded.workers[0].max_per_worker == 3
    assert reloaded.workers[0].max_cpu_temp_c == 83.5
    assert reloaded.workers[0].max_gpu_temp_c == 80.0
    assert reloaded.workers[1].max_per_worker == 6
    # Defaults for untouched thermal fields on worker[1] should still round-trip.
    assert reloaded.workers[1].max_cpu_temp_c == 90.0


def test_save_worker_settings_preserves_other_worker_fields(tmp_path: Path, monkeypatch):
    """Hand-edited keys on a worker entry (e.g. tags) must survive a save."""
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    path = cfg.config_path()

    raw = yaml.safe_load(path.read_text())
    raw["workers"][0]["tags"] = ["hot-gpu", "lab-A"]
    path.write_text(yaml.safe_dump(raw, sort_keys=False))

    loaded = cfg.load_config()
    loaded.workers[0].max_cpu_temp_c = 85.0
    cfg.save_worker_settings(loaded.workers)

    after = yaml.safe_load(path.read_text())
    assert after["workers"][0]["tags"] == ["hot-gpu", "lab-A"]
    assert after["workers"][0]["max_cpu_temp_c"] == 85.0
    # And ssh_host / metrics_url stay intact too.
    assert after["workers"][0]["ssh_host"] == "ivantha-worker-0"
    assert after["workers"][0]["metrics_url"] == "http://ivantha-worker-0.local:8085/metrics"


def test_save_worker_settings_preserves_unrelated_sections(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    path = cfg.config_path()

    raw = yaml.safe_load(path.read_text())
    raw["projects"]["custom-exp"] = {"default_exclude_workers": ["ivantha-worker-0"]}
    raw["notifications"]["enabled"] = True
    path.write_text(yaml.safe_dump(raw, sort_keys=False))

    loaded = cfg.load_config()
    loaded.workers[0].max_per_worker = 3
    cfg.save_worker_settings(loaded.workers)

    after = yaml.safe_load(path.read_text())
    assert after["projects"]["custom-exp"] == {"default_exclude_workers": ["ivantha-worker-0"]}
    assert after["notifications"]["enabled"] is True


def test_max_attempts_for_falls_back_to_daemon_default(tmp_path: Path, monkeypatch):
    from odysseus.models import Task

    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    loaded = cfg.load_config()
    loaded.daemon.max_task_attempts = 4

    t = Task.new(project="exp-99-novel", command="echo hi")
    assert loaded.max_attempts_for(t) == 4


def test_max_attempts_for_uses_per_project_override(tmp_path: Path, monkeypatch):
    from odysseus.models import Task

    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    path = cfg.config_path()
    raw = yaml.safe_load(path.read_text())
    raw["projects"].setdefault("exp-2-progressive-sensory-development", {})["max_task_attempts"] = 1
    path.write_text(yaml.safe_dump(raw, sort_keys=False))

    loaded = cfg.load_config()
    assert loaded.daemon.max_task_attempts == 3  # default unchanged

    t_overridden = Task.new(project="exp-2-progressive-sensory-development", command="echo hi")
    t_default = Task.new(project="exp-3-foveated-vision", command="echo hi")
    assert loaded.max_attempts_for(t_overridden) == 1
    assert loaded.max_attempts_for(t_default) == 3


def test_max_attempts_for_ignores_garbage_override(tmp_path: Path, monkeypatch):
    """A non-int override falls back to the daemon default rather than raising."""
    from odysseus.models import Task

    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    path = cfg.config_path()
    raw = yaml.safe_load(path.read_text())
    raw["projects"].setdefault("exp-7-foveated-world-model", {})["max_task_attempts"] = "oops"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))

    loaded = cfg.load_config()
    t = Task.new(project="exp-7-foveated-world-model", command="echo hi")
    assert loaded.max_attempts_for(t) == loaded.daemon.max_task_attempts
