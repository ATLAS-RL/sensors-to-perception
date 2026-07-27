"""Tests for {{secret:NAME}} placeholder resolution."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from odysseus import config as cfg
from odysseus import secrets as secrets_mod
from odysseus.daemon import Daemon
from odysseus.models import Task
from odysseus.queue import Queue
from odysseus.secrets import MissingSecretError, placeholders, substitute


def test_placeholders_returns_every_name_in_order():
    s = "run --key={{secret:WANDB}} --host={{secret:HOST}} --again={{secret:WANDB}}"
    assert placeholders(s) == ["WANDB", "HOST", "WANDB"]


def test_substitute_uses_env_when_available(monkeypatch):
    monkeypatch.setenv("MYTOKEN", "abc123")
    out = substitute("echo {{secret:MYTOKEN}}")
    assert out == "echo abc123"


def test_substitute_deduplicates_lookups(monkeypatch):
    monkeypatch.setenv("ONLYTOKEN", "XX")
    called = []
    original = secrets_mod.resolve

    def _tracked(name: str):
        called.append(name)
        return original(name)

    monkeypatch.setattr(secrets_mod, "resolve", _tracked)
    out = substitute("a {{secret:ONLYTOKEN}} b {{secret:ONLYTOKEN}} c")
    assert out == "a XX b XX c"
    assert called == ["ONLYTOKEN"]  # resolved once, reused once


def test_substitute_falls_back_to_keychain(monkeypatch):
    # Env miss, Keychain hit.
    monkeypatch.delenv("FROMCHAIN", raising=False)

    def _fake_run(argv, **kwargs):
        assert argv[0] == "security"
        assert "odysseus-FROMCHAIN" in argv
        return SimpleNamespace(returncode=0, stdout="chain-value\n", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    out = substitute("x={{secret:FROMCHAIN}}")
    assert out == "x=chain-value"


def test_substitute_raises_on_missing(monkeypatch):
    monkeypatch.delenv("NOPE", raising=False)

    def _fake_run(argv, **kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="not found")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    with pytest.raises(MissingSecretError) as exc:
        substitute("x={{secret:NOPE}}")
    assert "NOPE" in str(exc.value)


def test_substitute_lists_every_missing_name(monkeypatch):
    for n in ("A", "B", "C"):
        monkeypatch.delenv(n, raising=False)

    def _fake_run(argv, **kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    with pytest.raises(MissingSecretError) as exc:
        substitute("{{secret:A}} {{secret:B}} {{secret:C}}")
    assert set(exc.value.names) == {"A", "B", "C"}


def test_start_claims_and_preserves_yaml_placeholder(tmp_path, monkeypatch):
    """Post-Commit-3: daemon `_start` only probes secret resolution (so a
    missing-secret abandon doesn't burn a supervisor spawn) and then
    delegates to a detached supervisor. The secret's actual resolution
    happens inside the supervisor process — the daemon must not persist
    the resolved form anywhere.
    """
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    monkeypatch.setenv("MY_SECRET", "s3cret")
    cfg.ensure_home()
    config = cfg.load_config()
    q = Queue(cfg.queue_root())
    daemon = Daemon(config, q)

    t = Task.new(
        project="p",
        command="echo {{secret:MY_SECRET}}",
        task_id="sec_task",
    )
    q.enqueue(t)

    # Stub spawn_supervisor so no child process is forked.
    from odysseus import supervisor as supervisor_mod

    spawned = []
    monkeypatch.setattr(
        supervisor_mod,
        "spawn_supervisor",
        lambda task_id, **kw: (spawned.append(task_id), SimpleNamespace(pid=0))[1],
    )

    daemon._start(t, ssh_host="w0", worker_name="w0")

    # Task claimed and handed off to the supervisor.
    assert spawned == ["sec_task"]

    # YAML on disk retains the placeholder — the daemon never resolved the
    # secret into persistent state. (Supervisor re-resolves at run time.)
    running_yaml = q.running / f"{t.id}.yaml"
    assert "{{secret:MY_SECRET}}" in running_yaml.read_text()
    assert "s3cret" not in running_yaml.read_text()


def test_start_abandons_when_secret_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    monkeypatch.delenv("NOTHERE", raising=False)
    cfg.ensure_home()
    config = cfg.load_config()
    q = Queue(cfg.queue_root())
    daemon = Daemon(config, q)

    # Keychain miss too.
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=1, stdout="", stderr=""),
    )

    t = Task.new(
        project="p",
        command="echo {{secret:NOTHERE}}",
        task_id="needs_secret",
    )
    q.enqueue(t)

    spawn_called = []
    from odysseus import supervisor as supervisor_mod

    monkeypatch.setattr(
        supervisor_mod,
        "spawn_supervisor",
        lambda task_id, **kw: spawn_called.append(task_id),
    )
    daemon._start(t, ssh_host="w0", worker_name="w0")

    assert spawn_called == [], "task with unresolved secret must not spawn a supervisor"
    # Task landed in failed/ with a failure_reason.
    assert q.where(t.id).value == "failed"
    failed_yaml = q.failed / f"{t.id}.yaml"
    text = failed_yaml.read_text()
    assert "unresolved secret" in text
    assert "NOTHERE" in text


def test_substitute_is_noop_when_no_placeholders():
    assert substitute("echo hello") == "echo hello"
