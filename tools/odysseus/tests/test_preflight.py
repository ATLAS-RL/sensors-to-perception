"""Pre-flight enqueue validation: SSH probe + CLI integration."""

from __future__ import annotations

import json
import subprocess

from odysseus import preflight
from odysseus.config import WorkerConfig
from odysseus.ssh import build_validate_command


def _w(name="w0"):
    return WorkerConfig(
        name=name,
        ssh_host=name,
        metrics_url=f"http://{name}:8085/metrics",
    )


# ---------- ssh.build_validate_command shape ----------


def test_build_validate_command_includes_project_and_cmd_quoted():
    argv = build_validate_command("w0", "exp-2", ".venv/bin/python run.py seed=0")
    assert argv[0] == "ssh"
    assert "w0" in argv
    # The whole inner remote string is the last argv token (quoted by _ssh_bash).
    inner = argv[-1]
    assert "exp-2" in inner
    assert "run.py" in inner
    # Must reference /home/ivantha/projects/<project> for cwd check.
    assert "/home/ivantha/projects/" in inner


# ---------- preflight.validate behaviour ----------


def _fake_proc(stdout, returncode=0):
    class _R:
        pass

    r = _R()
    r.stdout = stdout
    r.stderr = ""
    r.returncode = returncode
    return r


def test_validate_returns_passed_when_all_checks_ok(monkeypatch):
    payload = json.dumps(
        {
            "cwd": True,
            "script": True,
            "venv": True,
            "syntax": True,
            "script_path": "scripts/run.py",
        }
    )

    def _run(_argv, **_kw):
        return _fake_proc(payload + "\n")

    monkeypatch.setattr(preflight.subprocess, "run", _run)
    result = preflight.validate("exp-x", ".venv/bin/python scripts/run.py", [_w()])
    assert result.passed is True
    assert result.worker_used == "w0"
    assert result.errors == []


def test_validate_collects_per_check_errors(monkeypatch):
    payload = json.dumps(
        {"cwd": True, "script": False, "venv": False, "syntax": True, "script_path": "missing.py"}
    )

    def _run(_argv, **_kw):
        return _fake_proc(payload + "\n")

    monkeypatch.setattr(preflight.subprocess, "run", _run)
    result = preflight.validate("exp-x", ".venv/bin/python missing.py", [_w()])
    assert result.passed is False
    assert any("script not found" in e for e in result.errors)
    assert any(".venv directory missing" in e for e in result.errors)


def test_validate_reports_missing_cwd(monkeypatch):
    payload = json.dumps(
        {"cwd": False, "script": False, "venv": False, "syntax": False, "script_path": ""}
    )

    def _run(_argv, **_kw):
        return _fake_proc(payload + "\n")

    monkeypatch.setattr(preflight.subprocess, "run", _run)
    result = preflight.validate("exp-x", ".venv/bin/python r.py", [_w()])
    assert result.passed is False
    assert any("project directory missing" in e for e in result.errors)


def test_validate_falls_through_to_next_worker_on_timeout(monkeypatch):
    payload = json.dumps(
        {"cwd": True, "script": True, "venv": True, "syntax": True, "script_path": "r.py"}
    )
    seen: list[str] = []

    def _run(argv, **_kw):
        host = argv[argv.index("ssh") + 3]  # ssh -o BatchMode=yes <host> ...
        seen.append(host)
        if host == "w0":
            raise subprocess.TimeoutExpired(argv, 5.0)
        return _fake_proc(payload + "\n")

    monkeypatch.setattr(preflight.subprocess, "run", _run)
    result = preflight.validate("exp-x", "r.py", [_w("w0"), _w("w1")])
    assert result.passed is True
    assert result.worker_used == "w1"
    assert seen == ["w0", "w1"]


def test_validate_no_reachable_worker_falls_through(monkeypatch):
    def _run(argv, **_kw):
        raise subprocess.TimeoutExpired(argv, 5.0)

    monkeypatch.setattr(preflight.subprocess, "run", _run)
    result = preflight.validate("exp-x", "r.py", [_w("w0"), _w("w1")])
    assert result.no_reachable_worker is True
    assert result.passed is False  # convenience-passed only when a worker answered


def test_validate_no_candidates_returns_no_reachable():
    result = preflight.validate("exp-x", "r.py", [])
    assert result.no_reachable_worker is True


def test_validate_handles_garbage_stdout(monkeypatch):
    def _run(_argv, **_kw):
        return _fake_proc("not-json-at-all\n")

    monkeypatch.setattr(preflight.subprocess, "run", _run)
    result = preflight.validate("exp-x", "r.py", [_w()])
    # Couldn't parse → falls through to the next candidate (none) → no reachable.
    assert result.no_reachable_worker is True


def test_candidate_workers_excludes_by_name():
    workers = [_w("w0"), _w("w1"), _w("w2")]
    out = preflight.candidate_workers(workers, exclude=["w1"])
    assert [w.name for w in out] == ["w0", "w2"]


def test_candidate_workers_excludes_by_ssh_host():
    workers = [_w("w0"), _w("w1")]
    out = preflight.candidate_workers(workers, exclude=["w1"])  # name == ssh_host here
    assert [w.name for w in out] == ["w0"]


def test_candidate_workers_no_exclude_returns_all():
    workers = [_w("w0"), _w("w1")]
    assert preflight.candidate_workers(workers) == workers
