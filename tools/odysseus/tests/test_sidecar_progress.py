"""Unit tests for odysseus.sidecar_progress.

Covers parsing, path derivation, and payload validation. The SSH-cat path
is exercised via subprocess monkeypatching — we don't shell out in unit
tests.
"""

from __future__ import annotations

import json
from pathlib import PurePosixPath
from typing import Any

import pytest

from odysseus import sidecar_progress
from odysseus.wandb_progress import Progress

# ---------------------------------------------------------------------------
# parse_output_dir
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "command, expected",
    [
        ("python run.py --output-dir runs/foo --seed 1", "runs/foo"),
        ("python run.py --output-dir=runs/foo --seed 1", "runs/foo"),
        ("python run.py --output_dir runs/foo --seed 1", "runs/foo"),
        ("python run.py --output_dir=runs/foo", "runs/foo"),
        ("python run.py --output-dir /abs/path --seed 1", "/abs/path"),
        ("python run.py --output-dir 'runs/foo' --seed 1", "runs/foo"),
        ('python run.py --output-dir "runs/foo" --seed 1', "runs/foo"),
        ("python run.py --seed 1", None),
        ("", None),
    ],
)
def test_parse_output_dir(command: str, expected: str | None) -> None:
    out = sidecar_progress.parse_output_dir(command)
    if expected is None:
        assert out is None
    else:
        assert out == PurePosixPath(expected)


# ---------------------------------------------------------------------------
# progress_path_for
# ---------------------------------------------------------------------------


def test_progress_path_relative_resolves_against_project_dir() -> None:
    cmd = "uv run python scripts/run.py --output-dir runs/2026-04-30/seeds/sample"
    path = sidecar_progress.progress_path_for(cmd, project="exp-1-foo")
    assert path == PurePosixPath(
        "/home/ivantha/projects/exp-1-foo/runs/2026-04-30/seeds/sample/.odysseus_progress.json"
    )


def test_progress_path_absolute_used_verbatim() -> None:
    cmd = "uv run python scripts/run.py --output-dir /scratch/seed_0001"
    path = sidecar_progress.progress_path_for(cmd, project="exp-1-foo")
    assert path == PurePosixPath("/scratch/seed_0001/.odysseus_progress.json")


def test_progress_path_no_output_dir_returns_none() -> None:
    cmd = "uv run python scripts/run.py --seed 1"
    assert sidecar_progress.progress_path_for(cmd, project="exp-1-foo") is None


# ---------------------------------------------------------------------------
# _progress_from_payload
# ---------------------------------------------------------------------------


def test_payload_valid_full() -> None:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "step": 100,
        "total": 1000,
        "runtime_s": 12.5,
        "updated_at": "2026-05-08T18:46:12+00:00",
    }
    p = sidecar_progress._progress_from_payload(payload)
    assert p == Progress(step=100, total=1000, runtime_s=12.5)


def test_payload_missing_runtime_defaults_zero() -> None:
    payload = {"step": 100, "total": 1000}
    p = sidecar_progress._progress_from_payload(payload)
    assert p == Progress(step=100, total=1000, runtime_s=0.0)


@pytest.mark.parametrize(
    "payload",
    [
        {"step": 100},  # missing total
        {"total": 1000},  # missing step
        {"step": "abc", "total": 1000},  # non-numeric step
        {"step": 100, "total": 0},  # non-positive total
        {"step": 100, "total": -5},  # negative total
        "not a dict",
        None,
    ],
)
def test_payload_invalid_returns_none(payload: object) -> None:
    assert sidecar_progress._progress_from_payload(payload) is None


# ---------------------------------------------------------------------------
# fetch_progress (subprocess-mocked)
# ---------------------------------------------------------------------------


def test_fetch_progress_happy_path(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = json.dumps({"step": 7, "total": 100, "runtime_s": 3.0})

    class FakeRun:
        returncode = 0
        stdout = payload
        stderr = ""

    monkeypatch.setattr(
        sidecar_progress.subprocess,
        "run",
        lambda *a, **kw: FakeRun(),
    )
    p = sidecar_progress.fetch_progress("worker-0", PurePosixPath("/tmp/x.json"))
    assert p == Progress(step=7, total=100, runtime_s=3.0)


def test_fetch_progress_ssh_failure_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeRun:
        returncode = 1
        stdout = ""
        stderr = "cat: no such file"

    monkeypatch.setattr(
        sidecar_progress.subprocess,
        "run",
        lambda *a, **kw: FakeRun(),
    )
    assert sidecar_progress.fetch_progress("worker-0", PurePosixPath("/tmp/x.json")) is None


def test_fetch_progress_timeout_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **kw: Any) -> Any:
        raise sidecar_progress.subprocess.TimeoutExpired(cmd="ssh", timeout=5)

    monkeypatch.setattr(sidecar_progress.subprocess, "run", boom)
    assert sidecar_progress.fetch_progress("worker-0", PurePosixPath("/tmp/x.json")) is None


def test_fetch_progress_invalid_json_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeRun:
        returncode = 0
        stdout = "not json {"
        stderr = ""

    monkeypatch.setattr(
        sidecar_progress.subprocess,
        "run",
        lambda *a, **kw: FakeRun(),
    )
    assert sidecar_progress.fetch_progress("worker-0", PurePosixPath("/tmp/x.json")) is None
