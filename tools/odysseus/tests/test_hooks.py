"""Unit tests for odysseus.hooks."""

from __future__ import annotations

import time
from pathlib import Path

from odysseus.hooks import HookRunner, render_command, resolve_hooks
from odysseus.models import Constraints, Task


def _make(task_id: str = "t1", project: str = "proj", worker: str = "w0") -> Task:
    t = Task.new(project=project, command="echo hi", task_id=task_id)
    t.worker = worker
    return t


def test_resolve_hooks_missing_block_returns_empty():
    assert resolve_hooks({}, "on_start") == []
    assert resolve_hooks({"hooks": None}, "on_start") == []
    assert resolve_hooks({"hooks": "oops"}, "on_start") == []


def test_resolve_hooks_string_is_coerced_to_list():
    cfg = {"hooks": {"on_success": "echo hi"}}
    assert resolve_hooks(cfg, "on_success") == ["echo hi"]


def test_resolve_hooks_filters_falsy_entries():
    cfg = {"hooks": {"on_success": ["echo hi", "", None]}}
    assert resolve_hooks(cfg, "on_success") == ["echo hi"]


def test_render_command_substitutes_task_fields():
    t = _make(task_id="t42", project="myproj", worker="w1")
    t.campaign_id = "cam1"
    rendered = render_command(
        "echo {task_id} {project} {campaign_id} {worker} {exit_code}",
        t,
        exit_code=3,
    )
    assert rendered == "echo t42 myproj cam1 w1 3"


def test_render_command_leaves_missing_values_blank():
    t = _make(task_id="t", project="p", worker="")
    rendered = render_command("x={task_id} w={worker} c={campaign_id}", t)
    assert rendered == "x=t w= c="


def test_hookrunner_fires_templates(tmp_path: Path):
    marker = tmp_path / "fired.txt"
    cfg = {
        "hooks": {
            "on_success": [f"/bin/sh -c 'echo {{task_id}} >> {marker}'"],
        }
    }
    t = _make(task_id="hook-task")
    runner = HookRunner(timeout_s=10.0, max_workers=2)
    try:
        scheduled = runner.fire("on_success", t, cfg, exit_code=0)
        assert scheduled == 1
        # Give the pool a moment to run the shell.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not marker.exists():
            time.sleep(0.05)
        assert marker.exists(), "hook did not run"
        assert "hook-task" in marker.read_text()
    finally:
        runner.shutdown(wait=True)


def test_hookrunner_returns_zero_when_no_hooks():
    runner = HookRunner()
    try:
        assert runner.fire("on_start", _make(), {}) == 0
    finally:
        runner.shutdown()


def test_hookrunner_tolerates_missing_binary(tmp_path: Path):
    cfg = {"hooks": {"on_failure": ["/nonexistent/path/that/does/not/exist"]}}
    runner = HookRunner(timeout_s=1.0)
    try:
        # Should not raise; hook failure is logged and swallowed.
        assert runner.fire("on_failure", _make(), cfg) == 1
        runner.shutdown(wait=True)
    except Exception as e:  # pragma: no cover - defensive
        raise AssertionError(f"hook dispatch should never raise: {e}")


def test_render_command_unknown_placeholder_raises():
    """Templates with unknown placeholders fail fast at render time.

    This is desirable: a typo in the config should surface as a hook_failed
    log line rather than silently rendering an empty value.
    """
    import pytest

    with pytest.raises(KeyError):
        render_command("echo {bogus}", _make())


def test_resolve_hooks_ignores_unknown_events():
    cfg = {"hooks": {"on_start": ["a"], "on_success": ["b"]}}
    assert resolve_hooks(cfg, "on_start") == ["a"]
    assert resolve_hooks(cfg, "on_success") == ["b"]
    # Unknown key (not one of our events) is simply not asked for — the
    # caller only ever passes HookEvent literals.
    assert resolve_hooks(cfg, "on_failure") == []  # type: ignore[arg-type]


def test_constraints_accepted_on_task_helper():
    """Sanity: shared helper constructs a Task with default constraints."""
    t = Task.new(project="p", command="c", constraints=Constraints())
    assert t.constraints.exclude_workers == []
