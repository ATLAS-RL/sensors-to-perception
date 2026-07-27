from __future__ import annotations

import json

import pytest

from odysseus import cli
from odysseus import config as cfg
from odysseus.models import Task
from odysseus.queue import Queue


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    return tmp_path


def _queue() -> Queue:
    return Queue(cfg.queue_root())


def test_enqueue_seeds_dry_run_does_not_write(home, capsys):
    rc = cli.main(
        [
            "enqueue-seeds",
            "--project",
            "exp-test",
            "--condition",
            "c1",
            "--seeds",
            "0-2",
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Would enqueue 3" in out
    assert _queue().stats().queued == 0


def test_inspect_prints_yaml_and_log_tail(home, capsys):
    q = _queue()
    t = Task.new(project="p", command="x", task_id="task-1")
    q.enqueue(t)
    q.log_path("task-1").write_text("line1\nline2\nline3\n")
    rc = cli.main(["inspect", "task-1"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "id: task-1" in out
    assert "state: queued" in out
    assert "line3" in out


def test_inspect_returns_nonzero_for_missing(home, capsys):
    rc = cli.main(["inspect", "nope"])
    assert rc == 1


def test_bump_project_raises_priorities(home, capsys):
    q = _queue()
    for i in range(3):
        q.enqueue(Task.new(project="exp-A", command="x", task_id=f"a{i}", priority=2))
    q.enqueue(Task.new(project="exp-B", command="x", task_id="b0", priority=2))
    rc = cli.main(["bump-project", "exp-A", "--delta", "3"])
    assert rc == 0
    loaded = {t.id: t.priority for t in q.list_queued()}
    assert loaded["a0"] == 5
    assert loaded["a1"] == 5
    assert loaded["a2"] == 5
    assert loaded["b0"] == 2


def test_cancel_project_dry_run_without_yes(home, capsys):
    q = _queue()
    q.enqueue(Task.new(project="exp-X", command="x", task_id="x0"))
    q.enqueue(Task.new(project="exp-X", command="x", task_id="x1"))
    rc = cli.main(["cancel-project", "exp-X"])
    assert rc == 0
    assert q.stats().queued == 2
    out = capsys.readouterr().out
    assert "Would cancel 2" in out


def test_cancel_project_with_yes_cancels(home):
    q = _queue()
    q.enqueue(Task.new(project="exp-X", command="x", task_id="x0"))
    q.enqueue(Task.new(project="exp-X", command="x", task_id="x1"))
    q.enqueue(Task.new(project="exp-Y", command="x", task_id="y0"))
    rc = cli.main(["cancel-project", "exp-X", "--yes"])
    assert rc == 0
    ids = [t.id for t in q.list_queued()]
    assert ids == ["y0"]


def test_status_json_shape(home, capsys):
    q = _queue()
    q.enqueue(Task.new(project="p", command="x", task_id="t0", priority=7))
    rc = cli.main(["status", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["stats"] == {"queued": 1, "running": 0, "done": 0, "failed": 0}
    assert data["queued"][0]["id"] == "t0"
    assert data["queued"][0]["state"] == "queued"
    assert data["queued"][0]["priority"] == 7


def test_inspect_json_shape(home, capsys):
    q = _queue()
    q.enqueue(Task.new(project="p", command="x", task_id="t1"))
    q.log_path("t1").write_text("alpha\nbeta\n")
    rc = cli.main(["inspect", "t1", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["state"] == "queued"
    assert data["id"] == "t1"
    assert data["constraints"]["device"] is None
    assert "log_path" in data
    assert "alpha" in data["log_tail"]


def test_list_json_filters_by_project(home, capsys):
    q = _queue()
    q.enqueue(Task.new(project="exp-A", command="x", task_id="a0"))
    q.enqueue(Task.new(project="exp-A", command="x", task_id="a1"))
    q.enqueue(Task.new(project="exp-B", command="x", task_id="b0"))
    rc = cli.main(["list", "--state", "queued", "--project", "exp-A", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    ids = sorted(t["id"] for t in data)
    assert ids == ["a0", "a1"]
    assert all(t["state"] == "queued" for t in data)


def test_inspect_includes_wandb_url(home, capsys):
    q = _queue()
    q.enqueue(Task.new(project="p", command="x", task_id="t-wandb"))
    q.update_task("t-wandb", wandb_run_url="https://wandb.ai/me/proj/runs/abc123")
    rc = cli.main(["inspect", "t-wandb"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "wandb_run_url: https://wandb.ai/me/proj/runs/abc123" in out


def test_inspect_json_includes_wandb_url(home, capsys):
    q = _queue()
    q.enqueue(Task.new(project="p", command="x", task_id="t-wandb-json"))
    q.update_task("t-wandb-json", wandb_run_url="https://wandb.ai/me/proj/runs/xyz")
    rc = cli.main(["inspect", "t-wandb-json", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["wandb_run_url"] == "https://wandb.ai/me/proj/runs/xyz"


def test_list_human_output(home, capsys):
    q = _queue()
    q.enqueue(Task.new(project="exp-A", command="x", task_id="a0", priority=3))
    rc = cli.main(["list"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "a0" in out
    assert "exp-A" in out


def test_freeze_rejects_non_running_task(home, capsys):
    """`freeze <id>` against a queued task must exit 1 and not write a flag."""
    from odysseus import supervisor as supervisor_mod

    q = _queue()
    q.enqueue(Task.new(project="p", command="x", task_id="qonly"))
    rc = cli.main(["freeze", "qonly"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "not running" in err
    assert supervisor_mod.freeze_requested(home, "qonly") is False


def test_freeze_writes_flag_for_running_task(home, capsys):
    """`freeze <id>` against a running task must touch the freeze flag."""
    from odysseus import supervisor as supervisor_mod

    q = _queue()
    q.enqueue(Task.new(project="p", command="x", task_id="liverun"))
    q.claim("liverun", "w0")
    rc = cli.main(["freeze", "liverun"])
    assert rc == 0
    assert supervisor_mod.freeze_requested(home, "liverun") is True
    assert "Freeze requested" in capsys.readouterr().out


def test_thaw_writes_flag_for_running_task(home, capsys):
    from odysseus import supervisor as supervisor_mod

    q = _queue()
    q.enqueue(Task.new(project="p", command="x", task_id="livethaw"))
    q.claim("livethaw", "w0")
    rc = cli.main(["thaw", "livethaw"])
    assert rc == 0
    assert supervisor_mod.thaw_requested(home, "livethaw") is True


def test_freeze_campaign_writes_flag_per_running_task(home, capsys):
    from odysseus import supervisor as supervisor_mod

    q = _queue()
    for tid in ("camp_a", "camp_b", "camp_c"):
        t = Task.new(project="p", command="x", task_id=tid, campaign_id="C1")
        q.enqueue(t)
        q.claim(tid, "w0")
    # An unrelated campaign must not be affected.
    other = Task.new(project="p", command="x", task_id="other", campaign_id="C2")
    q.enqueue(other)
    q.claim("other", "w0")

    rc = cli.main(["freeze-campaign", "C1"])
    assert rc == 0
    for tid in ("camp_a", "camp_b", "camp_c"):
        assert supervisor_mod.freeze_requested(home, tid) is True
    assert supervisor_mod.freeze_requested(home, "other") is False
    assert "3 task(s)" in capsys.readouterr().out


def test_list_frozen_filter(home, capsys):
    q = _queue()
    t_frozen = Task.new(project="p", command="x", task_id="cold")
    t_running = Task.new(project="p", command="x", task_id="warm")
    q.enqueue(t_frozen)
    q.enqueue(t_running)
    q.claim("cold", "w0")
    q.claim("warm", "w0")
    q.update_task("cold", frozen=True, frozen_at="2026-05-08T10:00:00+00:00")

    rc = cli.main(["list", "--state", "running", "--frozen"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "cold" in out
    assert "warm" not in out

    rc = cli.main(["list", "--state", "running", "--no-frozen"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "warm" in out
    assert "cold" not in out
