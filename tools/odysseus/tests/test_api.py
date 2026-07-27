import pytest
from fastapi.testclient import TestClient

from odysseus import config as cfg
from odysseus.api import create_app
from odysseus.models import Task
from odysseus.queue import Queue


@pytest.fixture
def app_client(tmp_path, monkeypatch):
    monkeypatch.setenv("ODYSSEUS_HOME", str(tmp_path))
    cfg.ensure_home()
    q = Queue(cfg.queue_root())
    app = create_app(q, cfg.load_config())
    return TestClient(app), q


def test_index_renders(app_client):
    client, _ = app_client
    r = client.get("/")
    assert r.status_code == 200
    assert "odysseus" in r.text


def test_partials_render_empty(app_client):
    client, _ = app_client
    for p in (
        "/partials/running",
        "/partials/queued",
        "/partials/recent",
        "/partials/ledger",
    ):
        r = client.get(p)
        assert r.status_code == 200


def test_ledger_renders_per_project_gpu_hours(app_client):
    """Two completed tasks → ledger shows GPU-hours summed by project."""
    client, queue = app_client
    a = Task.new(project="exp-A", command="x", task_id="a")
    queue.enqueue(a)
    queue.claim("a", "w0")
    queue.complete("a", 0)
    queue.update_task(
        "a",
        claimed_at="2026-04-30T00:00:00+00:00",
        finished_at="2026-04-30T01:00:00+00:00",
    )

    r = client.get("/partials/ledger?days=30")
    assert r.status_code == 200
    body = r.text
    assert "exp-A" in body
    assert "1.0" in body  # 1.0 GPU-h for the single hour-long run
    assert "GPU-hour ledger" in body


def test_timeline_renders_with_lanes(app_client):
    """A recent task on worker-0 produces a single Gantt lane with one bar."""
    from datetime import datetime, timedelta, timezone

    client, queue = app_client
    t = Task.new(project="exp-A", command="x", task_id="recent")
    queue.enqueue(t)
    queue.claim("recent", "ivantha-worker-0")
    queue.complete("recent", 0)
    # Stamp claimed/finished within the default 7-day window.
    yesterday = (datetime.now(timezone.utc) - timedelta(hours=12)).isoformat(timespec="seconds")
    earlier = (datetime.now(timezone.utc) - timedelta(hours=11)).isoformat(timespec="seconds")
    queue.update_task("recent", claimed_at=yesterday, finished_at=earlier)

    r = client.get("/timeline?days=7")
    assert r.status_code == 200
    body = r.text
    # Page chrome + lane row + bar tooltip ingredients.
    assert "timeline" in body
    assert "ivantha-worker-0" in body
    assert "exp-A" in body
    assert "gantt-bar" in body


def test_timeline_handles_empty_state(app_client):
    """No tasks at all → page renders with the empty hint, no error."""
    client, _ = app_client
    r = client.get("/timeline?days=7")
    assert r.status_code == 200
    assert "no tasks" in r.text


def test_gantt_color_class_is_stable_per_project():
    from odysseus.api import _gantt_color_class

    assert _gantt_color_class("exp-A") == _gantt_color_class("exp-A")
    # Two distinct project names that hash to the same bucket are fine for the
    # caller — what we want is determinism per project.
    cls = _gantt_color_class("exp-7-foveated-world-model")
    assert cls.startswith("gantt-color-")
    assert int(cls.rsplit("-", 1)[1]) < 8


def test_compare_renders_picker_without_args(app_client):
    """No c1/c2 query params → page renders the picker with the empty hint."""
    client, _ = app_client
    r = client.get("/campaigns/compare")
    assert r.status_code == 200
    assert "campaign compare" in r.text
    # Helpful empty-state hint when no campaigns have been picked.
    assert "enter two campaign ids" in r.text


def test_compare_renders_rollups_with_two_campaigns(app_client, tmp_path):
    """Two campaigns covering different conditions but matching seeds →
    page renders paired Δ keyed by seed."""
    import json as _json

    import yaml

    client, queue = app_client
    # Configure the headline metric for project "p" via SIGHUP-able config.
    cfg_path = cfg.config_path()
    raw = yaml.safe_load(cfg_path.read_text()) or {}
    raw.setdefault("projects", {})["p"] = {
        "headline_metric": "score",
        "workspace_path": str(tmp_path / "workspace"),
    }
    cfg_path.write_text(yaml.safe_dump(raw))
    # Re-create the app so the picker reads the freshly-written config.
    app = create_app(queue, cfg.load_config())
    client = TestClient(app)

    def _stamp(campaign_id: str, condition: str, seed: int, score: float) -> None:
        tid = f"p_{condition}_seed_{seed:04d}"
        t = Task.new(project="p", command="x", task_id=tid, campaign_id=campaign_id)
        queue.enqueue(t)
        queue.claim(tid, "w0")
        queue.complete(tid, 0)
        queue.update_task(
            tid,
            claimed_at="2026-04-01T00:00:00+00:00",
            finished_at="2026-04-01T00:01:00+00:00",
        )
        seed_dir = (
            tmp_path / "workspace" / "runs" / campaign_id / "seeds" / f"{condition}_seed_{seed:04d}"
        )
        seed_dir.mkdir(parents=True)
        (seed_dir / "results.json").write_text(_json.dumps({"score": score}))

    _stamp("camp-a", "pixel_baseline", 0, 0.80)
    _stamp("camp-b", "aux_w8", 0, 0.75)

    r = client.get("/campaigns/compare?c1=camp-a&c2=camp-b")
    assert r.status_code == 200
    body = r.text
    assert "camp-a" in body
    assert "camp-b" in body
    assert "0.8000" in body
    assert "0.7500" in body
    # Paired-Δ table renders since seed 0 is shared across the two sides.
    assert "paired" in body.lower()


def test_running_partial_renders_progress_columns(app_client):
    client, queue = app_client
    # Task A: full progress (47% mid-training, fresh).
    a = Task.new(project="p", command="x", task_id="a")
    queue.enqueue(a)
    queue.claim("a", "w0")
    queue.update_task(
        "a",
        wandb_run_url="https://wandb.ai/o/p/runs/aaa",
        progress_step=47000,
        progress_total=100000,
        progress_runtime_s=900.0,
        progress_updated_at="2099-01-01T00:00:00+00:00",  # always fresh
    )
    # Task B: no progress fields populated yet.
    b = Task.new(project="p", command="x", task_id="b")
    queue.enqueue(b)
    queue.claim("b", "w0")

    r = client.get("/partials/running")
    assert r.status_code == 200
    body = r.text
    # Header columns added by the change.
    assert "elapsed" in body
    assert "ETA" in body
    # Task A renders compact step + percent.
    assert "47k / 100k" in body
    assert "47%" in body
    # Task B falls back to "—" — at least one em-dash should appear.
    assert "—" in body


def test_task_detail_renders_progress_block(app_client):
    client, queue = app_client
    t = Task.new(project="p", command="x", task_id="detail")
    queue.enqueue(t)
    queue.claim("detail", "w0")
    queue.update_task(
        "detail",
        progress_step=10,
        progress_total=100,
        progress_runtime_s=5.0,
        progress_updated_at="2099-01-01T00:00:00+00:00",
    )
    r = client.get("/tasks/detail")
    assert r.status_code == 200
    body = r.text
    assert "progress" in body
    assert "10 / 100" in body
    assert "10%" in body


def test_enqueue_action_creates_task(app_client):
    client, queue = app_client
    r = client.post(
        "/actions/enqueue",
        data={"project": "p", "command": "echo hi", "priority": "7", "device": ""},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert queue.stats().queued == 1


def test_cancel_action_removes_queued(app_client):
    client, queue = app_client
    t = Task.new(project="p", command="x")
    queue.enqueue(t)
    r = client.post(f"/actions/cancel/{t.id}", follow_redirects=False)
    assert r.status_code == 303
    assert queue.stats().queued == 0


def test_freeze_action_writes_flag_for_running_task(app_client):
    from odysseus import supervisor as supervisor_mod

    client, queue = app_client
    t = Task.new(project="p", command="x", task_id="rt1")
    queue.enqueue(t)
    queue.claim("rt1", "w0")
    r = client.post("/actions/freeze/rt1", follow_redirects=False)
    assert r.status_code == 303
    assert supervisor_mod.freeze_requested(cfg.home_dir(), "rt1") is True


def test_freeze_action_409s_for_queued_task(app_client):
    client, queue = app_client
    t = Task.new(project="p", command="x", task_id="qt1")
    queue.enqueue(t)
    r = client.post("/actions/freeze/qt1", follow_redirects=False)
    assert r.status_code == 409


def test_freeze_campaign_action_writes_flag_per_running(app_client):
    from odysseus import supervisor as supervisor_mod

    client, queue = app_client
    for tid in ("ca", "cb"):
        queue.enqueue(Task.new(project="p", command="x", task_id=tid, campaign_id="K"))
        queue.claim(tid, "w0")
    r = client.post("/actions/freeze-campaign/K", follow_redirects=False)
    assert r.status_code == 303
    assert supervisor_mod.freeze_requested(cfg.home_dir(), "ca") is True
    assert supervisor_mod.freeze_requested(cfg.home_dir(), "cb") is True


def test_bulk_freeze_only_runs_on_running_tasks(app_client):
    from odysseus import supervisor as supervisor_mod

    client, queue = app_client
    queue.enqueue(Task.new(project="p", command="x", task_id="b_run"))
    queue.claim("b_run", "w0")
    queue.enqueue(Task.new(project="p", command="x", task_id="b_q"))
    r = client.post(
        "/actions/bulk/freeze",
        data={"task_ids": ["b_run", "b_q"]},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert supervisor_mod.freeze_requested(cfg.home_dir(), "b_run") is True
    # The queued task is silently skipped (consistent with bulk_cancel's
    # FileNotFoundError-tolerant pattern).
    assert supervisor_mod.freeze_requested(cfg.home_dir(), "b_q") is False


def test_settings_page_renders(app_client):
    client, _ = app_client
    r = client.get("/settings")
    assert r.status_code == 200
    assert "email notifications" in r.text
    assert "campaign_completed" in r.text


def test_settings_workers_roundtrip(app_client):
    client, _ = app_client
    r = client.post(
        "/settings/workers",
        data={
            "slots__ivantha-worker-0": "3",
            "cpu__ivantha-worker-0": "85.0",
            "gpu__ivantha-worker-0": "82.5",
            "slots__ivantha-worker-1": "6",
            # Leave worker-1 thermal fields blank -> no change.
        },
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert r.headers["location"] == "/settings?saved=1"

    reloaded = cfg.load_config()
    assert reloaded.workers[0].max_per_worker == 3
    assert reloaded.workers[0].max_cpu_temp_c == 85.0
    assert reloaded.workers[0].max_gpu_temp_c == 82.5
    assert reloaded.workers[1].max_per_worker == 6
    # Untouched fields stay at defaults.
    assert reloaded.workers[1].max_cpu_temp_c == 90.0


def test_settings_workers_rejects_invalid_slots(app_client):
    client, _ = app_client
    r = client.post(
        "/settings/workers",
        data={"slots__ivantha-worker-0": "abc"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert "error=" in r.headers["location"]
    # Nothing persisted.
    reloaded = cfg.load_config()
    assert reloaded.workers[0].max_per_worker == 4


def test_settings_workers_rejects_out_of_range_temp(app_client):
    client, _ = app_client
    r = client.post(
        "/settings/workers",
        data={"gpu__ivantha-worker-0": "200"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert "error=" in r.headers["location"]
    reloaded = cfg.load_config()
    assert reloaded.workers[0].max_gpu_temp_c == 90.0


def test_settings_workers_partial_update_is_atomic(app_client):
    """If one worker's input is bad, no worker should be partially updated."""
    client, _ = app_client
    r = client.post(
        "/settings/workers",
        data={
            "slots__ivantha-worker-0": "6",  # valid (distinct from default)
            "slots__ivantha-worker-1": "0",  # out of range -> whole form rejected
        },
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert "error=" in r.headers["location"]
    reloaded = cfg.load_config()
    assert reloaded.workers[0].max_per_worker == 4
    assert reloaded.workers[1].max_per_worker == 4


def test_settings_page_shows_worker_rows(app_client):
    client, _ = app_client
    r = client.get("/settings")
    assert r.status_code == 200
    assert "worker settings" in r.text
    assert "slots__ivantha-worker-0" in r.text
    assert "cpu__ivantha-worker-1" in r.text


def test_settings_notifications_roundtrip(app_client, tmp_path, monkeypatch):
    client, _ = app_client
    r = client.post(
        "/settings/notifications",
        data={
            "enabled": "on",
            "from_address": "odysseus@test.dev",
            "recipients": "a@b.c\nd@e.f",
            "dashboard_url": "http://mac.local:8787",
            "ev_campaign_completed": "on",
            "ev_worker_down": "on",
        },
        follow_redirects=False,
    )
    assert r.status_code == 303
    # Reload from disk and verify persistence.
    reloaded = cfg.load_config()
    assert reloaded.notifications.enabled is True
    assert reloaded.notifications.recipients == ["a@b.c", "d@e.f"]
    assert reloaded.notifications.events["campaign_completed"] is True
    assert reloaded.notifications.events["worker_down"] is True
    assert reloaded.notifications.events["task_abandoned"] is False
    assert reloaded.notifications.events["daemon_error"] is False


def test_partial_queued_renders_campaign_summary(app_client):
    client, queue = app_client
    # Three completed (one failed) + one running + two queued, all in
    # campaign "sweep-A" so the summary path is exercised.
    for i in range(3):
        t = Task(
            id=f"d{i}",
            project="exp-A",
            command="x",
            campaign_id="sweep-A",
            claimed_at="2026-04-01T00:00:00+00:00",
            finished_at=f"2026-04-01T00:01:0{i}+00:00",
            exit_code=0 if i < 2 else 1,
        )
        target = queue.done if t.exit_code == 0 else queue.failed
        (target / f"{t.id}.yaml").write_text(t.to_yaml())
    r_t = Task(
        id="r0",
        project="exp-A",
        command="x",
        campaign_id="sweep-A",
        worker="w",
        claimed_at="2026-04-01T00:00:00+00:00",
    )
    (queue.running / "r0.yaml").write_text(r_t.to_yaml())
    queue.enqueue(Task.new(project="exp-A", command="x", task_id="q0", campaign_id="sweep-A"))
    queue.enqueue(Task.new(project="exp-A", command="x", task_id="q1", campaign_id="sweep-A"))
    r = client.get("/partials/queued")
    assert r.status_code == 200
    # Summary should include done count and pass percentage.
    assert "2/6 done" in r.text
    assert "67% pass" in r.text or "66% pass" in r.text


def test_worker_detail_renders_with_runs(app_client):
    client, queue = app_client
    # Seed two completed tasks claimed by ivantha-worker-0 (default config).
    for i, code in enumerate((0, 1)):
        t = Task(
            id=f"wd-{i}",
            project="exp-A",
            command="x",
            worker="ivantha-worker-0",
            claimed_at="2026-04-01T00:00:00+00:00",
            finished_at="2026-04-01T00:00:10+00:00",
            exit_code=code,
        )
        target = queue.done if code == 0 else queue.failed
        (target / f"{t.id}.yaml").write_text(t.to_yaml())
    r = client.get("/workers/ivantha-worker-0")
    assert r.status_code == 200
    assert "exp-A" in r.text
    assert "wd-0" in r.text


def test_worker_detail_404_for_unknown_worker(app_client):
    client, _ = app_client
    r = client.get("/workers/no-such-worker")
    assert r.status_code == 404


def test_workers_panel_links_to_detail(app_client):
    client, _ = app_client
    r = client.get("/partials/workers")
    assert r.status_code == 200
    assert "/workers/ivantha-worker-0" in r.text


def test_pause_toggle(app_client, tmp_path):
    client, _ = app_client
    client.post("/actions/pause", follow_redirects=False)
    assert (tmp_path / "PAUSED").exists()
    client.post("/actions/resume", follow_redirects=False)
    assert not (tmp_path / "PAUSED").exists()


def test_find_task_redirects_to_existing(app_client):
    client, queue = app_client
    queue.enqueue(Task.new(project="p", command="x", task_id="ft-known"))
    r = client.get("/tasks?id=ft-known", follow_redirects=False)
    assert r.status_code == 303
    assert r.headers["location"] == "/tasks/ft-known"


def test_find_task_404s_for_unknown_id(app_client):
    client, _ = app_client
    r = client.get("/tasks?id=ft-missing")
    assert r.status_code == 404
    assert "ft-missing" in r.text


def test_find_task_empty_id_renders_404(app_client):
    client, _ = app_client
    r = client.get("/tasks?id=")
    assert r.status_code == 404


def test_set_priority_action_replaces_value(app_client):
    client, queue = app_client
    queue.enqueue(Task.new(project="p", command="x", task_id="sp1", priority=5))
    r = client.post(
        "/actions/set-priority/sp1",
        data={"priority": "12"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert r.headers["location"] == "/tasks/sp1"
    from odysseus.models import Task as _Task

    t = _Task.from_yaml_path(queue.queued / "sp1.yaml")
    assert t.priority == 12


def test_set_priority_action_idempotent_for_unknown_task(app_client):
    client, _ = app_client
    r = client.post(
        "/actions/set-priority/no-such-task",
        data={"priority": "7"},
        follow_redirects=False,
    )
    # Mirrors act_bump's tolerant behaviour: silently no-op + 303 back.
    assert r.status_code == 303


def test_constraints_render_on_task_detail_when_set(app_client):
    from odysseus.models import Constraints

    client, queue = app_client
    constraints = Constraints(
        device="cuda",
        prefer_worker="ivantha-worker-0",
        exclude_workers=["ivantha-worker-1"],
        requires=["a100"],
        min_gpu_mem_mb=20000,
    )
    queue.enqueue(Task.new(project="p", command="x", task_id="ct1", constraints=constraints))
    r = client.get("/tasks/ct1")
    assert r.status_code == 200
    body = r.text
    assert "ivantha-worker-0" in body
    assert "ivantha-worker-1" in body
    assert "a100" in body
    assert "20000" in body


def test_set_priority_form_renders_for_queued_task(app_client):
    client, queue = app_client
    queue.enqueue(Task.new(project="p", command="x", task_id="spf1"))
    r = client.get("/tasks/spf1")
    assert r.status_code == 200
    assert 'action="/actions/set-priority/spf1"' in r.text


def test_freeze_campaign_button_present_when_unfrozen_running(app_client):
    client, queue = app_client
    queue.enqueue(Task.new(project="p", command="x", task_id="fb1", campaign_id="K"))
    queue.claim("fb1", "w0")
    r = client.get("/campaigns/K")
    assert r.status_code == 200
    assert 'action="/actions/freeze-campaign/K"' in r.text
    assert 'action="/actions/thaw-campaign/K"' not in r.text


def test_freeze_campaign_button_absent_when_no_running(app_client):
    client, queue = app_client
    queue.enqueue(Task.new(project="p", command="x", task_id="fbq", campaign_id="K2"))
    # Task stays in queued/ — no running task in the campaign.
    r = client.get("/campaigns/K2")
    assert r.status_code == 200
    assert 'action="/actions/freeze-campaign/K2"' not in r.text


def test_thaw_campaign_button_present_when_frozen(app_client):
    client, queue = app_client
    queue.enqueue(Task.new(project="p", command="x", task_id="th1", campaign_id="K3"))
    queue.claim("th1", "w0")
    queue.update_task("th1", frozen=True)
    r = client.get("/campaigns/K3")
    assert r.status_code == 200
    assert 'action="/actions/thaw-campaign/K3"' in r.text


def test_index_has_find_task_search_input(app_client):
    client, _ = app_client
    r = client.get("/")
    assert r.status_code == 200
    assert 'id="find-task"' in r.text
    assert 'name="id"' in r.text


def test_bulk_toolbar_includes_freeze_thaw_clear(app_client):
    client, _ = app_client
    r = client.get("/")
    assert r.status_code == 200
    assert 'data-bulk="/actions/bulk/freeze"' in r.text
    assert 'data-bulk="/actions/bulk/thaw"' in r.text
    assert 'id="bulk-clear"' in r.text


def test_projects_queued_returns_distinct_sorted_list(app_client):
    client, queue = app_client
    queue.enqueue(Task.new(project="exp-A", command="x", task_id="pa1"))
    queue.enqueue(Task.new(project="exp-A", command="x", task_id="pa2"))
    queue.enqueue(Task.new(project="exp-B", command="x", task_id="pb1"))
    # Running task in a third project should not appear (queued-only).
    queue.enqueue(Task.new(project="exp-C", command="x", task_id="pc1"))
    queue.claim("pc1", "w0")
    r = client.get("/projects/queued")
    assert r.status_code == 200
    assert r.json() == ["exp-A", "exp-B"]


def test_bump_project_action_bumps_only_named_project_queued(app_client):
    from odysseus.models import Task as _Task

    client, queue = app_client
    queue.enqueue(Task.new(project="exp-A", command="x", task_id="bp1", priority=5))
    queue.enqueue(Task.new(project="exp-A", command="x", task_id="bp2", priority=5))
    queue.enqueue(Task.new(project="exp-B", command="x", task_id="bp3", priority=5))
    r = client.post(
        "/actions/bump-project",
        data={"project": "exp-A", "delta": "10"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert _Task.from_yaml_path(queue.queued / "bp1.yaml").priority == 15
    assert _Task.from_yaml_path(queue.queued / "bp2.yaml").priority == 15
    # Other project untouched.
    assert _Task.from_yaml_path(queue.queued / "bp3.yaml").priority == 5


def test_bump_project_with_campaign_filter_skips_other_campaigns(app_client):
    from odysseus.models import Task as _Task

    client, queue = app_client
    queue.enqueue(Task.new(project="p", command="x", task_id="bc1", priority=5, campaign_id="K1"))
    queue.enqueue(Task.new(project="p", command="x", task_id="bc2", priority=5, campaign_id="K2"))
    r = client.post(
        "/actions/bump-project",
        data={"project": "p", "delta": "5", "campaign": "K1"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert _Task.from_yaml_path(queue.queued / "bc1.yaml").priority == 10
    assert _Task.from_yaml_path(queue.queued / "bc2.yaml").priority == 5


def test_cancel_project_action_clears_queued_only(app_client):
    client, queue = app_client
    queue.enqueue(Task.new(project="p", command="x", task_id="cp1"))
    queue.enqueue(Task.new(project="p", command="x", task_id="cp2"))
    queue.enqueue(Task.new(project="p", command="x", task_id="cp_run"))
    queue.claim("cp_run", "w0")
    r = client.post(
        "/actions/cancel-project",
        data={"project": "p"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert not (queue.queued / "cp1.yaml").exists()
    assert not (queue.queued / "cp2.yaml").exists()
    # Running task untouched.
    assert (queue.running / "cp_run.yaml").exists()


def test_archive_action_dry_run_does_not_move_files(app_client):
    client, queue = app_client
    # Create a done task with an old mtime.
    import os
    import time

    queue.enqueue(Task.new(project="p", command="x", task_id="ar1"))
    queue.claim("ar1", "w0")
    queue.complete("ar1", 0)
    old = queue.done / "ar1.yaml"
    backdated = time.time() - 60 * 24 * 3600  # 60 days ago
    os.utime(old, (backdated, backdated))

    r = client.post(
        "/actions/archive",
        data={"older_than_days": "30", "dry_run": "1"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    loc = r.headers["location"]
    assert loc.startswith("/settings?would_archive=1")
    assert "done=1" in loc
    # Dry-run leaves the file in place.
    assert old.exists()


def test_archive_action_real_run_moves_files(app_client):
    import os
    import time

    client, queue = app_client
    queue.enqueue(Task.new(project="p", command="x", task_id="ar2"))
    queue.claim("ar2", "w0")
    queue.complete("ar2", 0)
    old = queue.done / "ar2.yaml"
    backdated = time.time() - 60 * 24 * 3600
    os.utime(old, (backdated, backdated))

    r = client.post(
        "/actions/archive",
        data={"older_than_days": "30"},
        follow_redirects=False,
    )
    assert r.status_code == 303
    loc = r.headers["location"]
    assert loc.startswith("/settings?archived=1")
    assert "done=1" in loc
    assert not old.exists()


def test_index_has_bump_project_and_cancel_project_modals(app_client):
    client, _ = app_client
    r = client.get("/")
    assert r.status_code == 200
    assert 'id="bump-project"' in r.text
    assert 'id="cancel-project"' in r.text
    assert 'action="/actions/bump-project"' in r.text
    assert 'action="/actions/cancel-project"' in r.text
    assert 'id="queued-projects"' in r.text


def test_settings_renders_archive_form(app_client):
    client, _ = app_client
    r = client.get("/settings")
    assert r.status_code == 200
    assert 'action="/actions/archive"' in r.text
    assert 'name="older_than_days"' in r.text


def test_settings_archive_flash_renders(app_client):
    client, _ = app_client
    r = client.get("/settings?archived=1&done=3&failed=2&logs=4&skipped=0")
    assert r.status_code == 200
    assert "archived" in r.text
    assert "done=3" in r.text
    assert "failed=2" in r.text


def test_task_detail_blockers_empty_for_unblocked_task(app_client):
    """No matter what the user implements in _derive_blockers, the simplest
    case (queued task with no parents and no global flags) should never
    trigger a blocker rendering."""
    client, queue = app_client
    queue.enqueue(Task.new(project="p", command="x", task_id="ub1"))
    r = client.get("/tasks/ub1")
    assert r.status_code == 200
    assert "blocked because" not in r.text


def test_task_detail_shows_blocker_when_paused(app_client, tmp_path):
    client, queue = app_client
    queue.enqueue(Task.new(project="p", command="x", task_id="bp1"))
    (tmp_path / "PAUSED").touch()
    r = client.get("/tasks/bp1")
    assert r.status_code == 200
    assert "blocked because" in r.text
    assert "global pause" in r.text


def test_task_detail_shows_blocker_when_draining(app_client, tmp_path):
    client, queue = app_client
    queue.enqueue(Task.new(project="p", command="x", task_id="bd1"))
    (tmp_path / "DRAINING").touch()
    r = client.get("/tasks/bd1")
    assert r.status_code == 200
    assert "draining" in r.text


def test_task_detail_shows_blocker_when_frozen(app_client):
    client, queue = app_client
    queue.enqueue(Task.new(project="p", command="x", task_id="bf1"))
    queue.update_task("bf1", frozen=True)
    r = client.get("/tasks/bf1")
    assert r.status_code == 200
    assert "frozen" in r.text


def test_task_detail_shows_blocker_when_dependency_unfinished(app_client):
    client, queue = app_client
    # Parent stays queued (i.e. not done).
    queue.enqueue(Task.new(project="p", command="x", task_id="parent-1"))
    child = Task.new(project="p", command="x", task_id="child-1")
    child.depends_on = ["parent-1"]
    queue.enqueue(child)
    r = client.get("/tasks/child-1")
    assert r.status_code == 200
    assert "depends on parent-1" in r.text
    assert "queued" in r.text


def test_task_detail_blocker_clears_when_dependency_done(app_client):
    client, queue = app_client
    queue.enqueue(Task.new(project="p", command="x", task_id="parent-2"))
    queue.claim("parent-2", "w0")
    queue.complete("parent-2", 0)
    child = Task.new(project="p", command="x", task_id="child-2")
    child.depends_on = ["parent-2"]
    queue.enqueue(child)
    r = client.get("/tasks/child-2")
    assert r.status_code == 200
    assert "blocked because" not in r.text


def test_task_detail_blocker_when_retry_cooldown_in_future(app_client):
    from datetime import datetime, timedelta, timezone

    client, queue = app_client
    queue.enqueue(Task.new(project="p", command="x", task_id="brt"))
    future = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(timespec="seconds")
    queue.update_task("brt", next_retry_at=future)
    r = client.get("/tasks/brt")
    assert r.status_code == 200
    assert "retry cool-down" in r.text


def test_task_detail_no_blocker_when_retry_cooldown_in_past(app_client):
    from datetime import datetime, timedelta, timezone

    client, queue = app_client
    queue.enqueue(Task.new(project="p", command="x", task_id="brp"))
    past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(timespec="seconds")
    queue.update_task("brp", next_retry_at=past)
    r = client.get("/tasks/brp")
    assert r.status_code == 200
    assert "retry cool-down" not in r.text


def test_task_detail_no_blockers_for_running_task(app_client, tmp_path):
    """The blocker section is queued-only; running tasks should never see it
    even if global flags are set."""
    client, queue = app_client
    queue.enqueue(Task.new(project="p", command="x", task_id="brn"))
    queue.claim("brn", "w0")
    (tmp_path / "PAUSED").touch()
    r = client.get("/tasks/brn")
    assert r.status_code == 200
    assert "blocked because" not in r.text


def test_sweep_form_renders(app_client):
    client, _ = app_client
    r = client.get("/sweep")
    assert r.status_code == 200
    assert 'name="project"' in r.text
    assert 'name="condition"' in r.text
    assert 'name="seeds"' in r.text
    assert 'name="cmd_template"' in r.text
    assert 'name="exclude_workers"' in r.text
    assert 'name="prefer_worker"' in r.text


def test_index_includes_sweep_link(app_client):
    client, _ = app_client
    r = client.get("/")
    assert r.status_code == 200
    assert 'href="/sweep"' in r.text


def test_enqueue_action_accepts_name_and_description(app_client):
    from odysseus.models import Task as _Task

    client, queue = app_client
    r = client.post(
        "/actions/enqueue",
        data={
            "project": "p",
            "command": "echo hi",
            "priority": "5",
            "device": "",
            "name": "test-task",
            "description": "hello world",
        },
        follow_redirects=False,
    )
    assert r.status_code == 303
    yamls = list(queue.queued.glob("*.yaml"))
    assert len(yamls) == 1
    t = _Task.from_yaml_path(yamls[0])
    assert t.name == "test-task"
    assert t.description == "hello world"


def test_enqueue_seeds_action_dry_run_renders_preview_partial(app_client):
    client, queue = app_client
    r = client.post(
        "/actions/enqueue-seeds",
        data={
            "project": "p",
            "condition": "baseline",
            "seeds": "0-2",
            "priority": "5",
            "dry_run": "1",
        },
    )
    assert r.status_code == 200
    body = r.text
    assert "p_baseline_seed_0000" in body
    assert "p_baseline_seed_0001" in body
    assert "p_baseline_seed_0002" in body
    # Dry-run should not have written anything to the queue.
    assert len(list(queue.queued.glob("*.yaml"))) == 0


def test_enqueue_seeds_action_writes_tasks_to_queue(app_client):
    client, queue = app_client
    r = client.post(
        "/actions/enqueue-seeds",
        data={
            "project": "p",
            "condition": "b",
            "seeds": "0-1",
            "priority": "5",
            "skip_validation": "1",
        },
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert "/?enqueued=2" in r.headers["location"]
    assert (queue.queued / "p_b_seed_0000.yaml").exists()
    assert (queue.queued / "p_b_seed_0001.yaml").exists()


def test_enqueue_seeds_action_passes_constraints_through(app_client):
    from odysseus.models import Task as _Task

    client, queue = app_client
    r = client.post(
        "/actions/enqueue-seeds",
        data={
            "project": "p",
            "condition": "b",
            "seeds": "0",
            "priority": "5",
            "prefer_worker": "ivantha-worker-0",
            "exclude_workers": ["ivantha-worker-1"],
            "min_gpu_mb": "8000",
            "name_template": "seed-{seed}",
            "skip_validation": "1",
        },
        follow_redirects=False,
    )
    assert r.status_code == 303
    t = _Task.from_yaml_path(queue.queued / "p_b_seed_0000.yaml")
    assert t.constraints.prefer_worker == "ivantha-worker-0"
    assert t.constraints.exclude_workers == ["ivantha-worker-1"]
    assert t.constraints.min_gpu_mem_mb == 8000
    assert t.name == "seed-0"


def test_enqueue_seeds_action_bad_seeds_returns_400(app_client):
    client, _ = app_client
    r = client.post(
        "/actions/enqueue-seeds",
        data={
            "project": "p",
            "condition": "b",
            "seeds": "not-a-number",
            "dry_run": "1",
        },
    )
    assert r.status_code == 400
    assert "bad seed range" in r.text.lower()
