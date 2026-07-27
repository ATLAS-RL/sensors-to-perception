"""Failure-pattern detector + alerts persistence."""

from __future__ import annotations

from odysseus import failure_patterns
from odysseus.failure_patterns import Alert, detect, read_alerts, write_alerts
from odysseus.models import Constraints, Task


def _failed(tid: str, *, campaign: str = "c1", error: str = "boom") -> Task:
    return Task(
        id=tid,
        project="exp-x",
        command="run",
        priority=5,
        constraints=Constraints(),
        campaign_id=campaign,
        last_error=error,
        finished_at="2026-01-01T12:00:00+00:00",
    )


def test_detect_emits_alert_when_threshold_met():
    tasks = [_failed(f"t{i}", error="cuda OOM allocating 4GiB") for i in range(3)]
    alerts = detect(tasks, threshold=3)
    assert len(alerts) == 1
    a = alerts[0]
    assert a.campaign_id == "c1"
    assert a.count == 3
    assert "cuda OOM" in a.error_signature


def test_detect_below_threshold_emits_nothing():
    tasks = [_failed(f"t{i}", error="boom") for i in range(2)]
    alerts = detect(tasks, threshold=3)
    assert alerts == []


def test_detect_groups_by_campaign_and_signature():
    tasks = [
        _failed("a", campaign="c1", error="error A"),
        _failed("b", campaign="c1", error="error A"),
        _failed("c", campaign="c1", error="error A"),
        _failed("d", campaign="c2", error="error A"),  # different campaign
        _failed("e", campaign="c1", error="error B"),  # different signature
    ]
    alerts = detect(tasks, threshold=3)
    assert len(alerts) == 1
    assert alerts[0].campaign_id == "c1"
    assert alerts[0].count == 3


def test_detect_uses_prefix_for_signature_collapse():
    tasks = [
        _failed("a", error="cuda OOM allocating 4GiB at /tmp/foo:42"),
        _failed("b", error="cuda OOM allocating 4GiB at /tmp/bar:99"),
        _failed("c", error="cuda OOM allocating 4GiB at /tmp/baz:1"),
    ]
    alerts = detect(tasks, threshold=3, prefix_len=24)
    assert len(alerts) == 1
    assert alerts[0].error_signature == "cuda OOM allocating 4GiB"


def test_detect_skips_tasks_without_campaign_or_error():
    tasks = [
        _failed("a", error="boom"),
        _failed("b", error="boom"),
        _failed("c", error="boom"),
        # no last_error
        Task(
            id="d",
            project="x",
            command="run",
            priority=0,
            constraints=Constraints(),
            campaign_id="c1",
            last_error=None,
        ),
    ]
    alerts = detect(tasks, threshold=3)
    assert len(alerts) == 1
    assert alerts[0].count == 3  # only the three with last_error counted


def test_detect_clamps_threshold_to_2():
    tasks = [_failed(f"t{i}", error="boom") for i in range(2)]
    alerts = detect(tasks, threshold=1)  # invalid; clamps to 2
    assert len(alerts) == 1


def test_write_then_read_alerts_round_trip(tmp_path):
    alerts_in = [
        Alert(
            campaign_id="c1",
            error_signature="boom",
            count=5,
            first_seen="2026-01-01T10:00:00+00:00",
            last_seen="2026-01-01T11:00:00+00:00",
            sample_task_ids=["a", "b"],
            project="exp-x",
        )
    ]
    write_alerts(tmp_path, alerts_in)
    alerts_out = read_alerts(tmp_path)
    assert len(alerts_out) == 1
    assert alerts_out[0].campaign_id == "c1"
    assert alerts_out[0].count == 5
    assert alerts_out[0].sample_task_ids == ["a", "b"]


def test_write_alerts_removes_stale_files(tmp_path):
    """Alerts that are no longer present must be deleted from disk."""
    write_alerts(
        tmp_path,
        [
            Alert(
                campaign_id="c1",
                error_signature="old",
                count=3,
                first_seen="2026-01-01T10:00:00+00:00",
                last_seen="2026-01-01T11:00:00+00:00",
                project="exp-x",
            )
        ],
    )
    assert len(read_alerts(tmp_path)) == 1
    write_alerts(tmp_path, [])  # all alerts cleared (e.g., after cancel)
    assert read_alerts(tmp_path) == []


def test_write_alerts_handles_unsafe_filenames(tmp_path):
    """Campaign ids and signatures with shell metacharacters must not break
    the filename derivation."""
    alerts_in = [
        Alert(
            campaign_id="cmp/with spaces and!chars",
            error_signature="error: with $(quotes) and slashes/",
            count=3,
            first_seen="2026-01-01T10:00:00+00:00",
            last_seen="2026-01-01T11:00:00+00:00",
            project="exp-x",
        )
    ]
    write_alerts(tmp_path, alerts_in)
    out = read_alerts(tmp_path)
    assert len(out) == 1
    # Filename must not contain raw shell metacharacters that could trip
    # later glob-based callers.
    files = list((tmp_path / failure_patterns.ALERTS_DIR_NAME).glob("*.yaml"))
    assert len(files) == 1
    name = files[0].name
    assert "/" not in name
    assert " " not in name
    assert "$" not in name


def test_read_alerts_returns_empty_when_dir_missing(tmp_path):
    assert read_alerts(tmp_path / "no-such") == []
