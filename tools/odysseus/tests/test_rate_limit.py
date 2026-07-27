"""Tests for the per-project / per-campaign rate limit filter."""

from __future__ import annotations

from odysseus.daemon import _rate_limit_filter
from odysseus.models import Task


def _t(task_id: str, project: str, campaign: str | None = None) -> Task:
    t = Task.new(project=project, command="c", task_id=task_id)
    t.campaign_id = campaign
    return t


def test_no_projects_config_returns_queued_unchanged():
    q = [_t("a", "p1"), _t("b", "p2")]
    out = _rate_limit_filter(q, running=[], projects={})
    assert out == q


def test_project_cap_drops_over_cap_tasks():
    projects = {"p1": {"max_concurrent": 2}}
    running = [_t("r1", "p1"), _t("r2", "p1")]  # at cap
    queued = [_t("q1", "p1"), _t("q2", "p2")]
    out = _rate_limit_filter(queued, running, projects)
    # p1 tasks dropped, p2 untouched.
    assert [t.id for t in out] == ["q2"]


def test_project_cap_admits_until_reached():
    projects = {"p1": {"max_concurrent": 3}}
    running = [_t("r1", "p1"), _t("r2", "p1")]  # 2/3 running
    queued = [_t("q1", "p1"), _t("q2", "p1")]
    out = _rate_limit_filter(queued, running, projects)
    # Filter doesn't *allocate*, it only rejects known-over-cap rows; both
    # queued are below the 3-cap given 2 running, so both stay.
    assert [t.id for t in out] == ["q1", "q2"]


def test_campaign_cap_drops_over_cap_only_for_that_campaign():
    projects = {"p1": {"max_concurrent_per_campaign": 1}}
    running = [_t("r1", "p1", campaign="camp-A")]
    queued = [
        _t("q1", "p1", campaign="camp-A"),  # dropped
        _t("q2", "p1", campaign="camp-B"),  # kept
        _t("q3", "p1", campaign=None),  # kept (no campaign)
    ]
    out = _rate_limit_filter(queued, running, projects)
    assert [t.id for t in out] == ["q2", "q3"]


def test_both_caps_combine():
    projects = {
        "p1": {"max_concurrent": 2, "max_concurrent_per_campaign": 1},
    }
    running = [_t("r1", "p1", campaign="A"), _t("r2", "p1", campaign="B")]
    queued = [
        _t("q1", "p1", campaign="A"),  # hits per-campaign cap
        _t("q2", "p1", campaign="C"),  # hits per-project cap
        _t("q3", "p2"),  # different project, unaffected
    ]
    out = _rate_limit_filter(queued, running, projects)
    assert [t.id for t in out] == ["q3"]


def test_cap_absent_for_unnamed_project_is_noop():
    projects = {"p1": {"max_concurrent": 0}}  # 0 = hard block
    running = []
    queued = [_t("q1", "p1"), _t("q2", "p2")]
    out = _rate_limit_filter(queued, running, projects)
    # p1 blocked at 0, p2 untouched.
    assert [t.id for t in out] == ["q2"]


def test_non_int_cap_is_ignored_gracefully():
    projects = {"p1": {"max_concurrent": "2"}}
    running = [_t("r1", "p1"), _t("r2", "p1")]
    queued = [_t("q1", "p1")]
    out = _rate_limit_filter(queued, running, projects)
    # String value ignored — all queued retained.
    assert [t.id for t in out] == ["q1"]
