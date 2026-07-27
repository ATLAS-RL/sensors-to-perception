from __future__ import annotations

from datetime import datetime, timezone

from odysseus import metrics
from odysseus.models import Task, TaskState


def _t(tid, *, claimed=None, finished=None, exit_code=None, project="p"):
    return Task(
        id=tid,
        project=project,
        command="x",
        claimed_at=claimed,
        finished_at=finished,
        exit_code=exit_code,
        created_at="2026-04-01T00:00:00+00:00",
    )


def test_runtime_seconds_basic():
    t = _t(
        "a",
        claimed="2026-04-01T00:00:00+00:00",
        finished="2026-04-01T00:01:30+00:00",
    )
    assert metrics.runtime_seconds(t) == 90.0


def test_runtime_seconds_missing_returns_none():
    assert metrics.runtime_seconds(_t("a")) is None


def test_summarize_campaign_eta_and_success():
    by_state = {
        TaskState.DONE: [
            _t(
                f"d{i}",
                claimed=f"2026-04-01T00:00:0{i}+00:00",
                finished=f"2026-04-01T00:01:0{i}+00:00",
                exit_code=0,
            )
            for i in range(3)
        ],
        TaskState.FAILED: [
            _t(
                "f0",
                claimed="2026-04-01T00:00:00+00:00",
                finished="2026-04-01T00:00:30+00:00",
                exit_code=1,
            )
        ],
        TaskState.RUNNING: [_t("r0")],
        TaskState.QUEUED: [_t("q0"), _t("q1")],
    }
    now = datetime(2026, 4, 1, 1, 0, 0, tzinfo=timezone.utc)
    p = metrics.summarize_campaign(by_state, effective_concurrency=2, now=now)
    assert p.done == 3
    assert p.failed == 1
    assert p.running == 1
    assert p.queued == 2
    assert p.total == 7
    assert p.success_pct == 75.0
    assert p.median_runtime_s == 60.0
    # 3 remaining (1 running + 2 queued) × 60s / 2 slots = 90s.
    assert p.eta_seconds == 90.0
    assert p.eta_iso is not None


def test_summarize_campaign_no_completions_no_eta():
    by_state = {
        TaskState.DONE: [],
        TaskState.FAILED: [],
        TaskState.RUNNING: [],
        TaskState.QUEUED: [_t("q0")],
    }
    p = metrics.summarize_campaign(by_state)
    assert p.success_pct is None
    assert p.median_runtime_s is None
    assert p.eta_seconds is None


def test_summarize_worker_recent_sorts_by_failure_pct():
    tasks = [
        _t(
            "a",
            project="exp-A",
            claimed="2026-04-01T00:00:00+00:00",
            finished="2026-04-01T00:00:10+00:00",
            exit_code=0,
        ),
        _t(
            "b",
            project="exp-A",
            claimed="2026-04-01T00:00:00+00:00",
            finished="2026-04-01T00:00:20+00:00",
            exit_code=1,
        ),
        _t(
            "c",
            project="exp-B",
            claimed="2026-04-01T00:00:00+00:00",
            finished="2026-04-01T00:00:30+00:00",
            exit_code=0,
        ),
    ]
    out = metrics.summarize_worker_recent(tasks)
    # exp-A has 50% failure, exp-B has 0% — exp-A first.
    assert out[0].project == "exp-A"
    assert out[0].failure_pct == 50.0
    assert out[1].project == "exp-B"
    assert out[1].failure_pct == 0.0


def test_summarize_worker_recent_since_filter():
    old = _t(
        "o",
        project="exp-A",
        claimed="2026-04-01T00:00:00+00:00",
        finished="2026-04-01T00:00:10+00:00",
        exit_code=0,
    )
    new = _t(
        "n",
        project="exp-B",
        claimed="2026-04-09T00:00:00+00:00",
        finished="2026-04-09T00:00:10+00:00",
        exit_code=0,
    )
    threshold = datetime(2026, 4, 5, tzinfo=timezone.utc)
    out = metrics.summarize_worker_recent([old, new], since=threshold)
    projects = [s.project for s in out]
    assert projects == ["exp-B"]


def test_format_seconds_buckets():
    assert metrics.format_seconds(None) == "—"
    assert metrics.format_seconds(45) == "45s"
    assert metrics.format_seconds(120) == "2m"
    assert metrics.format_seconds(3600) == "1h"
    assert metrics.format_seconds(3600 + 17 * 60) == "1h17m"
    assert metrics.format_seconds(86400) == "1d"
    assert metrics.format_seconds(86400 + 3600) == "1d1h"


def test_compact_int_buckets():
    assert metrics.compact_int(None) == "—"
    assert metrics.compact_int(0) == "0"
    assert metrics.compact_int(800) == "800"
    assert metrics.compact_int(1500) == "1.5k"
    assert metrics.compact_int(9999) == "10.0k"  # rounds; still 1-decimal bucket
    assert metrics.compact_int(47000) == "47k"
    assert metrics.compact_int(100_000) == "100k"
    assert metrics.compact_int(1_500_000) == "1.5M"
    assert metrics.compact_int(25_000_000) == "25M"


# ---------------------------------------------------------------------------
# GPU-hour ledger helpers (Phase C)
# ---------------------------------------------------------------------------


def test_gpu_hours_by_project_sums_runtime_in_hours():
    tasks = [
        _t(
            "a1",
            project="exp-A",
            claimed="2026-04-01T00:00:00+00:00",
            finished="2026-04-01T01:00:00+00:00",
            exit_code=0,
        ),
        _t(
            "a2",
            project="exp-A",
            claimed="2026-04-01T00:00:00+00:00",
            finished="2026-04-01T00:30:00+00:00",
            exit_code=0,
        ),
        _t(
            "b1",
            project="exp-B",
            claimed="2026-04-01T00:00:00+00:00",
            finished="2026-04-01T02:00:00+00:00",
            exit_code=1,
        ),
    ]
    out = metrics.gpu_hours_by_project(tasks)
    assert out["exp-A"] == 1.5
    assert out["exp-B"] == 2.0


def test_gpu_hours_by_project_skips_incomplete_timing():
    tasks = [
        _t("a1", project="exp-A"),  # no claimed/finished
        _t(
            "a2",
            project="exp-A",
            claimed="2026-04-01T00:00:00+00:00",
            finished="2026-04-01T00:00:36+00:00",
            exit_code=0,
        ),
    ]
    assert metrics.gpu_hours_by_project(tasks) == {"exp-A": 0.01}


def test_gpu_hours_by_campaign_uses_seed_suffix_when_no_explicit_id():
    tasks = [
        Task(
            id="exp-A_pixel_seed_0001",
            project="exp-A",
            command="x",
            created_at="2026-04-01T00:00:00+00:00",
            claimed_at="2026-04-01T00:00:00+00:00",
            finished_at="2026-04-01T00:30:00+00:00",
            exit_code=0,
        ),
        Task(
            id="exp-A_pixel_seed_0002",
            project="exp-A",
            command="x",
            created_at="2026-04-01T00:00:00+00:00",
            claimed_at="2026-04-01T00:00:00+00:00",
            finished_at="2026-04-01T00:30:00+00:00",
            exit_code=0,
        ),
        Task(
            id="opaque-id",
            project="exp-A",
            command="x",
            created_at="2026-04-01T00:00:00+00:00",
            claimed_at="2026-04-01T00:00:00+00:00",
            finished_at="2026-04-01T00:30:00+00:00",
            exit_code=0,
        ),
    ]
    out = metrics.gpu_hours_by_campaign(tasks)
    # First two task ids strip to the campaign "exp-A_pixel" — see Task.campaign
    assert out["exp-A_pixel"] == 1.0
    # The opaque id has no _seed_NNNN suffix and no explicit campaign — bucketed
    # under the empty key, not under the project name.
    assert out[""] == 0.5


def test_median_runtime_by_project_returns_per_project_median():
    tasks = [
        _t(
            f"a{i}",
            project="exp-A",
            claimed="2026-04-01T00:00:00+00:00",
            finished=f"2026-04-01T00:00:{10 + i:02d}+00:00",
            exit_code=0,
        )
        for i in range(5)
    ]
    out = metrics.median_runtime_by_project(tasks)
    assert out["exp-A"] == 12.0  # median of [10, 11, 12, 13, 14]


def test_eta_for_queue_uses_median_and_concurrency():
    queued = [_t("q0", project="exp-A"), _t("q1", project="exp-B"), _t("q2", project="exp-A")]
    median = {"exp-A": 60.0, "exp-B": 120.0}
    # Three tasks: A=60 + B=120 + A=60 = 240s total work; 2 workers → 120s.
    assert metrics.eta_for_queue(queued, median, n_workers=2) == 120.0


def test_eta_for_queue_skips_unknown_projects():
    queued = [_t("q0", project="exp-A"), _t("q1", project="exp-novel")]
    median = {"exp-A": 60.0}
    # exp-novel has no median, so it doesn't contribute to the estimate.
    assert metrics.eta_for_queue(queued, median, n_workers=1) == 60.0


def test_eta_for_queue_returns_none_when_nothing_known():
    assert metrics.eta_for_queue([_t("q0", project="x")], {}, n_workers=1) is None


# ---------------------------------------------------------------------------
# Campaign comparison helpers (Phase E)
# ---------------------------------------------------------------------------


def test_derive_condition_and_seed_from_seed_sweep_id():
    t = Task(
        id="exp-2_pixel_baseline_seed_0007",
        project="exp-2",
        command="x",
        created_at="2026-04-01T00:00:00+00:00",
    )
    cs = metrics.derive_condition_and_seed(t)
    assert cs == ("pixel_baseline", 7)


def test_derive_condition_and_seed_returns_none_for_opaque_id():
    t = Task(
        id="opaque-id",
        project="exp-2",
        command="x",
        created_at="2026-04-01T00:00:00+00:00",
    )
    assert metrics.derive_condition_and_seed(t) is None


def test_extract_headline_resolves_dotted_path_with_substitution():
    results = {"conditions": {"pixel_baseline": {"score": 0.8123}}}
    assert (
        metrics.extract_headline(
            results,
            "conditions.{condition}.score",
            condition="pixel_baseline",
            seed=0,
        )
        == 0.8123
    )


def test_extract_headline_returns_none_when_path_missing():
    results = {"conditions": {"other": {"score": 1.0}}}
    assert (
        metrics.extract_headline(
            results, "conditions.{condition}.score", condition="missing", seed=0
        )
        is None
    )


def test_extract_headline_rejects_booleans_and_strings():
    assert metrics.extract_headline({"a": True}, "a", condition="x", seed=0) is None
    assert metrics.extract_headline({"a": "0.5"}, "a", condition="x", seed=0) is None


def test_results_path_for_uses_explicit_override(tmp_path):
    explicit = tmp_path / "custom" / "results.json"
    t = Task(
        id="x",
        project="exp-A",
        command="x",
        created_at="2026-04-01T00:00:00+00:00",
        results_path=str(explicit),
    )
    assert metrics.results_path_for(t, {}) == explicit


def test_results_path_for_uses_convention_when_no_override():
    t = Task(
        id="exp-A_pixel_baseline_seed_0007",
        project="exp-A",
        command="x",
        created_at="2026-04-01T00:00:00+00:00",
        campaign_id="2026-04-30_22-00_run",
    )
    p = metrics.results_path_for(t, {"workspace_path": "/ws/exp-A"})
    assert p is not None
    assert str(p) == (
        "/ws/exp-A/runs/2026-04-30_22-00_run/seeds/pixel_baseline_seed_0007/results.json"
    )


def test_compare_campaigns_paired_delta(tmp_path):
    """Two campaigns covering distinct conditions but the same seeds → paired Δ."""
    import json as _json

    project_cfg = {
        "headline_metric": "score",
        "headline_metric_higher_is_better": True,
        "workspace_path": str(tmp_path),
    }

    def _stamp(
        side_id: str, condition: str, seeds: dict[int, float]
    ) -> dict[TaskState, list[Task]]:
        tasks: list[Task] = []
        for seed, value in seeds.items():
            tid = f"exp-A_{condition}_seed_{seed:04d}"
            seed_dir = tmp_path / "runs" / side_id / "seeds" / f"{condition}_seed_{seed:04d}"
            seed_dir.mkdir(parents=True)
            (seed_dir / "results.json").write_text(_json.dumps({"score": value}))
            tasks.append(
                Task(
                    id=tid,
                    project="exp-A",
                    command="x",
                    created_at="2026-04-01T00:00:00+00:00",
                    claimed_at="2026-04-01T00:00:00+00:00",
                    finished_at="2026-04-01T00:01:00+00:00",
                    exit_code=0,
                    campaign_id=side_id,
                )
            )
        return {
            TaskState.DONE: tasks,
            TaskState.FAILED: [],
            TaskState.RUNNING: [],
            TaskState.QUEUED: [],
        }

    # The realistic layout: each campaign represents one condition; seeds align.
    c1 = _stamp("camp-a", "pixel_baseline", {0: 0.80, 1: 0.82, 2: 0.84})
    c2 = _stamp("camp-b", "aux_w8", {0: 0.70, 1: 0.74, 2: 0.78})

    result = metrics.compare_campaigns(c1, c2, project_cfg, c1_id="camp-a", c2_id="camp-b")

    assert result.headline_metric == "score"
    assert result.c1.headline_n == 3
    assert result.c2.headline_n == 3
    # Paired Δ on shared seeds [0, 1, 2]: (0.80-0.70)+(0.82-0.74)+(0.84-0.78) / 3 = 0.08.
    assert result.paired is not None
    assert result.paired.n_pairs == 3
    assert abs(result.paired.mean_delta - 0.08) < 1e-9
    assert abs(result.paired.c1_mean - 0.82) < 1e-9
    assert abs(result.paired.c2_mean - 0.74) < 1e-9


def test_compare_campaigns_handles_missing_metric_config():
    """No headline_metric → headline values absent but rollups still computed."""
    c1: dict[TaskState, list[Task]] = {
        TaskState.DONE: [
            Task(
                id="t1",
                project="p",
                command="x",
                created_at="2026-04-01T00:00:00+00:00",
                claimed_at="2026-04-01T00:00:00+00:00",
                finished_at="2026-04-01T00:00:30+00:00",
                exit_code=0,
            ),
        ],
        TaskState.FAILED: [],
        TaskState.RUNNING: [],
        TaskState.QUEUED: [],
    }
    c2 = {TaskState.DONE: [], TaskState.FAILED: [], TaskState.RUNNING: [], TaskState.QUEUED: []}

    result = metrics.compare_campaigns(c1, c2, {}, c1_id="a", c2_id="b")
    assert result.headline_metric is None
    assert result.c1.n_done == 1
    assert result.c1.headline_mean is None
    assert result.paired is None
