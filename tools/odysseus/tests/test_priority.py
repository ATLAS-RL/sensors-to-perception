from datetime import datetime, timezone

from odysseus.config import WorkerConfig
from odysseus.daemon import should_admit
from odysseus.models import Constraints, Task, WorkerStatus
from odysseus.priority import effective_priority, select_next


def _wcfg() -> WorkerConfig:
    return WorkerConfig(name="w0", ssh_host="w0", metrics_url="http://w0/metrics")


def _t(
    tid,
    priority=5,
    exclude=None,
    requires=None,
    min_gpu_mem_mb=None,
    created="2026-04-01T00:00:00",
):
    t = Task(
        id=tid,
        project="p",
        command="c",
        priority=priority,
        constraints=Constraints(
            exclude_workers=exclude or [],
            requires=requires or [],
            min_gpu_mem_mb=min_gpu_mem_mb,
        ),
        created_at=created,
    )
    return t


def _w(name="w0", reachable=True, temp=50.0, gpu_mem_used=None, gpu_mem_total=None):
    return WorkerStatus(
        name=name,
        reachable=reachable,
        gpu_temp=temp,
        gpu_mem_used_mb=gpu_mem_used,
        gpu_mem_total_mb=gpu_mem_total,
    )


def test_returns_none_when_no_slots():
    t = _t("a")
    assert select_next([t], [], _w(), slots_free=0) is None


def test_returns_none_when_worker_unreachable():
    t = _t("a")
    assert select_next([t], [], _w(reachable=False), slots_free=1) is None


def test_picks_highest_priority_first():
    low, high = _t("lo", priority=1), _t("hi", priority=10)
    picked = select_next([high, low], [], _w(), slots_free=1)
    assert picked.id == "hi"


def test_skips_excluded_workers():
    blocked = _t("a", exclude=["w0"])
    ok = _t("b", priority=0)
    picked = select_next([blocked, ok], [], _w("w0"), slots_free=1)
    assert picked.id == "b"


def test_returns_none_when_all_excluded():
    blocked = _t("a", exclude=["w0"])
    assert select_next([blocked], [], _w("w0"), slots_free=1) is None


def test_requires_tag_match_picks_task():
    t = _t("a", requires=["vram_ge_24gb"])
    picked = select_next([t], [], _w(), slots_free=1, worker_tags=["vram_ge_24gb", "gpu_3090"])
    assert picked is not None and picked.id == "a"


def test_requires_tag_missing_is_skipped():
    demanding = _t("a", requires=["vram_ge_24gb"])
    permissive = _t("b", requires=None)
    picked = select_next(
        [demanding, permissive], [], _w(), slots_free=1, worker_tags=["vram_ge_8gb"]
    )
    assert picked is not None and picked.id == "b"


def test_requires_falls_back_when_no_match():
    t = _t("a", requires=["exotic_hardware"])
    assert select_next([t], [], _w(), slots_free=1, worker_tags=["common"]) is None


def test_requires_empty_works_without_tags():
    t = _t("a")
    picked = select_next([t], [], _w(), slots_free=1)  # no worker_tags at all
    assert picked is not None and picked.id == "a"


def test_should_admit_blocks_when_gpu_low():
    w = _w(gpu_mem_used=22000, gpu_mem_total=24000)  # 2 GB free
    assert should_admit(w, _wcfg(), min_gpu_free_mb=4000) is False


def test_should_admit_allows_when_gpu_headroom():
    w = _w(gpu_mem_used=4000, gpu_mem_total=24000)
    assert should_admit(w, _wcfg(), min_gpu_free_mb=4000) is True


def test_should_admit_fails_open_on_missing_metrics():
    w = _w()  # no gpu memory fields
    assert should_admit(w, _wcfg(), min_gpu_free_mb=4000) is True


def test_per_task_min_gpu_skips_task_when_low():
    big = _t("big", min_gpu_mem_mb=20000)
    small = _t("small")
    w = _w(gpu_mem_used=22000, gpu_mem_total=24000)  # 2 GB free
    picked = select_next([big, small], [], w, slots_free=1)
    assert picked is not None and picked.id == "small"


def test_per_task_min_gpu_fails_open_on_missing_metrics():
    big = _t("big", min_gpu_mem_mb=20000)
    picked = select_next([big], [], _w(), slots_free=1)  # no mem metrics
    assert picked is not None and picked.id == "big"


def _tp(tid, project, *, priority=5, created="2026-04-01T00:00:00"):
    return Task(
        id=tid,
        project=project,
        command="c",
        priority=priority,
        created_at=created,
    )


def test_fairness_fifo_is_default_and_picks_oldest_in_tier():
    older = _tp("a", "exp-A", created="2026-04-01T00:00:00")
    newer = _tp("b", "exp-B", created="2026-04-02T00:00:00")
    picked = select_next([older, newer], [], _w(), slots_free=1)
    assert picked.id == "a"


def test_fairness_weighted_rr_prefers_less_loaded_project():
    # Both queued tasks in the top tier; exp-A already has 2 runs, exp-B has 0.
    a1 = _tp("a1", "exp-A", created="2026-04-01T00:00:00")
    b1 = _tp("b1", "exp-B", created="2026-04-02T00:00:00")
    running = [_tp("r1", "exp-A"), _tp("r2", "exp-A")]
    picked = select_next([a1, b1], running, _w(), slots_free=1, fairness="weighted_rr")
    assert picked.id == "b1"


def test_fairness_weighted_rr_respects_priority_tier():
    # Higher-priority task wins even if its project is busier.
    high = _tp("hi", "exp-A", priority=10)
    low = _tp("lo", "exp-B", priority=5)
    running = [_tp("r1", "exp-A"), _tp("r2", "exp-A")]
    picked = select_next([high, low], running, _w(), slots_free=1, fairness="weighted_rr")
    assert picked.id == "hi"


def test_fairness_weighted_rr_tiebreak_oldest_created_at():
    a1 = _tp("a1", "exp-A", created="2026-04-01T00:00:00")
    b1 = _tp("b1", "exp-B", created="2026-04-02T00:00:00")
    # No running tasks at all — projects tied on load. Oldest wins.
    picked = select_next([a1, b1], [], _w(), slots_free=1, fairness="weighted_rr")
    assert picked.id == "a1"


def _tpref(tid, prefer=None, *, priority=5, exclude=None, created="2026-04-01T00:00:00"):
    return Task(
        id=tid,
        project="p",
        command="c",
        priority=priority,
        constraints=Constraints(
            prefer_worker=prefer,
            exclude_workers=exclude or [],
        ),
        created_at=created,
    )


def test_prefer_only_filters_to_matching_tasks():
    matched = _tpref("m", prefer="w0")
    other = _tpref("o", prefer="w1")
    plain = _tpref("p")  # no prefer
    picked = select_next([other, matched, plain], [], _w("w0"), slots_free=1, prefer_only=True)
    assert picked is not None and picked.id == "m"


def test_prefer_only_returns_none_when_no_match():
    other = _tpref("o", prefer="w1")
    plain = _tpref("p")
    picked = select_next([other, plain], [], _w("w0"), slots_free=1, prefer_only=True)
    assert picked is None


def test_prefer_match_wins_tie_in_top_tier():
    # Pass-2 (prefer_only=False): equal-priority queued — prefer-matched wins.
    # FIFO would have picked the older task; prefer flips that.
    plain = _tpref("plain", priority=5, created="2026-04-01T00:00:00")
    matched = _tpref("matched", prefer="w0", priority=5, created="2026-04-02T00:00:00")
    picked = select_next([plain, matched], [], _w("w0"), slots_free=1)
    assert picked is not None and picked.id == "matched"


def test_higher_priority_beats_prefer_match():
    # Prefer is a soft tie-breaker, not a priority bump. A higher-priority
    # non-matched task must still win.
    high_plain = _tpref("hi", priority=10)
    low_matched = _tpref("lo", prefer="w0", priority=5)
    picked = select_next([high_plain, low_matched], [], _w("w0"), slots_free=1)
    assert picked is not None and picked.id == "hi"


def test_prefer_does_not_gate_eligibility_in_pass_two():
    # Default (prefer_only=False) on the non-preferred worker still admits
    # the prefer-tagged task — prefer is soft, not a hard filter.
    matched = _tpref("m", prefer="w0", priority=5)
    picked = select_next([matched], [], _w("w1"), slots_free=1)
    assert picked is not None and picked.id == "m"


def test_prefer_combined_with_exclude_workers():
    # exclude_workers is hard; prefer is soft. A task excluded from w0 that
    # prefers w0 must NOT be admitted on w0 (exclude wins).
    weird = _tpref("weird", prefer="w0", exclude=["w0"])
    picked = select_next([weird], [], _w("w0"), slots_free=1)
    assert picked is None


def test_effective_priority_no_decay_is_noop():
    t = _tp("a", "p", priority=5, created="2026-04-01T00:00:00+00:00")
    now = datetime(2026, 4, 8, tzinfo=timezone.utc)
    assert effective_priority(t, decay_per_hour=0.0, now=now) == 5


def test_effective_priority_promotes_old_task():
    t = _tp("a", "p", priority=5, created="2026-04-01T00:00:00+00:00")
    # 4 hours old × 2/h decay => +8 => effective priority 13.
    now = datetime(2026, 4, 1, 4, 0, 0, tzinfo=timezone.utc)
    assert effective_priority(t, decay_per_hour=2.0, now=now) == 13


def test_decay_promotes_old_task_over_fresh_higher_priority():
    old = _tp("old", "p", priority=5, created="2026-04-01T00:00:00+00:00")
    fresh = _tp("fresh", "p", priority=9, created="2026-04-08T00:00:00+00:00")
    # After 7 days, old gets 5 + floor(168h * 0.1) = 5 + 16 = 21 > 9.
    now = datetime(2026, 4, 8, tzinfo=timezone.utc)
    picked = select_next(
        [old, fresh],
        [],
        _w(),
        slots_free=1,
        priority_decay_per_hour=0.1,
        now=now,
    )
    assert picked.id == "old"


def test_find_preemption_candidate_picks_low_priority_victim():
    import time as _time

    from odysseus.priority import find_preemption_candidate

    new_task = _tp("new", "p", priority=10)
    low = _tp("low", "p", priority=1)
    low.claimed_at = "2026-04-01T00:00:00+00:00"
    high = _tp("high", "p", priority=9)
    high.claimed_at = "2026-04-01T00:00:00+00:00"
    w = _w()
    worker_eligibility = {w.name: (w, set())}
    old_start = _time.monotonic() - 600  # 10 min ago
    running = [
        (low, w.name, old_start),
        (high, w.name, old_start),
    ]
    picked = find_preemption_candidate(
        new_task,
        running,
        worker_eligibility=worker_eligibility,
        gap=5,
        min_runtime_s=60.0,
    )
    assert picked is not None
    victim, wname = picked
    assert victim.id == "low"
    assert wname == w.name


def test_find_preemption_candidate_respects_min_runtime():
    import time as _time

    from odysseus.priority import find_preemption_candidate

    new_task = _tp("new", "p", priority=10)
    low = _tp("low", "p", priority=1)
    w = _w()
    running = [(low, w.name, _time.monotonic() - 10)]  # only 10s old
    assert (
        find_preemption_candidate(
            new_task,
            running,
            worker_eligibility={w.name: (w, set())},
            gap=5,
            min_runtime_s=60.0,
        )
        is None
    )


def test_find_preemption_candidate_needs_gap():
    import time as _time

    from odysseus.priority import find_preemption_candidate

    new_task = _tp("new", "p", priority=6)
    low = _tp("low", "p", priority=5)  # only 1 below
    w = _w()
    running = [(low, w.name, _time.monotonic() - 600)]
    assert (
        find_preemption_candidate(
            new_task,
            running,
            worker_eligibility={w.name: (w, set())},
            gap=5,
            min_runtime_s=60.0,
        )
        is None
    )


def test_find_preemption_candidate_skips_incompatible_worker():
    import time as _time

    from odysseus.priority import find_preemption_candidate

    new_task = _tp("new", "p", priority=10)
    new_task.constraints = Constraints(requires=["gpu_3090"])
    low = _tp("low", "p", priority=1)
    w_mismatch = _w(name="w-weak")
    running = [(low, w_mismatch.name, _time.monotonic() - 600)]
    # worker-weak has no matching tags, so new_task can't run there, so
    # no victim candidate.
    assert (
        find_preemption_candidate(
            new_task,
            running,
            worker_eligibility={w_mismatch.name: (w_mismatch, {"gpu_2080ti"})},
            gap=5,
            min_runtime_s=60.0,
        )
        is None
    )


def test_decay_zero_keeps_original_order():
    old = _tp("old", "p", priority=5, created="2026-04-01T00:00:00+00:00")
    fresh = _tp("fresh", "p", priority=9, created="2026-04-08T00:00:00+00:00")
    picked = select_next(
        [fresh, old],
        [],
        _w(),
        slots_free=1,  # queue order: fresh first (higher priority)
        priority_decay_per_hour=0.0,
    )
    assert picked.id == "fresh"
