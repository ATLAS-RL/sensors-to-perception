"""Slice-01 ablation driver: flat odysseus index -> (candidate, arm, offset).

Pins the locked design (preregistration.md Section 3): k=5 candidates, equal-n
six-seed arms, the shared-first-three-seeds structure. The equal-n check guards
against the tierb bug (reward contiguous was n=4).
"""

import importlib

m = importlib.import_module("scripts.enqueue_ablation_reeval")


def test_task_count_and_mapping():
    assert len(m.TASKS) == 60  # 5 candidates x (6 paired + 6 contig)
    assert m.task_for_index(0) == ("2345", "paired", 10000)
    assert m.task_for_index(5) == ("2345", "paired", 20002)
    assert m.task_for_index(6) == ("2345", "contig", 10000)
    assert m.task_for_index(11) == ("2345", "contig", 10005)
    assert m.task_for_index(59) == ("8888", "contig", 10005)


def test_arms_are_equal_n_six():
    paired = [t for t in m.TASKS if t[1] == "paired"]
    contig = [t for t in m.TASKS if t[1] == "contig"]
    assert len(paired) == 30 and len(contig) == 30  # equal-n (fixes the tierb bug)
    assert sorted({t[2] for t in paired}) == [10000, 10001, 10002, 20000, 20001, 20002]
    assert sorted({t[2] for t in contig}) == [10000, 10001, 10002, 10003, 10004, 10005]


def test_shared_first_three_seeds():
    # Both arms share offsets 10000/10001/10002 so the contrast isolates structure.
    paired_offsets = {t[2] for t in m.TASKS if t[1] == "paired"}
    contig_offsets = {t[2] for t in m.TASKS if t[1] == "contig"}
    assert {10000, 10001, 10002} <= (paired_offsets & contig_offsets)
