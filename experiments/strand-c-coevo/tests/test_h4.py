"""C-H4 contrasts are ordered by mean reward weight, irrespective of fitness."""

import json
from pathlib import Path

import numpy as np
import pytest

from exp5.analysis.interaction_analysis import conditional_hedges_g, conditional_reward_contrast
from scripts.analyze_phase3 import _collect_phase1_evals, _h4_conditional, _h4_report


def test_median_and_quartile_ties_go_up_and_missing_tails_stay_missing():
    # The 12 scores equal to the median belong to the full half.
    scores = np.repeat([1, 0], [12, 4])
    weights = np.r_[np.repeat(np.arange(6), 2), 6, 7, 8, 9]
    fitness = -np.arange(16)
    global_row = conditional_reward_contrast(fitness, weights, scores, "full", "global")
    assert global_row == {"counts_q1_to_q4": [4, 4, 4, 0], "g": None}
    assert np.isnan(conditional_hedges_g(fitness, weights, scores, "full"))

    # Local cuts are 1, 2.5, 4. Q4 contains -8 through -11 and Q1 contains 0, -1.
    local = conditional_reward_contrast(fitness, weights, scores, "full", "within_regime")
    assert local["counts_q1_to_q4"] == [2, 4, 2, 4]
    assert local["g"] == pytest.approx(-9 / np.sqrt(5.5 / 4) * (1 - 3 / 15))


@pytest.mark.parametrize("grouping", ["global", "within_regime"])
def test_unsupported_contrasts(grouping):
    for weights, scores, fitness in [
        (np.arange(8), np.arange(8), np.arange(8)),  # one or zero rows per tail
        (np.ones(16), np.arange(16), np.arange(16)),  # one occupied weight bin
        (np.arange(16), np.ones(16), np.arange(16)),  # empty full half
        (np.tile(np.arange(8), 2), np.arange(16), np.ones(16)),  # zero pooled SD
    ]:
        assert np.isnan(conditional_hedges_g(fitness, weights, scores, "full", grouping))


def test_report_keeps_undefined_gaps_out_of_arithmetic():
    report = _h4_conditional(np.arange(8), np.ones((8, 18)))
    json.dumps(report, allow_nan=False)
    assert "unestimated" in "\n".join(_h4_report(report))
    for axis in report["axes"].values():
        for row in axis.values():
            assert row["signed_gap"] is None and row["magnitude_gap"] is None


def test_saved_phase1_quartiles():
    root = Path(__file__).resolve().parents[1] / "tmp/phase1"
    if not root.is_dir():
        pytest.skip("Historical Phase 1 inputs are in the thesis release")
    fitness, xs, trajectories = _collect_phase1_evals(root)
    assert trajectories == 40
    assert len(fitness) == 3200
    report = _h4_conditional(fitness, xs)
    balanced = [400] * 4
    expected = {
        ("registered_naive", "global"): (
            [400, 399, 392, 409],
            [400, 401, 408, 391],
            -0.359913,
            -0.407767,
        ),
        ("registered_naive", "within_regime"): (balanced, balanced, -0.344941, -0.408487),
        ("post_hoc_corrected", "global"): (
            [405, 406, 397, 392],
            [395, 394, 403, 408],
            -0.318449,
            -0.444062,
        ),
        ("post_hoc_corrected", "within_regime"): (balanced, balanced, -0.318327, -0.436484),
    }
    for (axis, grouping), (full, imp, g_full, g_imp) in expected.items():
        row = report["axes"][axis][grouping]
        assert row["full"]["counts_q1_to_q4"] == full
        assert row["impoverished"]["counts_q1_to_q4"] == imp
        assert row["full"]["g"] == pytest.approx(g_full, abs=5e-7)
        assert row["impoverished"]["g"] == pytest.approx(g_imp, abs=5e-7)
        assert row["signed_gap"] == pytest.approx(g_imp - g_full, abs=1e-6)
        assert row["magnitude_gap"] == pytest.approx(abs(g_imp) - abs(g_full), abs=1e-6)
    text = "\n".join(_h4_report(report))
    assert "Q4 minus Q1" in text
    assert "400/399/392/409 | -0.360 | 400/401/408/391 | -0.408 | -0.048 | +0.048" in text
