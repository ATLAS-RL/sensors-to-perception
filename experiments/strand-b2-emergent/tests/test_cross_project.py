"""Regression checks for the Phase 1 pixel-minus-mask comparison."""

import pytest

from scripts.analyze_cross_project import format_md


def phase1_report(**means):
    rows = {
        name: {"mean": mean, "n": 10, "ci_lo": mean, "ci_hi": mean, "unique_top1_mean": 1}
        for name, mean in means.items()
    }
    return format_md({}, {}, {"phase1": rows})


def test_pixel_margins_use_unrounded_rivals():
    report = phase1_report(
        pixel_baseline=0.68, onehot_center=143 / 300, uniform_mask=0.42, learned=0.32
    )
    assert "minimum pixel margin was **+20.33 pp** against `onehot_center`" in report
    assert "maximum was **+36.00 pp** against `learned`" in report
    assert "← **winner** | n/a" in report
    assert "≥" not in report


@pytest.mark.parametrize("mask", [0.3, 0.1 + 0.2])
def test_pixel_tie(mask):
    report = phase1_report(pixel_baseline=0.3, mask=mask, other=0.2)
    assert "Pixels tied for first" in report
    assert report.count("← **tied for first**") == 2
    assert "**+0.00 pp**" in report
    assert "**winner**" not in report


def test_pixel_loses_to_every_rival():
    report = phase1_report(pixel_baseline=0.3, best=0.7, other=0.5)
    assert "Pixels trailed the best mask" in report
    assert "← **winner** | -40.00" in report
    assert "minimum pixel margin was **-40.00 pp** against `best`" in report
    assert "maximum was **-20.00 pp** against `other`" in report


@pytest.mark.parametrize("means", [{}, {"pixel_baseline": 0.5}, {"mask": 0.7}])
def test_no_comparison(means):
    report = phase1_report(**means)
    assert "No comparison available" in report
    assert "**winner**" not in report
    assert "minimum pixel margin" not in report
