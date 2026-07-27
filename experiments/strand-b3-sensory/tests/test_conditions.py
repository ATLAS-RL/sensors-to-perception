"""Tests for experimental condition definitions."""

import pytest

from exp2.sensory.conditions import (
    absolute_clearing,
    anti_bio_order,
    bio_order,
    blur_color_absolute,
    blur_first,
    blur_only,
    blur_only_absolute,
    clearing_with_intensity,
    color_only,
    color_only_absolute,
    early_clearing,
    fixed_heavy,
    fixed_mild,
    fov_only,
    full_perception,
    heavy_degradation,
    inverse_development,
    late_clearing,
    linear_development,
    mid_clearing,
    mild_degradation,
    minimal_degradation,
    moderate_degradation,
    random_order,
    resolution_only,
    severe_degradation,
    simultaneous,
)
from exp2.sensory.schedule import SensorySchedule


class TestConditions:
    """Test all condition factory functions."""

    @pytest.mark.parametrize(
        "condition_fn",
        [
            full_perception,
            fixed_mild,
            fixed_heavy,
            linear_development,
            inverse_development,
            bio_order,
            anti_bio_order,
            simultaneous,
            blur_first,
            minimal_degradation,
            mild_degradation,
            moderate_degradation,
            heavy_degradation,
            severe_degradation,
        ],
    )
    def test_returns_schedule_and_mode(self, condition_fn):
        """Each condition should return (SensorySchedule, str) tuple."""
        result = condition_fn()
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], SensorySchedule)
        assert isinstance(result[1], str)
        assert result[1] in ("fixed_1.0", "fixed_0.0", "linear", "inverse")

    @pytest.mark.parametrize(
        "condition_fn",
        [
            early_clearing,
            mid_clearing,
            late_clearing,
            blur_only,
            resolution_only,
            fov_only,
            color_only,
        ],
    )
    def test_parameterized_conditions(self, condition_fn):
        """Parameterized conditions should accept clear_by."""
        result = condition_fn(clear_by=0.30)
        assert isinstance(result[0], SensorySchedule)
        assert isinstance(result[1], str)

    def test_full_perception_no_degradation(self):
        """Full perception should produce no degradation."""
        schedule, mode = full_perception()
        assert mode == "fixed_1.0"
        fidelity = schedule.get_fidelity(0.0)
        assert abs(fidelity["blur_sigma"]) < 0.01
        assert abs(fidelity["resolution"] - 63.0) < 0.01
        assert abs(fidelity["fov_pct"] - 1.0) < 0.01
        assert abs(fidelity["color_alpha"] - 1.0) < 0.01

    def test_early_vs_late_midpoints(self):
        """Early clearing should have earlier midpoints than late clearing."""
        early_sched, _ = early_clearing(0.20)
        late_sched, _ = late_clearing(0.80)

        # All midpoints should be earlier for early clearing
        assert early_sched.blur_midpoint < late_sched.blur_midpoint
        assert early_sched.resolution_midpoint < late_sched.resolution_midpoint

    def test_random_order_deterministic(self):
        """Random order with same seed should be deterministic."""
        r1 = random_order(seed=42)
        r2 = random_order(seed=42)
        assert r1[0].blur_midpoint == r2[0].blur_midpoint
        assert r1[0].resolution_midpoint == r2[0].resolution_midpoint

    def test_single_dimension_isolation(self):
        """Single-dim conditions should only degrade their dimension."""
        blur_sched, _ = blur_only()
        fidelity = blur_sched.get_fidelity(0.0)
        # Non-blur dimensions should be at full fidelity
        assert abs(fidelity["resolution"] - 63.0) < 0.01
        assert abs(fidelity["fov_pct"] - 1.0) < 0.01
        assert abs(fidelity["color_alpha"] - 1.0) < 0.01
        # Blur should be degraded
        assert fidelity["blur_sigma"] > 1.0

    def test_absolute_clearing_computes_fraction(self):
        """absolute_clearing should produce the same schedule as clearing_with_intensity."""
        abs_sched, abs_mode = absolute_clearing(1000, 10000)
        frac_sched, frac_mode = clearing_with_intensity(0.1)
        assert abs_mode == frac_mode
        assert abs_sched.blur_midpoint == pytest.approx(frac_sched.blur_midpoint)
        assert abs_sched.resolution_midpoint == pytest.approx(frac_sched.resolution_midpoint)
        assert abs_sched.fov_midpoint == pytest.approx(frac_sched.fov_midpoint)
        assert abs_sched.color_midpoint == pytest.approx(frac_sched.color_midpoint)

    def test_absolute_clearing_scales_with_total(self):
        """Same clearing_step at different totals should produce different fractions."""
        sched_short, _ = absolute_clearing(1000, 10000)  # clear_by = 0.10
        sched_long, _ = absolute_clearing(1000, 100000)  # clear_by = 0.01
        assert sched_short.blur_midpoint > sched_long.blur_midpoint

    def test_clearing_with_intensity_severe(self):
        """Severe intensity should produce more degradation than heavy."""
        severe_sched, _ = clearing_with_intensity(0.2, "severe")
        heavy_sched, _ = clearing_with_intensity(0.2, "heavy")
        assert severe_sched.blur_start_sigma > heavy_sched.blur_start_sigma
        assert severe_sched.resolution_start < heavy_sched.resolution_start

    @pytest.mark.parametrize(
        "condition_fn,kwargs",
        [
            (blur_only_absolute, {"clearing_step": 2500, "total_timesteps": 25000}),
            (color_only_absolute, {"clearing_step": 2500, "total_timesteps": 25000}),
            (blur_color_absolute, {"clearing_step": 2500, "total_timesteps": 25000}),
        ],
    )
    def test_absolute_single_dim_returns_schedule(self, condition_fn, kwargs):
        """Single-dim absolute helpers should return (SensorySchedule, 'linear')."""
        result = condition_fn(**kwargs)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], SensorySchedule)
        assert result[1] == "linear"

    def test_blur_only_absolute_isolates_blur(self):
        """blur_only_absolute should only degrade blur."""
        sched, _ = blur_only_absolute(2500, 25000, blur_sigma=1.5)
        fidelity = sched.get_fidelity(0.0)
        assert fidelity["blur_sigma"] > 1.0
        assert abs(fidelity["resolution"] - 63.0) < 0.01
        assert abs(fidelity["fov_pct"] - 1.0) < 0.01
        assert abs(fidelity["color_alpha"] - 1.0) < 0.01

    def test_color_only_absolute_isolates_color(self):
        """color_only_absolute should only degrade color."""
        sched, _ = color_only_absolute(2500, 25000, color_alpha=0.7)
        fidelity = sched.get_fidelity(0.0)
        assert abs(fidelity["blur_sigma"]) < 0.01
        assert abs(fidelity["resolution"] - 63.0) < 0.01
        assert abs(fidelity["fov_pct"] - 1.0) < 0.01
        assert fidelity["color_alpha"] < 0.8

    def test_blur_color_absolute_degrades_both(self):
        """blur_color_absolute should degrade blur and color only."""
        sched, _ = blur_color_absolute(2500, 25000, blur_sigma=1.5, color_alpha=0.7)
        fidelity = sched.get_fidelity(0.0)
        assert fidelity["blur_sigma"] > 1.0
        assert fidelity["color_alpha"] < 0.8
        assert abs(fidelity["resolution"] - 63.0) < 0.01
        assert abs(fidelity["fov_pct"] - 1.0) < 0.01
