"""Tests for SensorySchedule."""

import numpy as np


class TestSensorySchedule:
    def test_full_fidelity_at_end(self, development_schedule):
        """At p=1.0, fidelity should be near end values."""
        fidelity = development_schedule.get_fidelity(1.0)
        assert fidelity["blur_sigma"] < 0.1  # Near 0.0
        assert fidelity["resolution"] > 62.0  # Near 63.0
        assert fidelity["fov_pct"] > 0.99  # Near 1.0
        assert fidelity["color_alpha"] > 0.99  # Near 1.0

    def test_degraded_at_start(self, development_schedule):
        """At p=0.0, fidelity should be near start values."""
        fidelity = development_schedule.get_fidelity(0.0)
        assert fidelity["blur_sigma"] > 1.5  # Near 2.0
        assert fidelity["resolution"] < 50.0  # Near 48.0
        assert fidelity["fov_pct"] < 0.80  # Near 0.7
        assert fidelity["color_alpha"] < 0.55  # Near 0.5

    def test_monotonic_transition(self, development_schedule):
        """Fidelity should improve monotonically."""
        progress_steps = np.linspace(0, 1, 20)
        prev_fidelity = development_schedule.get_fidelity(0.0)

        for p in progress_steps[1:]:
            fidelity = development_schedule.get_fidelity(p)
            # Blur should decrease (improve)
            assert fidelity["blur_sigma"] <= prev_fidelity["blur_sigma"] + 0.01
            # Resolution should increase
            assert fidelity["resolution"] >= prev_fidelity["resolution"] - 0.01
            prev_fidelity = fidelity

    def test_progress_clipping(self, development_schedule):
        """Progress outside [0, 1] should be clipped."""
        f_neg = development_schedule.get_fidelity(-0.5)
        f_zero = development_schedule.get_fidelity(0.0)
        assert abs(f_neg["blur_sigma"] - f_zero["blur_sigma"]) < 0.001

        f_over = development_schedule.get_fidelity(1.5)
        f_one = development_schedule.get_fidelity(1.0)
        assert abs(f_over["blur_sigma"] - f_one["blur_sigma"]) < 0.001

    def test_no_degradation_schedule(self, full_fidelity_schedule):
        """Full fidelity schedule should have no degradation at any point."""
        for p in [0.0, 0.5, 1.0]:
            fidelity = full_fidelity_schedule.get_fidelity(p)
            assert abs(fidelity["blur_sigma"]) < 0.01
            assert abs(fidelity["resolution"] - 63.0) < 0.01
            assert abs(fidelity["fov_pct"] - 1.0) < 0.01
            assert abs(fidelity["color_alpha"] - 1.0) < 0.01

    def test_fidelity_keys(self, development_schedule):
        """Fidelity dict should have expected keys."""
        fidelity = development_schedule.get_fidelity(0.5)
        assert set(fidelity.keys()) == {"blur_sigma", "resolution", "fov_pct", "color_alpha"}
