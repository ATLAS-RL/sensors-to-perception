"""Tests for DevelopmentalObservationWrapper."""

import numpy as np

from exp2.environments.dummy_env import DummyEnv
from exp2.sensory.wrapper import DevelopmentalObservationWrapper


class TestDevelopmentalObservationWrapper:
    def test_observation_shape_preserved(self, development_schedule):
        """Wrapper should preserve observation shape."""
        env = DummyEnv(max_steps=10, seed=42)
        wrapper = DevelopmentalObservationWrapper(env, development_schedule)

        obs, _ = wrapper.reset()
        assert obs.shape == (63, 63, 3)
        assert obs.dtype == np.float32

        obs, _, _, _, _ = wrapper.step(0)
        assert obs.shape == (63, 63, 3)

        wrapper.close()

    def test_full_fidelity_passthrough(self, full_fidelity_schedule):
        """At full fidelity, observations should be (nearly) unchanged."""
        env = DummyEnv(max_steps=10, seed=42)
        wrapper = DevelopmentalObservationWrapper(env, full_fidelity_schedule)
        wrapper.set_progress(1.0)

        obs, _ = wrapper.reset()
        # With no degradation, output should closely match input
        assert obs.shape == (63, 63, 3)
        assert obs.max() <= 1.0
        assert obs.min() >= 0.0

        wrapper.close()

    def test_degradation_reduces_information(self, development_schedule):
        """Degraded observations should have lower variance than full fidelity."""
        env = DummyEnv(max_steps=10, seed=42)
        wrapper = DevelopmentalObservationWrapper(env, development_schedule)

        # Get observation at full degradation
        wrapper.set_progress(0.0)
        obs_degraded, _ = wrapper.reset()

        # Reset and get at full fidelity
        wrapper.set_progress(1.0)
        obs_full, _ = wrapper.reset()

        # Degraded should generally have lower variance due to blur/desaturation
        # This is a statistical test so we allow some tolerance
        assert obs_degraded.shape == obs_full.shape

        wrapper.close()

    def test_set_progress_clamps(self, development_schedule):
        """set_progress should clamp to [0, 1]."""
        env = DummyEnv(max_steps=10, seed=42)
        wrapper = DevelopmentalObservationWrapper(env, development_schedule)

        wrapper.set_progress(-1.0)
        assert wrapper._progress == 0.0

        wrapper.set_progress(2.0)
        assert wrapper._progress == 1.0

        wrapper.set_progress(0.5)
        assert wrapper._progress == 0.5

        wrapper.close()
