"""Tests for SensoryScheduleSpace and JointDesignSpace.

These tests do not import Craftax/JAX — they are pure-numpy and can run
on Mac for Phase 0 validation.
"""

from __future__ import annotations

import numpy as np
import pytest

from exp5.design_spaces.joint import JointDesignSpace
from exp5.design_spaces.sensory_schedules import GENE_NAMES, SensoryScheduleSpace
from exp5.sensory.schedule import SensorySchedule

# ---------------------------------------------------------------------------
# SensoryScheduleSpace
# ---------------------------------------------------------------------------


def test_sensory_space_dimensionality():
    sp = SensoryScheduleSpace()
    assert sp.dimensionality == 13
    assert len(GENE_NAMES) == 13


def test_sensory_space_bounds_shape():
    sp = SensoryScheduleSpace()
    lo, hi = sp.bounds()
    assert lo.shape == (13,) and hi.shape == (13,)
    assert np.all(lo == 0.0) and np.all(hi == 1.0)


def test_sensory_space_native_bounds_are_ordered():
    sp = SensoryScheduleSpace()
    lo, hi = sp.native_bounds()
    assert np.all(hi > lo), "all upper bounds must strictly exceed lower bounds"


def test_sensory_space_sample_shape_and_range():
    sp = SensoryScheduleSpace()
    rng = np.random.default_rng(42)
    for _ in range(20):
        x = sp.sample(rng)
        assert x.shape == (13,)
        assert np.all(x >= 0.0) and np.all(x <= 1.0)


def test_sensory_space_decode_returns_schedule_with_correct_bounds():
    sp = SensoryScheduleSpace()
    lo_n, hi_n = sp.native_bounds()

    # Zero-vector → every field at its lower bound.
    sched = sp.decode(np.zeros(13))
    assert isinstance(sched, SensorySchedule)
    assert sched.blur_start_sigma == lo_n[0]
    assert sched.resolution_start == lo_n[3]
    assert sched.fov_start == lo_n[6]
    assert sched.sigmoid_k == lo_n[12]

    # Ones-vector → every field at its upper bound.
    sched = sp.decode(np.ones(13))
    assert sched.blur_end_sigma == hi_n[1]
    assert sched.resolution_end == hi_n[4]
    assert sched.color_end_alpha == hi_n[10]
    assert sched.sigmoid_k == hi_n[12]


def test_sensory_space_clipping():
    sp = SensoryScheduleSpace()
    # Out-of-range input should clip, not raise.
    sched_neg = sp.decode(-0.5 * np.ones(13))
    sched_zero = sp.decode(np.zeros(13))
    assert sched_neg.blur_start_sigma == sched_zero.blur_start_sigma

    sched_big = sp.decode(2.0 * np.ones(13))
    sched_one = sp.decode(np.ones(13))
    assert sched_big.blur_end_sigma == sched_one.blur_end_sigma


def test_sensory_space_shape_mismatch_raises():
    sp = SensoryScheduleSpace()
    with pytest.raises(ValueError):
        sp.decode(np.zeros(5))


def test_sensory_space_encode_decode_round_trip():
    sp = SensoryScheduleSpace()
    rng = np.random.default_rng(0)
    for _ in range(30):
        x = rng.random(13)
        sched = sp.decode(x)
        x2 = sp.encode(sched)
        assert x.shape == x2.shape
        np.testing.assert_allclose(x, x2, atol=1e-9)


def test_sensory_schedule_get_fidelity_monotonic_in_simple_case():
    """When start < end on a dimension, get_fidelity should be non-decreasing in progress p.

    This property is inherited from SensorySchedule but exercised through the space's decode
    path to confirm we produce a well-formed schedule.
    """
    sp = SensoryScheduleSpace()
    # Set blur_start=0 (sharp), blur_end=5 (very blurry) via the space.
    # start=0, end=1 in normalized space: blur_sigma ∈ [0, 5] → blur_start=0, blur_end=5.
    x = np.zeros(13)
    x[1] = 1.0  # blur_end_sigma → 5.0
    x[2] = 0.5  # blur_midpoint → 0.5
    x[12] = 0.5  # sigmoid_k → mid-range
    sched = sp.decode(x)

    progresses = np.linspace(0.0, 1.0, 11)
    sigmas = [sched.get_fidelity(p)["blur_sigma"] for p in progresses]
    # Blur sigma should increase monotonically with progress (start=0, end=5).
    diffs = np.diff(sigmas)
    assert np.all(diffs >= -1e-9), f"blur_sigma not monotonic: {sigmas}"


# ---------------------------------------------------------------------------
# JointDesignSpace
# ---------------------------------------------------------------------------


def test_joint_space_dimensionality_is_18():
    js = JointDesignSpace()
    assert js.dimensionality == 18


def test_joint_space_slice_indices():
    js = JointDesignSpace()
    assert js.reward_slice == slice(0, 5)
    assert js.sensory_slice == slice(5, 18)


def test_joint_space_bounds_shape():
    js = JointDesignSpace()
    lo, hi = js.bounds()
    assert lo.shape == (18,) and hi.shape == (18,)
    assert np.all(lo == 0.0) and np.all(hi == 1.0)


def test_joint_space_sample_shape_and_range():
    js = JointDesignSpace()
    rng = np.random.default_rng(0)
    for _ in range(10):
        x = js.sample(rng)
        assert x.shape == (18,)
        assert np.all(x >= 0.0) and np.all(x <= 1.0)


def test_joint_space_decode_returns_tuple():
    js = JointDesignSpace()
    rng = np.random.default_rng(123)
    x = js.sample(rng)
    chromosome, schedule = js.decode(x)
    # Chromosome type check via structural interface
    assert hasattr(chromosome, "to_array"), "RewardWeightChromosome.to_array missing"
    assert isinstance(schedule, SensorySchedule)


def test_joint_space_decode_is_a_split_not_a_combine():
    """First 5 decoded dims match reward-only decode; next 13 match sensory-only decode."""
    js = JointDesignSpace()
    rng = np.random.default_rng(7)
    x = js.sample(rng)

    chromosome_joint, schedule_joint = js.decode(x)
    chromosome_solo = js.reward_space.decode(x[:5])
    schedule_solo = js.sensory_space.decode(x[5:])

    np.testing.assert_allclose(
        np.asarray(chromosome_joint.to_array(), dtype=float),
        np.asarray(chromosome_solo.to_array(), dtype=float),
    )
    assert schedule_joint == schedule_solo


def test_joint_space_encode_decode_round_trip():
    js = JointDesignSpace()
    rng = np.random.default_rng(99)
    for _ in range(20):
        x = rng.random(18)
        chromosome, schedule = js.decode(x)
        x2 = js.encode(chromosome, schedule)
        # Sensory half round-trips exactly; reward half uses float32 chromosome arrays so
        # allow a tight tolerance.
        np.testing.assert_allclose(x[5:], x2[5:], atol=1e-9)
        np.testing.assert_allclose(x[:5], x2[:5], atol=1e-6)


def test_joint_space_shape_mismatch_raises():
    js = JointDesignSpace()
    with pytest.raises(ValueError):
        js.decode(np.zeros(17))
    with pytest.raises(ValueError):
        js.decode(np.zeros(19))
