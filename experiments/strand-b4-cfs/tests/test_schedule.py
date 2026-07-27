import pytest

from exp6.sensory.schedule import CFSSchedule, schedule_for_condition


def test_sigmoid_bounds():
    s = CFSSchedule(freq_cutoff_start=0.25, freq_cutoff_end=1.0, k=12, midpoint=0.5)
    assert s.get_freq_cutoff(0.0) == pytest.approx(0.25, abs=0.01)
    assert s.get_freq_cutoff(1.0) == pytest.approx(1.0, abs=0.01)
    assert 0.25 < s.get_freq_cutoff(0.5) < 1.0


def test_sigmoid_monotone():
    s = CFSSchedule()
    ps = [i / 10 for i in range(11)]
    vals = [s.get_freq_cutoff(p) for p in ps]
    for a, b in zip(vals, vals[1:]):
        assert b >= a - 1e-6  # monotone non-decreasing


def test_coupling_phase_shifts_input_axis():
    s_lag = CFSSchedule(coupling_phase=+0.1)
    s_lead = CFSSchedule(coupling_phase=-0.1)
    # Lag should give smaller cutoff at midpoint vs no-phase
    assert s_lag.get_freq_cutoff(0.5) < s_lead.get_freq_cutoff(0.5)


def test_kernel_radius_bounds():
    s = CFSSchedule(kernel_radius_start=1.5, kernel_radius_end=4.0)
    assert s.get_kernel_radius(0.0) == pytest.approx(1.5, abs=0.02)
    assert s.get_kernel_radius(1.0) == pytest.approx(4.0, abs=0.02)


def test_cbs_sigma_linear_decay():
    s = CFSSchedule(cbs_sigma_start=1.0, cbs_sigma_end=0.0)
    assert s.get_cbs_sigma(0.0) == pytest.approx(1.0)
    assert s.get_cbs_sigma(0.5) == pytest.approx(0.5)
    assert s.get_cbs_sigma(1.0) == pytest.approx(0.0)


def test_presets_set_flags():
    assert schedule_for_condition("pixel_baseline").input_mode == "identity"
    assert schedule_for_condition("pixel_baseline").network_mode == "identity"
    assert schedule_for_condition("cfs_input").input_mode == "dct_bandpass"
    assert schedule_for_condition("cfs_net").network_mode == "kernel_mask"
    s = schedule_for_condition("cfs_coupled")
    assert s.input_mode == "dct_bandpass" and s.network_mode == "kernel_mask"
    assert schedule_for_condition("cbs_baseline").network_mode == "cbs"
    assert schedule_for_condition("blur_baseline").input_mode == "blur"


def test_preset_overrides():
    s = schedule_for_condition("cfs_coupled", k=8.0, midpoint=0.3)
    assert s.k == 8.0 and s.midpoint == 0.3


def test_unknown_condition_raises():
    with pytest.raises(ValueError):
        schedule_for_condition("nonsense")
