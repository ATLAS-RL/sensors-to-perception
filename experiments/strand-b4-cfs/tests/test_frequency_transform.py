import numpy as np
import pytest

from exp6.sensory.frequency import build_radial_mask, dct_bandpass, dct_lowpass


def test_full_band_round_trip():
    rng = np.random.default_rng(0)
    obs = rng.random((63, 63, 3)).astype(np.float32)
    out = dct_bandpass(obs, f_lo=0.0, f_hi=1.0)
    # Full-band retains the original (ortho DCT) up to float32 round-trip.
    # scipy.fft.dctn in float32 accumulates ~1e-4 across a 63-point 2-D
    # transform; most coefficients agree to 1e-5, a handful drift to ~3e-4.
    # Check elementwise with a generous tolerance plus a tight mean-abs-error
    # sanity floor so gross errors still fail.
    err = np.abs(out - obs)
    assert err.max() < 1e-3
    assert err.mean() < 1e-5


def test_dc_only_produces_flat_channels():
    rng = np.random.default_rng(0)
    obs = rng.random((63, 63, 3)).astype(np.float32)
    out = dct_bandpass(obs, f_lo=0.0, f_hi=0.01)
    for c in range(3):
        # DC-only reconstruction gives a uniform image (the channel mean).
        assert out[:, :, c].std() < 5e-2


def test_lowpass_reduces_high_frequency_energy():
    # Pure high-freq pattern: checkerboard.
    ij = np.arange(63)
    grid = ((ij[:, None] + ij[None, :]) % 2).astype(np.float32)
    obs = np.stack([grid, grid, grid], axis=-1)
    low = dct_lowpass(obs, f_hi=0.1)
    # Output should be nearly uniform.
    assert low.std() < 0.3


def test_output_range_clipped():
    rng = np.random.default_rng(0)
    obs = rng.random((63, 63, 3)).astype(np.float32)
    out = dct_bandpass(obs, 0.0, 0.5)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_mask_monotone_cover():
    m_low = build_radial_mask(63, 0.0, 0.25)
    m_high = build_radial_mask(63, 0.0, 1.0)
    assert m_high.sum() > m_low.sum()
    # Low-pass mask should cover DC.
    assert m_low[0, 0] == 1.0


def test_non_square_raises():
    obs = np.zeros((63, 32, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        dct_bandpass(obs, 0.0, 1.0)
