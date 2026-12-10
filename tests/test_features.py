import numpy as np
import pytest

from vibdiag.features import (
    FEATURE_NAMES,
    amplitude_spectrum,
    candidate_bands,
    envelope_spectrum,
    estimate_rpm,
    extract_features,
    feature_vector,
    peak_near,
    time_features,
    velocity_rms,
    velocity_spectrum,
)
from vibdiag.signals import G, simulate, velocity_to_accel_amplitude

FS = 12000.0


def _sine(f, amp, fs=FS, dur=1.0):
    t = np.arange(int(fs * dur)) / fs
    return amp * np.sin(2 * np.pi * f * t)


def test_amplitude_spectrum_recovers_sine_amplitude():
    freqs, amps = amplitude_spectrum(_sine(120.0, 0.5), FS)
    assert peak_near(freqs, amps, 120.0) == pytest.approx(0.5, rel=0.02)


def test_velocity_from_acceleration_is_correct():
    # 4.5 mm/s RMS at 50 Hz
    x = _sine(50.0, velocity_to_accel_amplitude(4.5, 50.0))
    assert velocity_rms(x, FS) == pytest.approx(4.5, rel=0.02)
    freqs, v = velocity_spectrum(x, FS)
    assert peak_near(freqs, v, 50.0) == pytest.approx(4.5, rel=0.03)


def test_velocity_rms_ignores_out_of_band_content():
    x = _sine(3000.0, 1.0)  # strong, but above the 10-1000 Hz ISO band
    assert velocity_rms(x, FS) < 0.01


def test_gaussian_noise_has_kurtosis_three():
    x = np.random.default_rng(0).normal(0, 1, 200_000)
    f = time_features(x)
    assert f["kurtosis"] == pytest.approx(3.0, abs=0.05)
    assert f["crest_factor"] > 3


def test_time_features_of_constant_signal_are_zero():
    assert all(v == 0 for v in time_features(np.ones(1000)).values())


def test_candidate_bands_fit_below_nyquist():
    for fs in (4000, 12000, 25600, 48000):
        for lo, hi in candidate_bands(fs):
            assert 0 < lo < hi <= 0.45 * fs


def test_envelope_spectrum_shows_bpfo_for_outer_race():
    sig = simulate("outer_race", rpm=1800, seed=1)
    freqs, amps, band, k = envelope_spectrum(sig.accel_g, FS)
    bpfo = 3.5848 * 30
    assert peak_near(freqs, amps, bpfo) > 10 * np.median(amps[(freqs > 5) & (freqs < 900)])
    assert k > 6


@pytest.mark.parametrize("true_rpm", [1475.0, 1780.0, 2950.0])
def test_estimate_rpm_corrects_nameplate_error(true_rpm):
    sig = simulate("imbalance", rpm=true_rpm, seed=3)
    est = estimate_rpm(sig.accel_g, FS, nominal_rpm=true_rpm * 1.03)
    assert est == pytest.approx(true_rpm, rel=0.003)


def test_estimate_rpm_falls_back_without_peak():
    x = np.random.default_rng(1).normal(0, 0.05, int(FS))
    assert estimate_rpm(x, FS, 1800) == 1800


def test_feature_vector_has_all_names_and_is_finite():
    feats = extract_features(simulate("looseness", seed=4).accel_g, FS, 1800)
    vec = feature_vector(feats)
    assert vec.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(vec))


def test_bearing_features_are_speed_invariant():
    lo = extract_features(simulate("inner_race", rpm=1200, seed=5).accel_g, FS, 1200)
    hi = extract_features(simulate("inner_race", rpm=3000, seed=5).accel_g, FS, 3000)
    assert lo["env_bpfi_db"] > 12 and hi["env_bpfi_db"] > 12


@pytest.mark.parametrize("bad", [np.zeros((10, 10)), np.zeros(100)])
def test_extract_features_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        extract_features(bad, FS, 1800)


def test_g_constant():
    assert G == pytest.approx(9.80665)
