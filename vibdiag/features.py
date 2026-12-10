"""Feature extraction: time-domain statistics, velocity orders and envelope analysis.

All features are normalised so they do not depend on shaft speed: low-frequency
components are measured at *orders* of the running speed (in mm/s RMS) and
bearing features are measured at the bearing's defect orders, in dB above the
envelope-spectrum noise floor.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.stats import kurtosis, skew

from .bearing import SKF_6205, BearingGeometry
from .signals import G

FEATURE_NAMES: tuple[str, ...] = (
    "rms_g",
    "peak_g",
    "crest_factor",
    "kurtosis",
    "skewness",
    "shape_factor",
    "impulse_factor",
    "v_rms_mm_s",
    "v_half_x",
    "v_1x",
    "v_2x",
    "v_3x",
    "v_harm_4_10",
    "v_subharm",
    "ratio_2x_1x",
    "ratio_harm_1x",
    "ratio_half_1x",
    "n_sig_harmonics",
    "band_kurtosis",
    "env_bpfo_db",
    "env_bpfi_db",
    "env_bsf_db",
)

REL_TOL = 0.012  # +/-1.2 % search window around a target frequency (slip, speed error)


# --------------------------------------------------------------------------- spectra
def amplitude_spectrum(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Hann-windowed single-sided amplitude spectrum: a sine of amplitude A reads ~A."""
    x = np.asarray(x, dtype=float)
    w = np.hanning(len(x))
    spec = np.fft.rfft((x - x.mean()) * w)
    amps = 2 * np.abs(spec) / w.sum()
    freqs = np.fft.rfftfreq(len(x), 1 / fs)
    return freqs, amps


def velocity_spectrum(accel_g: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Velocity spectrum in mm/s RMS per component, from an acceleration signal in g."""
    freqs, a = amplitude_spectrum(accel_g, fs)
    v = np.zeros_like(a)
    nz = freqs > 0
    v[nz] = a[nz] * G / (2 * np.pi * freqs[nz]) * 1000 / np.sqrt(2)
    return freqs, v


def peak_near(freqs: np.ndarray, amps: np.ndarray, f: float, rel_tol: float = REL_TOL, min_bins: int = 2) -> float:
    """Largest amplitude within +/- max(rel_tol*f, min_bins) of frequency ``f``."""
    df = freqs[1] - freqs[0]
    tol = max(rel_tol * f, min_bins * df)
    mask = np.abs(freqs - f) <= tol
    return float(amps[mask].max()) if mask.any() else 0.0


def velocity_rms(accel_g: np.ndarray, fs: float, band: tuple[float, float] = (10.0, 1000.0)) -> float:
    """Broadband velocity RMS (mm/s) in ``band`` - the quantity ISO 10816 / 20816 grades."""
    x = np.asarray(accel_g, dtype=float)
    n = len(x)
    spec = np.fft.rfft((x - x.mean()) * G)
    freqs = np.fft.rfftfreq(n, 1 / fs)
    m = (freqs >= band[0]) & (freqs <= min(band[1], fs / 2))
    vspec = np.zeros_like(spec)
    vspec[m] = spec[m] / (1j * 2 * np.pi * freqs[m])
    v = np.fft.irfft(vspec, n)
    return float(np.sqrt(np.mean(v**2)) * 1000)


# --------------------------------------------------------------------------- time domain
def time_features(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    x0 = x - x.mean()
    rms = float(np.sqrt(np.mean(x0**2)))
    peak = float(np.max(np.abs(x0)))
    mean_abs = float(np.mean(np.abs(x0)))
    if rms == 0 or mean_abs == 0:
        return {k: 0.0 for k in ("rms_g", "peak_g", "crest_factor", "kurtosis", "skewness", "shape_factor", "impulse_factor")}
    return {
        "rms_g": rms,
        "peak_g": peak,
        "crest_factor": peak / rms,
        "kurtosis": float(kurtosis(x0, fisher=False)),
        "skewness": float(skew(x0)),
        "shape_factor": rms / mean_abs,
        "impulse_factor": peak / mean_abs,
    }


# --------------------------------------------------------------------------- envelope
def bandpass(x: np.ndarray, fs: float, band: tuple[float, float]) -> np.ndarray:
    sos = butter(4, band, btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def candidate_bands(fs: float, width: float = 2000.0, lo: float = 500.0) -> list[tuple[float, float]]:
    hi = 0.45 * fs
    bands = []
    c = lo + width / 2
    while c + width / 2 <= hi:
        bands.append((c - width / 2, c + width / 2))
        c += width / 4
    if not bands:
        bands.append((max(lo, 0.05 * fs), hi))
    return bands


def select_band(x: np.ndarray, fs: float) -> tuple[tuple[float, float], float]:
    """Pick the demodulation band where the filtered signal is most impulsive.

    A lightweight stand-in for the spectral-kurtosis "kurtogram": bearing
    impacts ring a structural resonance, so the band around that resonance has
    the highest kurtosis.
    """
    best, best_k = None, -np.inf
    for band in candidate_bands(fs):
        k = float(kurtosis(bandpass(x, fs, band), fisher=False))
        if k > best_k:
            best, best_k = band, k
    return best, best_k


def envelope_spectrum(
    x: np.ndarray, fs: float, band: tuple[float, float] | None = None
) -> tuple[np.ndarray, np.ndarray, tuple[float, float], float]:
    """Envelope (Hilbert demodulation) spectrum. Returns freqs, amps, band, band kurtosis."""
    x = np.asarray(x, dtype=float)
    if band is None:
        band, band_k = select_band(x, fs)
    else:
        band_k = float(kurtosis(bandpass(x, fs, band), fisher=False))
    env = np.abs(hilbert(bandpass(x, fs, band)))
    freqs, amps = amplitude_spectrum(env - env.mean(), fs)
    return freqs, amps, band, band_k


def defect_strength_db(
    freqs: np.ndarray, amps: np.ndarray, f0: float, band: tuple[float, float], n_harm: int = 3
) -> float:
    """Median of the first ``n_harm`` harmonic peaks of ``f0`` relative to the noise floor, in dB.

    Using the *median* of harmonics means a single coincidental line (e.g. 3x BPFO
    sitting next to 2x BPFI) does not trigger a false call.
    """
    fmax = 0.45 * (band[1] - band[0])  # demodulated content is limited by the bandwidth
    floor = _noise_floor(freqs, amps, fmax)
    harmonics = [k * f0 for k in range(1, n_harm + 1) if k * f0 < fmax] or [f0]
    peaks = [peak_near(freqs, amps, f) for f in harmonics]
    return float(20 * np.log10(max(np.median(peaks), 1e-12) / floor))


def _noise_floor(freqs: np.ndarray, amps: np.ndarray, fmax: float) -> float:
    m = (freqs > 5) & (freqs < min(fmax, 1000.0))
    return max(float(np.median(amps[m])) if m.any() else float(np.median(amps)), 1e-12)


# --------------------------------------------------------------------------- speed
def estimate_rpm(accel_g: np.ndarray, fs: float, nominal_rpm: float, search: float = 0.05) -> float:
    """Refine a nominal shaft speed from the 1x peak of the velocity spectrum.

    Nameplate speed of an induction motor is only approximate (slip changes with
    load), and a +/-3 % error is enough to miss the 3rd harmonic of BPFI. We look
    for the strongest line within +/-``search`` of the nominal 1x and refine its
    position with parabolic interpolation on log amplitude. Falls back to
    ``nominal_rpm`` when no clear peak exists.
    """
    x = np.asarray(accel_g, dtype=float)
    n = len(x)
    nfft = 1 << int(np.ceil(np.log2(8 * n)))  # zero-pad for ~0.1 Hz bins on a 1 s record
    spec = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(n), nfft))
    freqs = np.fft.rfftfreq(nfft, 1 / fs)
    v = np.zeros_like(spec)
    v[1:] = spec[1:] / freqs[1:]  # velocity weighting emphasises the running-speed line
    f0 = nominal_rpm / 60.0
    m = np.flatnonzero((freqs >= f0 * (1 - search)) & (freqs <= f0 * (1 + search)))
    ref = (freqs >= 0.6 * f0) & (freqs <= 1.4 * f0)
    if len(m) < 3:
        return float(nominal_rpm)
    i = int(m[np.argmax(v[m])])
    if i in (m[0], m[-1]) or v[i] < 5 * np.median(v[ref]):
        return float(nominal_rpm)  # no clear peak inside the window
    a, b, c = np.log(v[i - 1 : i + 2] + 1e-12)
    denom = a - 2 * b + c
    delta = 0.5 * (a - c) / denom if denom != 0 else 0.0
    return float((freqs[i] + delta * (freqs[1] - freqs[0])) * 60.0)


# --------------------------------------------------------------------------- full vector
def extract_features(
    accel_g: np.ndarray,
    fs: float,
    rpm: float,
    bearing: BearingGeometry = SKF_6205,
    refine_speed: bool = True,
) -> dict[str, float]:
    """Compute the full, speed-normalised feature vector (see FEATURE_NAMES).

    With ``refine_speed`` the nominal ``rpm`` is corrected from the spectrum
    first (see :func:`estimate_rpm`); the speed used is returned as ``_rpm``.
    """
    x = np.asarray(accel_g, dtype=float)
    if x.ndim != 1 or len(x) < int(0.25 * fs):
        raise ValueError("need a 1-D signal of at least 0.25 s")
    if rpm <= 0:
        raise ValueError("rpm must be positive")
    if refine_speed:
        rpm = estimate_rpm(x, fs, rpm)
    fr = rpm / 60.0
    feats = time_features(x)
    feats["v_rms_mm_s"] = velocity_rms(x, fs)

    vf, va = velocity_spectrum(x, fs)
    v = {k: peak_near(vf, va, k * fr) for k in (0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 9, 10)}
    v1 = max(v[1], 1e-6)
    feats["v_half_x"] = v[0.5]
    feats["v_1x"] = v[1]
    feats["v_2x"] = v[2]
    feats["v_3x"] = v[3]
    feats["v_harm_4_10"] = float(np.sqrt(sum(v[k] ** 2 for k in range(4, 11))))
    feats["v_subharm"] = float(np.sqrt(v[1.5] ** 2 + v[2.5] ** 2 + v[3.5] ** 2))
    feats["ratio_2x_1x"] = v[2] / v1
    feats["ratio_harm_1x"] = feats["v_harm_4_10"] / v1
    feats["ratio_half_1x"] = v[0.5] / v1
    feats["n_sig_harmonics"] = float(sum(v[k] > 0.2 * v1 for k in range(3, 11)))

    ef, ea, band, band_k = envelope_spectrum(x, fs)
    df = bearing.defect_frequencies(fr)
    feats["band_kurtosis"] = band_k
    feats["env_bpfo_db"] = defect_strength_db(ef, ea, df["bpfo"], band)
    feats["env_bpfi_db"] = defect_strength_db(ef, ea, df["bpfi"], band)
    feats["env_bsf_db"] = defect_strength_db(ef, ea, 2 * df["bsf"], band)
    feats["_band_lo"] = band[0]
    feats["_band_hi"] = band[1]
    feats["_rpm"] = rpm
    return feats


def feature_vector(feats: dict[str, float]) -> np.ndarray:
    return np.array([feats[name] for name in FEATURE_NAMES], dtype=float)
