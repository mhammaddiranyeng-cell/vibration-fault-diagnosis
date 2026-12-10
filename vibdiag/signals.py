"""Physically-motivated vibration simulator for a motor / pump bearing housing.

Produces an accelerometer signal (in g) for a healthy machine or one of six
classic faults. Low-order shaft components are specified as *velocity*
(mm/s RMS), because that is how imbalance and misalignment scale in real
machines and how ISO 10816 judges them. Bearing faults are modelled as a train
of impacts at the defect frequency that ring a structural resonance, which is
why they are nearly invisible in the velocity band but obvious after envelope
demodulation.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from .bearing import SKF_6205, BearingGeometry

G = 9.80665  # m/s^2 per g

FAULTS: tuple[str, ...] = (
    "healthy",
    "imbalance",
    "misalignment",
    "looseness",
    "outer_race",
    "inner_race",
    "ball",
)
BEARING_FAULTS = ("outer_race", "inner_race", "ball")


@dataclass
class VibrationSignal:
    accel_g: np.ndarray
    fs: float
    rpm: float
    fault: str = "unknown"
    meta: dict = field(default_factory=dict)

    @property
    def shaft_hz(self) -> float:
        return self.rpm / 60.0

    @property
    def duration(self) -> float:
        return len(self.accel_g) / self.fs


def velocity_to_accel_amplitude(v_rms_mm_s: float, freq_hz: float) -> float:
    """Peak acceleration (g) of a sine whose velocity is ``v_rms_mm_s`` mm/s RMS."""
    return v_rms_mm_s * np.sqrt(2) / 1000.0 * 2 * np.pi * freq_hz / G


def simulate(
    fault: str = "healthy",
    rpm: float = 1800.0,
    fs: float = 12000.0,
    duration: float = 1.0,
    severity: float = 1.0,
    noise_g: float = 0.03,
    bearing: BearingGeometry = SKF_6205,
    seed: int | None = None,
    electrical_mm_s: float = 0.0,
    line_hz: float = 50.0,
) -> VibrationSignal:
    """Simulate one accelerometer record.

    ``severity`` scales the fault signature (0 = no fault, 1 = clearly developed).
    ``electrical_mm_s`` adds a magnetic-force component at twice the line
    frequency (100 Hz on a 50 Hz grid), a common source of false alarms.
    """
    if fault not in FAULTS:
        raise ValueError(f"unknown fault {fault!r}; choose from {FAULTS}")
    if rpm <= 0 or fs <= 0 or duration <= 0:
        raise ValueError("rpm, fs and duration must be positive")
    if severity < 0:
        raise ValueError("severity must be >= 0")

    rng = np.random.default_rng(seed)
    n = int(round(fs * duration))
    t = np.arange(n) / fs
    fr = rpm / 60.0
    x = rng.normal(0.0, noise_g, n)

    def tone(order: float, v_rms: float) -> None:
        f = order * fr
        if f >= 0.45 * fs or v_rms <= 0:
            return
        amp = velocity_to_accel_amplitude(v_rms, f)
        x[:] += amp * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))

    # Every machine has some residual unbalance and a little 2x/3x.
    tone(1, rng.uniform(0.4, 0.9))
    tone(2, rng.uniform(0.1, 0.3))
    tone(3, rng.uniform(0.03, 0.1))

    if electrical_mm_s > 0:
        f_el = 2 * line_hz
        if f_el < 0.45 * fs:
            x += velocity_to_accel_amplitude(electrical_mm_s, f_el) * np.sin(2 * np.pi * f_el * t + rng.uniform(0, 2 * np.pi))

    if fault == "imbalance":
        tone(1, severity * rng.uniform(4.0, 7.0))
    elif fault == "misalignment":
        tone(1, severity * rng.uniform(1.0, 2.0))
        tone(2, severity * rng.uniform(3.5, 5.5))
        tone(3, severity * rng.uniform(1.0, 2.0))
    elif fault == "looseness":
        for k in range(1, 11):
            tone(k, severity * rng.uniform(1.0, 1.6) / k**0.4)
        for k in (0.5, 1.5, 2.5, 3.5):
            tone(k, severity * rng.uniform(0.6, 1.0))
    elif fault in BEARING_FAULTS:
        x += _bearing_impacts(fault, t, fs, fr, severity, bearing, rng)

    return VibrationSignal(
        accel_g=x,
        fs=float(fs),
        rpm=float(rpm),
        fault=fault,
        meta={"severity": severity, "noise_g": noise_g, "bearing": bearing.name, "seed": seed,
              "electrical_mm_s": electrical_mm_s},
    )


def _bearing_impacts(
    fault: str,
    t: np.ndarray,
    fs: float,
    fr: float,
    severity: float,
    bearing: BearingGeometry,
    rng: np.random.Generator,
) -> np.ndarray:
    n = len(t)
    orders = bearing.defect_orders()
    phase = rng.uniform(0, 2 * np.pi)
    if fault == "outer_race":
        # Stationary defect: always in the load zone, constant impact energy.
        f_imp = orders["bpfo"] * fr
        mod = np.ones(n)
    elif fault == "inner_race":
        # Defect rotates with the shaft through the load zone -> 1x modulation.
        f_imp = orders["bpfi"] * fr
        mod = 0.6 + 0.4 * np.cos(2 * np.pi * fr * t + phase)
    else:
        # Ball defect hits inner and outer race once per spin -> 2x BSF,
        # modulated as the ball travels with the cage (FTF).
        f_imp = 2 * orders["bsf"] * fr
        mod = 0.6 + 0.4 * np.cos(2 * np.pi * orders["ftf"] * fr * t + phase)

    period = 1.0 / f_imp
    duration = n / fs
    times = []
    tk = rng.uniform(0, period)
    while tk < duration:
        times.append(tk)
        tk += period * (1 + rng.normal(0, 0.01))  # ~1% rolling-element slip
    idx = np.minimum((np.asarray(times) * fs).astype(int), n - 1)

    impulses = np.zeros(n)
    amp = 1.5 * severity * rng.uniform(0.8, 1.2)
    np.add.at(impulses, idx, amp * mod[idx] * rng.uniform(0.85, 1.15, len(idx)))

    f_res = min(rng.uniform(2600, 3600), 0.35 * fs)
    zeta = 0.05
    th = np.arange(int(0.02 * fs)) / fs
    ring = np.exp(-zeta * 2 * np.pi * f_res * th) * np.sin(2 * np.pi * f_res * th)
    ring -= ring.mean()  # an accelerometer (AC-coupled) sees no DC from the impacts
    return fftconvolve(impulses, ring)[:n]


def save_csv(sig: VibrationSignal, path: str | Path) -> None:
    """Write a single-column CSV (accel_g) with fs/rpm in '#' header comments."""
    path = Path(path)
    with path.open("w", newline="") as fh:
        fh.write(f"# fs={sig.fs:g}\n# rpm={sig.rpm:g}\n# fault={sig.fault}\n")
        writer = csv.writer(fh)
        writer.writerow(["accel_g"])
        for v in sig.accel_g:
            writer.writerow([f"{v:.6f}"])


def load_csv(path: str | Path, fs: float | None = None, rpm: float | None = None) -> VibrationSignal:
    """Read a CSV written by :func:`save_csv` or any one-column accel file.

    The first numeric column is used. ``fs``/``rpm`` arguments override header comments.
    """
    meta: dict[str, str] = {}
    values: list[float] = []
    with Path(path).open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                key, _, val = line[1:].strip().partition("=")
                meta[key.strip()] = val.strip()
                continue
            first = line.split(",")[0].strip()
            try:
                values.append(float(first))
            except ValueError:
                continue  # header row
    if not values:
        raise ValueError(f"{path}: no numeric samples found")
    fs = fs if fs is not None else _meta_float(meta, "fs")
    rpm = rpm if rpm is not None else _meta_float(meta, "rpm")
    if fs is None or rpm is None:
        raise ValueError(f"{path}: sampling rate and shaft speed are required (pass --fs and --rpm)")
    return VibrationSignal(np.asarray(values), float(fs), float(rpm), meta.get("fault", "unknown"))


def _meta_float(meta: dict[str, str], key: str) -> float | None:
    try:
        return float(meta[key])
    except (KeyError, ValueError):
        return None
