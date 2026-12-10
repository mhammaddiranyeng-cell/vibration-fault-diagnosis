import numpy as np
import pytest

from vibdiag.signals import FAULTS, load_csv, save_csv, simulate


def test_simulate_is_reproducible_with_seed():
    a = simulate("ball", seed=42).accel_g
    b = simulate("ball", seed=42).accel_g
    np.testing.assert_array_equal(a, b)


def test_simulate_shape_and_metadata():
    sig = simulate("healthy", rpm=1500, fs=10000, duration=0.5, seed=0)
    assert len(sig.accel_g) == 5000
    assert sig.shaft_hz == 25.0
    assert sig.duration == pytest.approx(0.5)


@pytest.mark.parametrize("kwargs", [{"fault": "rust"}, {"rpm": 0}, {"severity": -1}, {"fs": -5}])
def test_simulate_validates_arguments(kwargs):
    with pytest.raises(ValueError):
        simulate(**kwargs)


def test_bearing_faults_are_impulsive():
    healthy = simulate("healthy", seed=1).accel_g
    for fault in ("outer_race", "inner_race", "ball"):
        x = simulate(fault, seed=1).accel_g
        k = np.mean((x - x.mean()) ** 4) / np.var(x) ** 2
        k0 = np.mean((healthy - healthy.mean()) ** 4) / np.var(healthy) ** 2
        assert k > k0 + 2, fault


def test_zero_severity_looks_healthy():
    for fault in FAULTS:
        x = simulate(fault, severity=0.0, seed=9).accel_g
        assert np.std(x) < 0.06


def test_csv_round_trip(tmp_path):
    sig = simulate("misalignment", rpm=1750, seed=2)
    path = tmp_path / "rec.csv"
    save_csv(sig, path)
    back = load_csv(path)
    assert back.fs == sig.fs and back.rpm == sig.rpm and back.fault == "misalignment"
    np.testing.assert_allclose(back.accel_g, sig.accel_g, atol=1e-6)


def test_load_csv_requires_fs_and_rpm(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_text("accel\n0.1\n0.2\n")
    with pytest.raises(ValueError, match="sampling rate"):
        load_csv(path)
    assert load_csv(path, fs=1000, rpm=1500).accel_g.tolist() == [0.1, 0.2]


def test_load_csv_empty(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("# fs=1000\n")
    with pytest.raises(ValueError, match="no numeric"):
        load_csv(path)
