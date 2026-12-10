"""Random-forest fault classifier trained on simulated, speed-normalised features."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .bearing import SKF_6205, BearingGeometry
from .features import FEATURE_NAMES, extract_features, feature_vector
from .signals import FAULTS, simulate

MODEL_FORMAT = 1


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    rpm: np.ndarray
    features: list[dict]


def make_dataset(
    n_per_class: int = 40,
    rpm_range: tuple[float, float] = (900.0, 1800.0),
    fs: float = 12000.0,
    duration: float = 1.0,
    severity_range: tuple[float, float] = (0.4, 1.0),
    noise_range: tuple[float, float] = (0.02, 0.08),
    bearing: BearingGeometry = SKF_6205,
    seed: int = 0,
    rpm_error: float = 0.0,
    electrical_range: tuple[float, float] = (0.0, 0.0),
) -> Dataset:
    """Simulate ``n_per_class`` records per fault with random speed, severity and noise.

    ``rpm_error`` (e.g. 0.03) makes the speed passed to feature extraction differ
    from the true speed by up to +/-3 %, like an inaccurate nameplate or tacho.
    ``electrical_range`` adds a random 2x-line-frequency component (mm/s RMS).
    """
    rng = np.random.default_rng(seed)
    rows, labels, rpms, feats_all = [], [], [], []
    for fault in FAULTS:
        for _ in range(n_per_class):
            rpm = float(rng.uniform(*rpm_range))
            sig = simulate(
                fault,
                rpm=rpm,
                fs=fs,
                duration=duration,
                severity=float(rng.uniform(*severity_range)),
                noise_g=float(rng.uniform(*noise_range)),
                bearing=bearing,
                seed=int(rng.integers(2**31)),
                electrical_mm_s=float(rng.uniform(*electrical_range)),
            )
            measured_rpm = rpm * (1 + float(rng.uniform(-rpm_error, rpm_error)))
            feats = extract_features(sig.accel_g, fs, measured_rpm, bearing)
            rows.append(feature_vector(feats))
            labels.append(fault)
            rpms.append(measured_rpm)
            feats_all.append(feats)
    return Dataset(np.vstack(rows), np.array(labels), np.array(rpms), feats_all)


def train(X: np.ndarray, y: np.ndarray, seed: int = 0) -> RandomForestClassifier:
    clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=seed, n_jobs=1)
    clf.fit(X, y)
    return clf


def save_model(clf: RandomForestClassifier, path: str | Path) -> None:
    joblib.dump({"format": MODEL_FORMAT, "features": list(FEATURE_NAMES), "model": clf}, path)


def load_model(path: str | Path) -> RandomForestClassifier:
    bundle = joblib.load(path)
    if bundle.get("format") != MODEL_FORMAT or bundle.get("features") != list(FEATURE_NAMES):
        raise ValueError(f"{path}: model was trained with a different feature set; retrain it")
    return bundle["model"]


def predict(clf: RandomForestClassifier, feats: dict[str, float]) -> dict:
    proba = clf.predict_proba(feature_vector(feats).reshape(1, -1))[0]
    probs = {str(c): float(p) for c, p in zip(clf.classes_, proba)}
    label = max(probs, key=probs.get)
    return {"label": label, "probability": probs[label], "probabilities": probs}


def top_features(clf: RandomForestClassifier, k: int = 8) -> list[tuple[str, float]]:
    order = np.argsort(clf.feature_importances_)[::-1][:k]
    return [(FEATURE_NAMES[i], float(clf.feature_importances_[i])) for i in order]
