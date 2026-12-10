"""Compare the rule engine and the random forest on machine speeds unseen in training."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .model import make_dataset, top_features, train
from .rules import rule_diagnose
from .signals import FAULTS


SCENARIOS: dict[str, dict] = {
    "standard": {
        "severity_range": (0.4, 1.0),
        "noise_range": (0.02, 0.08),
    },
    "hard": {
        "severity_range": (0.15, 1.0),
        "noise_range": (0.02, 0.2),
        "rpm_error": 0.03,
        "electrical_range": (0.0, 1.5),
    },
}
SCENARIO_TEXT = {
    "standard": "fault severity 0.4-1.0, sensor noise 0.02-0.08 g, exact speed",
    "hard": "fault severity 0.15-1.0 (incipient faults), sensor noise up to 0.2 g, "
            "+/-3 % speed error, 0-1.5 mm/s of 100 Hz electrical vibration",
}


@dataclass
class BenchmarkResult:
    scenario: str
    rule_acc: float
    ml_acc: float
    rule_recall: dict[str, float]
    ml_recall: dict[str, float]
    ml_confusion: np.ndarray
    rule_confusion: np.ndarray
    n_train: int
    n_test: int
    train_rpm: tuple[float, float]
    test_rpm: tuple[float, float]
    feature_importance: list[tuple[str, float]]
    ms_per_record: float


def confusion(y_true, y_pred, labels=FAULTS) -> np.ndarray:
    idx = {lbl: i for i, lbl in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[idx[t], idx[p]] += 1
    return m


def _recall(m: np.ndarray) -> dict[str, float]:
    return {lbl: float(m[i, i] / max(m[i].sum(), 1)) for i, lbl in enumerate(FAULTS)}


def run_benchmark(
    n_train_per_class: int = 40,
    n_test_per_class: int = 25,
    train_rpm: tuple[float, float] = (900.0, 1800.0),
    test_rpm: tuple[float, float] = (2000.0, 3600.0),
    seed: int = 0,
    scenario: str = "standard",
) -> BenchmarkResult:
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {sorted(SCENARIOS)}")
    cfg = SCENARIOS[scenario]
    train_set = make_dataset(n_train_per_class, rpm_range=train_rpm, seed=seed, **cfg)
    t0 = time.perf_counter()
    test_set = make_dataset(n_test_per_class, rpm_range=test_rpm, seed=seed + 1, **cfg)
    ms_per_record = (time.perf_counter() - t0) / len(test_set.y) * 1000

    clf = train(train_set.X, train_set.y, seed=seed)
    ml_pred = clf.predict(test_set.X)
    rule_pred = [rule_diagnose(f, rpm).label for f, rpm in zip(test_set.features, test_set.rpm)]

    mc = confusion(test_set.y, ml_pred)
    rc = confusion(test_set.y, rule_pred)
    return BenchmarkResult(
        scenario=scenario,
        rule_acc=float(np.trace(rc) / rc.sum()),
        ml_acc=float(np.trace(mc) / mc.sum()),
        rule_recall=_recall(rc),
        ml_recall=_recall(mc),
        ml_confusion=mc,
        rule_confusion=rc,
        n_train=len(train_set.y),
        n_test=len(test_set.y),
        train_rpm=train_rpm,
        test_rpm=test_rpm,
        feature_importance=top_features(clf),
        ms_per_record=ms_per_record,
    )


def to_markdown(results: list[BenchmarkResult]) -> str:
    r0 = results[0]
    lines = [
        "# Fault diagnosis benchmark",
        "",
        f"Each scenario trains on {r0.n_train} simulated records at {r0.train_rpm[0]:.0f}-{r0.train_rpm[1]:.0f} rpm "
        f"and tests on {r0.n_test} records at **unseen speeds** ({r0.test_rpm[0]:.0f}-{r0.test_rpm[1]:.0f} rpm).",
        "",
        "| Scenario | Conditions | Analyst rules | Random forest |",
        "|---|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r.scenario} | {SCENARIO_TEXT[r.scenario]} | {r.rule_acc:.1%} | {r.ml_acc:.1%} |")
    for r in results:
        lines += ["", f"## Scenario: {r.scenario}", "", "| Class | Rules recall | Random forest recall |", "|---|---|---|"]
        lines += [f"| {lbl} | {r.rule_recall[lbl]:.0%} | {r.ml_recall[lbl]:.0%} |" for lbl in FAULTS]
        lines += ["", "Random forest confusion matrix (rows = true, columns = predicted):", ""]
        lines += _matrix_md(r.ml_confusion)
        lines += ["", "Rule engine confusion matrix:", ""]
        lines += _matrix_md(r.rule_confusion)
        lines += ["", "Most important features: " + ", ".join(f"`{n}` ({v:.3f})" for n, v in r.feature_importance[:6])]
    lines += ["", f"Feature extraction: {r0.ms_per_record:.0f} ms per 1 s record at 12 kHz on the machine that ran this.", ""]
    return "\n".join(lines)


def _matrix_md(m: np.ndarray) -> list[str]:
    short = {"healthy": "hlth", "imbalance": "imb", "misalignment": "mis", "looseness": "loose",
             "outer_race": "outer", "inner_race": "inner", "ball": "ball"}
    head = "| true \\ pred | " + " | ".join(short[f] for f in FAULTS) + " |"
    sep = "|---" * (len(FAULTS) + 1) + "|"
    rows = [f"| {short[f]} | " + " | ".join(str(v) for v in m[i]) + " |" for i, f in enumerate(FAULTS)]
    return [head, sep, *rows]
