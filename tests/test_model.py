import numpy as np
import pytest

from vibdiag.benchmark import confusion, run_benchmark, to_markdown
from vibdiag.features import extract_features
from vibdiag.model import load_model, make_dataset, predict, save_model, top_features, train
from vibdiag.signals import FAULTS, simulate


@pytest.fixture(scope="module")
def trained():
    ds = make_dataset(n_per_class=12, rpm_range=(900, 1800), seed=0)
    return train(ds.X, ds.y, seed=0)


def test_dataset_shape():
    ds = make_dataset(n_per_class=2, seed=1)
    assert ds.X.shape[0] == 2 * len(FAULTS)
    assert set(ds.y) == set(FAULTS)


def test_model_generalises_to_unseen_speeds(trained):
    test = make_dataset(n_per_class=6, rpm_range=(2000, 3000), seed=5)
    acc = np.mean(trained.predict(test.X) == test.y)
    assert acc >= 0.85


def test_predict_returns_probabilities(trained):
    sig = simulate("misalignment", rpm=1500, seed=3)
    out = predict(trained, extract_features(sig.accel_g, sig.fs, 1500))
    assert out["label"] == "misalignment"
    assert sum(out["probabilities"].values()) == pytest.approx(1.0)
    assert len(top_features(trained, 5)) == 5


def test_save_load_round_trip(trained, tmp_path):
    path = tmp_path / "m.joblib"
    save_model(trained, path)
    again = load_model(path)
    ds = make_dataset(n_per_class=1, seed=7)
    np.testing.assert_array_equal(again.predict(ds.X), trained.predict(ds.X))


def test_load_rejects_foreign_bundle(tmp_path):
    import joblib

    path = tmp_path / "bad.joblib"
    joblib.dump({"format": 1, "features": ["a"], "model": None}, path)
    with pytest.raises(ValueError, match="retrain"):
        load_model(path)


def test_confusion_matrix_counts():
    m = confusion(["healthy", "ball", "ball"], ["healthy", "ball", "inner_race"])
    assert m.sum() == 3 and m[0, 0] == 1 and m[6, 6] == 1 and m[6, 5] == 1


def test_small_benchmark_report():
    r = run_benchmark(n_train_per_class=6, n_test_per_class=3, scenario="hard", seed=2)
    md = to_markdown([r])
    assert "| hard |" in md and "Random forest" in md
    assert 0 <= r.rule_acc <= 1 and 0 <= r.ml_acc <= 1
    with pytest.raises(ValueError):
        run_benchmark(scenario="impossible")
