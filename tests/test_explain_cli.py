import json
from types import SimpleNamespace

import pytest

from vibdiag import cli
from vibdiag.explain import MODEL, offline_work_order, work_order
from vibdiag.features import extract_features
from vibdiag.plot import ascii_spectrum
from vibdiag.rules import rule_diagnose
from vibdiag.signals import simulate


@pytest.fixture
def diagnosis():
    sig = simulate("inner_race", seed=21)
    return rule_diagnose(extract_features(sig.accel_g, sig.fs, sig.rpm), sig.rpm)


class FakeMessages:
    def __init__(self, response=None, exc=None):
        self.response, self.exc, self.calls = response, exc, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc:
            raise self.exc
        return self.response


def fake_client(messages):
    return SimpleNamespace(beta=SimpleNamespace(messages=messages))


def test_offline_when_no_key(monkeypatch, diagnosis):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    text, source = work_order(diagnosis)
    assert source == "offline"
    assert "inner race" in text and "P2" in text and "Lock out" in text


def test_claude_request_shape_and_text(diagnosis):
    resp = SimpleNamespace(stop_reason="end_turn", content=[
        SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text="1. Replace bearing")])
    msgs = FakeMessages(resp)
    text, source = work_order(diagnosis, client=fake_client(msgs))
    assert (text, source) == ("1. Replace bearing", "claude")
    call = msgs.calls[0]
    assert call["model"] == MODEL == "claude-opus-5-5"
    assert call["thinking"] == {"type": "adaptive"}
    payload = json.loads(call["messages"][0]["content"].split("(JSON):\n", 1)[1].rsplit("\n\nWrite", 1)[0])
    assert payload["diagnosis"] == "inner_race"


@pytest.mark.parametrize("resp,exc", [
    (SimpleNamespace(stop_reason="refusal", content=[]), None),
    (None, RuntimeError("network down")),
    (SimpleNamespace(stop_reason="end_turn", content=[]), None),
])
def test_claude_failures_fall_back_offline(diagnosis, resp, exc):
    text, source = work_order(diagnosis, client=fake_client(FakeMessages(resp, exc)))
    assert source == "offline" and text.startswith("WORK ORDER")


def test_offline_mentions_ml_disagreement(diagnosis):
    diagnosis.ml = {"label": "ball", "probability": 0.55, "probabilities": {}}
    assert "disagrees" in offline_work_order(diagnosis)


def test_ascii_spectrum_renders_markers():
    import numpy as np

    f = np.arange(0, 500, 1.0)
    a = np.where(np.abs(f - 100) < 1, 1.0, 0.01)
    out = ascii_spectrum(f, a, 400, markers=[("O", "BPFO", 100.0)], width=40, height=4)
    assert "█" in out and "O=BPFO 100.0 Hz" in out


def test_cli_simulate_and_diagnose(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    path = tmp_path / "pump.csv"
    assert cli.main(["simulate", "--fault", "outer_race", "--seed", "1", "-o", str(path)]) == 0
    assert cli.main(["diagnose", str(path), "--plot", "--work-order"]) == 0
    out = capsys.readouterr().out
    assert "OUTER_RACE" in out and "Envelope spectrum" in out and "work order (offline)" in out

    assert cli.main(["diagnose", str(path), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["label"] == "outer_race" and data["iso_zone"] == "A"


def test_cli_train_and_diagnose_with_model(tmp_path, capsys):
    model = tmp_path / "m.joblib"
    rec = tmp_path / "rec.csv"
    assert cli.main(["train", "--n-per-class", "8", "-o", str(model)]) == 0
    cli.main(["simulate", "--fault", "imbalance", "--rpm", "2400", "--seed", "2", "-o", str(rec)])
    capsys.readouterr()
    assert cli.main(["diagnose", str(rec), "--model", str(model), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["label"] == "imbalance" and data["ml"]["label"] == "imbalance"


def test_cli_demo_and_errors(tmp_path, capsys):
    assert cli.main(["demo"]) == 0
    assert "inner_race" in capsys.readouterr().out
    assert cli.main(["diagnose", str(tmp_path / "missing.csv")]) == 2
    bad = tmp_path / "nometa.csv"
    bad.write_text("0.1\n0.2\n")
    assert cli.main(["diagnose", str(bad)]) == 2
