import pytest

from vibdiag.features import extract_features
from vibdiag.rules import ISO_10816_3, RECOMMENDATIONS, iso_zone, rule_diagnose
from vibdiag.signals import FAULTS, simulate


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("rpm", [1200, 1800, 2950])
def test_rules_identify_each_fault(fault, rpm):
    sig = simulate(fault, rpm=rpm, seed=11)
    d = rule_diagnose(extract_features(sig.accel_g, sig.fs, rpm), rpm)
    assert d.label == fault
    assert d.evidence and d.recommendation == RECOMMENDATIONS[fault]


def test_rules_survive_nameplate_speed_error():
    sig = simulate("inner_race", rpm=1760, seed=12)
    d = rule_diagnose(extract_features(sig.accel_g, sig.fs, 1800), 1800)
    assert d.label == "inner_race"
    assert "refined" in " ".join(d.evidence)


@pytest.mark.parametrize(
    "v,zone", [(0.5, "A"), (1.39, "A"), (1.4, "B"), (2.8, "C"), (4.49, "C"), (4.5, "D"), (20, "D")]
)
def test_iso_zone_group2_rigid(v, zone):
    assert iso_zone(v) == zone


def test_iso_zone_other_classes_and_errors():
    assert iso_zone(3.0, "group1_rigid") == "B"
    assert set(ISO_10816_3) == {"group1_rigid", "group1_flexible", "group2_rigid", "group2_flexible"}
    with pytest.raises(ValueError):
        iso_zone(1.0, "group9")


def test_bearing_fault_detected_while_iso_says_fine():
    sig = simulate("outer_race", severity=0.6, seed=13)
    d = rule_diagnose(extract_features(sig.accel_g, sig.fs, sig.rpm), sig.rpm)
    assert d.label == "outer_race"
    assert d.iso_zone == "A"
    assert any("long before" in e for e in d.evidence)


def test_healthy_has_high_confidence_and_dict_round_trip():
    sig = simulate("healthy", seed=14)
    d = rule_diagnose(extract_features(sig.accel_g, sig.fs, sig.rpm), sig.rpm)
    assert d.label == "healthy" and d.confidence == "high"
    out = d.to_dict()
    assert out["label"] == "healthy" and "env_bpfo_db" in out["features"]
