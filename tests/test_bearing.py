import pytest

from vibdiag.bearing import SKF_6205, BearingGeometry, get_bearing


def test_skf_6205_defect_orders_match_published_values():
    o = SKF_6205.defect_orders()
    # Published multiples of shaft speed for the 6205-2RS (CWRU drive-end bearing)
    assert o["bpfo"] == pytest.approx(3.5848, abs=2e-3)
    assert o["bpfi"] == pytest.approx(5.4152, abs=2e-3)
    assert o["bsf"] == pytest.approx(2.3568, abs=2e-3)
    assert o["ftf"] == pytest.approx(0.3983, abs=2e-3)


def test_bpfo_plus_bpfi_equals_ball_count():
    o = SKF_6205.defect_orders()
    assert o["bpfo"] + o["bpfi"] == pytest.approx(SKF_6205.n_balls)


def test_frequencies_scale_with_speed():
    f = SKF_6205.defect_frequencies(30.0)
    assert f["bpfo"] == pytest.approx(30.0 * SKF_6205.defect_orders()["bpfo"])


def test_contact_angle_changes_orders():
    angular = BearingGeometry("x", 9, 7.94, 39.04, contact_angle_deg=40)
    assert angular.defect_orders()["bpfo"] > SKF_6205.defect_orders()["bpfo"]


@pytest.mark.parametrize("args", [(2, 5.0, 30.0), (9, 40.0, 30.0), (9, 0.0, 30.0)])
def test_invalid_geometry_rejected(args):
    with pytest.raises(ValueError):
        BearingGeometry("bad", *args)


def test_get_bearing_unknown():
    with pytest.raises(ValueError, match="unknown bearing"):
        get_bearing("9999")
