import json

import numpy as np
import pytest

from gso101.config import NOMINAL_CALIBRATION, ROOT, joint_limits, sim_rig
from gso101.kinematics import PAN_AXIS_X, Gripper, Kinematics, Unreachable, grasp_point

RIG = sim_rig()


@pytest.fixture(scope="module")
def kin():
    return Kinematics(joint_limits(NOMINAL_CALIBRATION, RIG["arm"]["plan_margin_deg"]), RIG["arm"]["roll_range_deg"])


def test_matches_lab_kinematics(kin):
    """Compare one by one with end poses computed by a second implementation (placo on the SO-101 URDF)."""
    for ref in json.loads((ROOT / "tests/data/lab_fk_reference.json").read_text()):
        # the origin of the URDF's gripper_frame_link is at (-7.9, -0.2, -98.1) mm in gripper coordinates
        p = kin.point(ref["q"], (-7.9, -0.218121, -98.1274))
        assert np.linalg.norm(p - ref["p"]) < 0.3, (ref["q"], p, ref["p"])


@pytest.mark.parametrize("radius", [120, 160, 200, 240, 270])
@pytest.mark.parametrize("bearing", [-35, 0, 35])
@pytest.mark.parametrize("yaw", [0, 45, 90, 135])
def test_vertical_reach(kin, radius, bearing, yaw):
    a = np.radians(bearing)
    target = np.array([PAN_AXIS_X + radius * np.cos(a), radius * np.sin(a), 5.0])
    local = grasp_point(30, 8)
    q = kin.solve(target, local, yaw)
    assert np.linalg.norm(kin.point(q, local) - target) < 0.5
    assert kin.tilt_deg(q) < 0.6
    assert np.all(q >= kin.limits[:, 0] - 1e-6) and np.all(q <= kin.limits[:, 1] + 1e-6)
    off = (kin.jaw_yaw_deg(q) - yaw + 90) % 180 - 90
    assert abs(off) < 2.0


def test_unreachable_is_refused(kin):
    with pytest.raises(Unreachable):
        kin.solve((PAN_AXIS_X + 420, 0, 5), grasp_point(30), 0, max_tilt_deg=12)
    with pytest.raises(Unreachable):   # a vertical posture cannot rise to 15 cm
        kin.solve((PAN_AXIS_X + 260, 0, 150), grasp_point(30), 0, max_tilt_deg=0)


def test_gripper_conversion(kin):
    g = Gripper(kin, RIG["gripper"]["touch_deg"], RIG["gripper"]["span_deg"])
    assert g.gap_mm(0) < 1.0
    assert 26 < g.gap_mm(19.2) < 31           # reading while holding the cube in past data
    for gap in (5, 20, 30, 45):
        assert abs(g.gap_mm(g.pct(gap)) - gap) < 0.1
