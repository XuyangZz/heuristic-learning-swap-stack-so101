import json

import mujoco
import numpy as np
import pytest

from gso101 import arm_cal
from gso101.config import NOMINAL_CALIBRATION, ROOT, joint_limits
from gso101.kinematics import TIP_Z
from gso101.motion import Executor
from gso101.skills import Robot, far_contact, first_contact
from gso101.table import Table
from sim.rehearse import ZERO_ERROR
from sim.world import SimWorld


REAL = {"press_a": 5.5, "light": 5.7, "lean_in": 4.3, "right": 5.0, "lean_out": 6.9, "sticky": None, "sticky_far": None}


@pytest.mark.parametrize("name", REAL)
def test_contact_in_the_real_recordings(name):
    """Descents recorded on the real arm on 2026-12-24. The first five touched the table at 4-7 mm; in the last two the joints had not overcome friction and kept lagging, which must not count as contact."""
    c, m = np.array(json.loads((ROOT / "tests" / "data" / "touch_real.json").read_text())[name]).T
    i = first_contact(c, m)
    if REAL[name] is None:
        assert i is None
    else:
        assert abs(m[max(i - 2, 0):i + 3].mean() - REAL[name]) < 1.0


def test_contact_far_out_in_the_real_recordings():
    """The far calibration of 2026-12-31 broke off: of nine descents 32 to 40 cm out the program heard the desk in four, though the finger stopped on it every time. At the same spot twice the height must agree."""
    falls = [(tuple(f["at"]), np.array(f["command"]), np.array(f["read"])) for f in json.loads((ROOT / "tests/data/far_touches.json").read_text())["falls"]][3:]
    heard = []
    for where, c, m in falls:
        i = far_contact(c, m)
        assert i is not None and -1.0 < m[max(i - 2, 0):i + 3].mean() < 8.0, where
        assert far_contact(c[c > 6.0], m[c > 6.0]) is None, "above the desk there is nothing to hear"
        heard.append((where, float(m[max(i - 2, 0):i + 3].mean())))
    twice = [(p, q) for (at, p), (again, q) in zip(heard[:-1], heard[1:]) if np.allclose(at, again, atol=3)]
    assert len(twice) == 4 and max(abs(p - q) for p, q in twice) < 3.0, heard
    assert sum(first_contact(c, m) is None for _, c, m in falls) >= 4


@pytest.mark.parametrize("friction", [0.05, 0.18])
@pytest.mark.parametrize("gives_way", [False, True])
@pytest.mark.parametrize("spot", [(140, 0, 0), (185, 0, -14), (225, 0, 12), (245, 22, 0)])
def test_a_light_touch_finds_the_desk(rig, spot, gives_way, friction):
    """With the base not fixed, pressing a finger makes the whole arm give way upwards; simulated with a very soft table. The height must be accurate and the press must not be heavy.

    friction is joint friction (N·m); 0.18 is about the real arm's: reversing takes a degree or two more before it moves.
    """
    w = SimWorld(cube=(560, 250, 0), plate=(560, -250), offset_deg=ZERO_ERROR, joint_friction=friction)
    desk = w.model.geom("table").id
    if gives_way:
        w.model.geom_solref[desk], w.model.geom_solimp[desk], w.model.geom_priority[desk] = (-60.0, -12.0), (0.9, 0.9, 0.001, 0.5, 2), 5
    robot = Robot(Executor(w, rig, joint_limits(NOMINAL_CALIBRATION, 0.3)), rig, joint_limits(NOMINAL_CALIBRATION, 3.0), Table.load(ROOT / "tests/data/sim_table.json"))
    tick, push, force = w.tick, [0.0], np.zeros(6)

    def watched():
        tick()
        for i in range(w.data.ncon):
            c = w.data.contact[i]
            other = w.model.geom_bodyid[c.geom1 + c.geom2 - desk]
            if desk in (c.geom1, c.geom2) and w.model.body(other).name in ("gripper", "moving_jaw_so101_v1"):
                mujoco.mj_contactForce(w.model, w.data, i, force)
                push[0] = max(push[0], float(force[0]))
    w.tick = watched
    q = robot.touch(arm_cal._xy(*spot[:2]), spot[2], -20.0)
    p = robot.kin.point(q, (-8.9, 0.0, TIP_Z))
    w.close()
    assert abs(p[2] - robot.env.surface.z(p[0], p[1])) < 1.2
    assert 0 < push[0] < (1.0 if gives_way else 5.0)


def test_nothing_below_means_no_contact(rig):
    """The table is lower than the probe can reach: it must report no contact rather than make up a height."""
    w = SimWorld(cube=(560, 250, 0), plate=(560, -250), offset_deg=ZERO_ERROR, table_z=-60.0)
    robot = Robot(Executor(w, rig, joint_limits(NOMINAL_CALIBRATION, 0.3)), rig, joint_limits(NOMINAL_CALIBRATION, 3.0), Table.load(ROOT / "tests/data/sim_table.json"))
    said = []
    assert arm_cal._touch_round(robot, arm_cal.TOUCHES[:2], said.append) == []
    assert len(said) == 2 and all("skipping" in s for s in said)
    w.close()


def test_one_wrong_touch_is_dropped():
    """One point is off by 13 mm: it must be dropped, and the zeros must not be pulled off."""
    limits, table = joint_limits(NOMINAL_CALIBRATION, 3.0), Table.load(ROOT / "tests/data/sim_table.json")
    table.camera.meta["base"] = {"zero_deg_seen": (np.array(table.zero) + [0.5, 1.0, -0.8, 0.8, 0.5]).tolist()}
    kin = arm_cal.Kinematics(limits, zero_deg=table.zero)
    good = [kin.solve(np.array([*arm_cal._xy(r, b), 0.0]), arm_cal.grasp_point(2.0), b).tolist()
            for r, b in ((150, -30), (150, 0), (150, 30), (185, -20), (185, 20), (220, -20), (220, 0), (220, 20), (250, 0))]
    wrong = (np.array(good[4]) - [0, 5, 0, 0, 0]).tolist()
    said = []
    kept = arm_cal._trustworthy(table, limits, good + [wrong], said.append)
    assert len(kept) == 9 and wrong not in kept and len(said) == 1
    assert np.abs(np.subtract(arm_cal.fit(limits, kept, [], arm_cal._prior(table))["zero_deg"], table.zero)).max() < 2.5


@pytest.mark.parametrize("spot, yaw, stickier", [((305, 49), 1, 1.0), ((190, -110), 35, 1.3), ((250, 90), -20, 0.7), ((235, 129), -8, 1.3)])
def test_sticky_joints_do_not_put_the_finger_on_the_cube(rig, task, spot, yaw, stickier):
    """With joints as stiff as the real arm's, stiffer or smoother, the hand goes all the way down in one go: it must not land on top of the cube nor stop half way claiming contact."""
    w = SimWorld(cube=(*spot, yaw), plate=(560, -250), offset_deg=ZERO_ERROR, friction_scale=stickier)
    robot = Robot(Executor(w, rig, joint_limits(NOMINAL_CALIBRATION, 0.3)), rig, joint_limits(NOMINAL_CALIBRATION, 3.0), Table.load(ROOT / "tests/data/sim_table.json"))
    spec = task["objects"]["cube"]
    for _ in range(3):
        robot.pick("cube", spec, robot.look().find("cube", spec))
        x, y, z, _ = w.body_xy_yaw()
        assert z > 35, "did not pick it up"
        robot.place((x, y), 0.0)
        robot.rest()
    w.close()


def pressed(w, on: str):
    """Watches the force with which the fingers press on an object. Returns a list whose item 0 is the largest force so far (N)."""
    target, tick, most, force = w.model.geom(on).id, w.tick, [0.0], np.zeros(6)

    def watched():
        tick()
        total = 0.0
        for i in range(w.data.ncon):
            c = w.data.contact[i]
            if target in (c.geom1, c.geom2) and w.model.body(w.model.geom_bodyid[c.geom1 + c.geom2 - target]).name in ("gripper", "moving_jaw_so101_v1"):
                mujoco.mj_contactForce(w.model, w.data, i, force)
                total += abs(float((np.array(c.frame).reshape(3, 3).T @ force[:3])[2]))        # vertical component only
        most[0] = max(most[0], total)
    w.tick = watched
    return most


@pytest.mark.parametrize("spot", [(230, 60), (285, -70), (190, 100)])
def test_landing_on_something_is_reported(rig, task, spot):
    """Something is under the fingers: stop gently, report contact, then back straight up without pressing down again.

    The base is not fixed and lifts when pushed hard. The old motion pressed 16-24 N for 4 s, and pressed once more on the way back.
    """
    w = SimWorld(cube=(*spot, 0), plate=(560, -250), offset_deg=ZERO_ERROR)
    robot = Robot(Executor(w, rig, joint_limits(NOMINAL_CALIBRATION, 0.3)), rig, joint_limits(NOMINAL_CALIBRATION, 3.0), Table.load(ROOT / "tests/data/sim_table.json"))
    seen = robot.look().find("cube", task["objects"]["cube"])
    robot.arm.grip(10.0)
    local, xy = arm_cal.grasp_point(2.0), np.array(robot.cam.to_robot(seen.xy_mm))
    hover = robot._solve(xy, robot.travel, local, 0.0)
    robot._go(robot._hover_path(hover, local))
    force, path = pressed(w, "cube"), robot._vertical(hover, xy, robot.travel, 6.0, local, 0.0)
    done, height = robot._lower(path, 29.0)
    assert done.status == "contact" and 22 < height < 40
    assert 0.2 < force[0] < 10.0
    force[0] = 0.0
    robot._back_up([hover] + path)
    assert force[0] < 4.0 and robot.env.heights(robot.arm.state()["measured"][:5], 0.0)[1] > robot.travel - 4
    w.close()
