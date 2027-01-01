"""Calibrating the far part of the desk (tools/calibrate.py far): the hand leaning out, workspace.far_mm set."""
import json

import cv2
import numpy as np
import pytest

import tools.calibrate as tool
from gso101 import aim, far_cal
from gso101.config import ROOT
from gso101.kinematics import FIXED_FACE_X, PAN_AXIS_X, TIP_Z, grasp_point
from gso101.motion import MotionFault
from gso101.safety import Surface
from gso101.skills import LEANS, Robot, SkillError
from gso101.table import Table, smooth
from sim.rehearse import build

WARP = [[1.0, -2.0], [3.0, 1.0], [-2.0, 8.0], [1.5, 0.5], [-3.0, 2.0], [2.0, -1.0]]


def _far(monkeypatch, robot):
    monkeypatch.setitem(robot.rig["workspace"], "far_mm", 420.0)           # the settings are shared by all tests of a run
    monkeypatch.setattr(robot.env, "far", 420.0)


def test_the_correction_goes_both_ways_and_is_kept(bench, tmp_path):
    _, robot = bench
    cam, table = robot.cam, robot.table
    plain = cam.to_robot([300.0, 200.0])
    cam.warp, table.far_surface = np.array(WARP), [4.0, -1.0]
    for xy in ((200, 30), (300, 250), (420, -90), (60, -400), (700, 0)):                        # also beyond what was measured
        assert np.allclose(cam.from_robot(cam.to_robot(xy)), xy, atol=0.05)
    assert np.allclose(cam.to_robot([300.0, 200.0]) - plain, smooth(plain) @ cam.warp, atol=1e-9)
    assert np.allclose(smooth([900.0, 900.0]), smooth([440.0, 330.0]))                          # out there it stays what it is at the edge
    table.save(tmp_path / "table.json")
    again = Table.load(tmp_path / "table.json")
    assert np.allclose(again.camera.warp, WARP) and again.far_surface == [4.0, -1.0]
    old = json.loads((tmp_path / "table.json").read_text())
    del old["camera"]["warp"], old["far_surface"]                                               # a calibration from before this existed
    (tmp_path / "old.json").write_text(json.dumps(old))
    assert Table.load(tmp_path / "old.json").camera.warp is None


def test_points_and_directions_are_converted_alike(bench):
    """Task 2 converts many points at once and reads the direction of the box from the photo: with the correction these must follow it too."""
    _, robot = bench
    cam, c = robot.cam, robot.cam.correction
    before = cam.turn_deg((300.0, 100.0))
    assert before == pytest.approx(np.degrees(np.arctan2(c[1, 0], c[0, 0])))
    cam.warp = np.array(WARP)
    many = np.array([[200.0, 30.0], [300.0, 250.0], [410.0, -80.0]])
    assert np.allclose(cam.to_robot(many), [cam.to_robot(p) for p in many])
    a = cam.to_robot([320.0, 100.0]) - cam.to_robot([280.0, 100.0])
    assert cam.turn_deg((300.0, 100.0)) == pytest.approx(np.degrees(np.arctan2(a[1], a[0])), abs=0.05) and abs(cam.turn_deg((300.0, 100.0)) - before) > 0.2


def test_the_desk_height_changes_only_far_out():
    s = Surface((1.0, 0.0, 0.0), (4.0, -2.0))
    assert s.z(PAN_AXIS_X + 250.0, 0.0) == 1.0 and s.z(PAN_AXIS_X, -260.0) == 1.0
    assert s.z(PAN_AXIS_X + 360.0, 0.0) == pytest.approx(5.0) and s.z(PAN_AXIS_X, 360.0) == pytest.approx(3.0)
    assert s.z(PAN_AXIS_X + 430.0, 0.0) == s.z(PAN_AXIS_X + 900.0, 0.0)


def test_height_is_measured_against_the_same_touch_near_the_arm():
    """The edge of the leaning fingertip comes down before its middle; how much depends on the fingers, so it must not be taken for a higher desk. One misread touch hardly counts."""
    touches = []
    for i, (r, b) in enumerate(far_cal.TOUCHES):
        xy = far_cal.spot(r, b)
        w, side = Surface.beyond(*xy)
        touches.append({"xy": xy.tolist(), "high_mm": 5.5 + w * (3.0 + 1.5 * side) + 0.2 * (-1)**i + (9.0 if i == 5 else 0.0)})
    (a, b), left = far_cal.fit_height(touches)
    assert abs(a - 3.0) < 0.5 and abs(b - 1.5) < 0.6 and int(np.abs(left).argmax()) == 5
    for few in (touches[:4], []):
        with pytest.raises(SkillError, match="not enough"):
            far_cal.fit_height(few)


def test_leaning_both_offsets_of_the_held_thing_are_kept(bench, monkeypatch):
    """Stopping short of the thing means, for a leaning hand, that it sits both across the finger faces and up along the fingers. With only the first it was put down off its place and dropped."""
    _, robot = bench
    _far(monkeypatch, robot)
    q = robot._posture(far_cal.spot(330, 20), 12.0, grasp_point(30), [], 45.0, 30.0)[1][-1]
    monkeypatch.setattr(robot.arm, "state", lambda: {"measured": [*q, 20.0], "ref": [*q, 20.0]})
    there = far_cal.spot(335, 20)                                      # 5 mm farther out than the hand stopped
    off = robot._in_hand(there, 12.0)
    assert abs(off[0]) > 2 and abs(off[1]) > 2
    assert np.allclose(robot.kin.point(q, grasp_point(30) + [0.0, *off]), robot._target(there, 12.0), atol=0.3)


def test_the_hand_does_not_hang_low_on_its_way_out(bench, task, monkeypatch):
    """2026-12-31: stretching out, the arm hung 3 cm lower than it should while moving. The lower edges of the fingers passed 15 to 25 mm above the desk, lower than the cube
    they were going to take, and knocked against the bar of the slot box."""
    world, robot = bench
    _far(monkeypatch, robot)
    world.set_plate(560.0, -250.0)
    low, tick, m, d = [999.0], world.tick, world.model, world.data
    pads = [m.geom(n).id for n in ("pad_fixed", "pad_moving")]

    def watched(*a, **k):
        out = tick(*a, **k)
        for g in pads:
            at = d.geom_xpos[g] * 1000
            if np.hypot(at[0] - PAN_AXIS_X, at[1]) > 230:
                lower = np.abs(d.geom_xmat[g].reshape(3, 3)[2]) @ m.geom_size[g] * 1000            # from the middle of the pad down to its lowest corner
                low[0] = min(low[0], at[2] - lower - world.table_z)
        return out
    above = robot._go_above

    def only_the_way_there(*a):
        monkeypatch.setattr(world, "tick", watched)
        above(*a)
        monkeypatch.setattr(world, "tick", tick)
    monkeypatch.setattr(robot, "_go_above", only_the_way_there)
    for r, b in ((330, -30), (390, 20)):
        world.set_cube(*far_cal.spot(r, b), float(b))
        robot.rest()
        robot.pick("cube", task["objects"]["cube"], robot.look().find("cube", task["objects"]["cube"]))
        robot.place(far_cal.spot(230, b), 0.0)
    assert 40 < low[0] < 70, low[0]


def test_far_moves_are_smooth_on_joints_like_the_real_ones(bench, task, monkeypatch):
    """2026-12-31, the first far calibration on the real arm: above the cube the hand shook 4-9 mm for seconds; with the cube in the hand it stood still, then lashed out 16 cm in 0.3 s;
    the second time that was taken for a collision and the calibration broke off. With the joints of that day the arm must travel, go down and come up without any of it."""
    world, robot = bench
    _far(monkeypatch, robot)
    world.set_plate(560.0, -250.0)
    world.set_cube(*far_cal.spot(376, 50), 50.0)
    world.joints.as_recorded()
    spec, tip, rows, tick = task["objects"]["cube"], lambda q: robot.kin.point(q, grasp_point(30)), [], robot.arm.tick
    monkeypatch.setattr(robot.arm, "tick", lambda: (tick(), rows.append([world.now(), *robot.arm.ref[:5], *robot.arm.measured[:5]])))
    monkeypatch.setattr(robot.arm, "settle", None)                                          # short pushes are for near the arm
    for (r, b), lean in (((408, 35), 60.0), ((376, 10), 60.0), ((322, -6), 45.0)):
        robot.pick("cube", spec, robot.look().find("cube", spec), onto=far_cal.spot(r, b))
        robot.place(far_cal.spot(r, b), 0.0)
    a = np.array(rows)
    t, be, is_ = a[:, 0], np.array([tip(q) for q in a[:, 1:6]]), np.array([tip(q) for q in a[:, 6:11]])
    speed = np.convolve(np.linalg.norm(np.diff(is_, axis=0), axis=1) / np.diff(t), np.ones(3) / 3, "same")
    assert speed.max() < 300, f"{speed.max():.0f} mm/s"
    out = np.hypot(be[:, 0] - PAN_AXIS_X, be[:, 1]) > 300
    off, k = is_ - be, np.arange(25)
    shake = np.array([np.sqrt(((q - np.stack([np.polyval(np.polyfit(k, q[:, c], 1), k) for c in range(3)], 1))**2).sum(1).mean())
                      for i in range(0, len(t) - 25, 12) if out[i:i + 25].all() for q in [off[i:i + 25]]])
    assert (shake > 1.0).mean() < 0.25 and shake.max() < 6.0, (round(float((shake > 1.0).mean()), 2), round(float(shake.max()), 1))
    assert np.percentile(np.linalg.norm(off[out], axis=1), 99) < 10.0
    assert np.hypot(*(np.asarray(world.body_xy_yaw("cube")[:2]) - far_cal.spot(322, -6))) < 12.0


def test_stuck_on_the_way_it_goes_on_or_says_so(bench, monkeypatch):
    """A joint that did not get going ended the move; nobody looked, and the rest of the way was made in one jump. Now the rest is travelled once more, and if that does not help either it is an error."""
    world, robot = bench
    _far(monkeypatch, robot)
    world.set_plate(560.0, -250.0)
    world.set_cube(150.0, -190.0, 0.0)
    robot.ready()
    hover = robot._posture(far_cal.spot(376, 30), 10.0, grasp_point(29), [], 45.0, 29.0)[0]
    reach, asked = robot.arm.reach, []

    def half_way(path, *a):
        asked.append(np.array(path))
        return reach(path[: len(path) // 2] if len(asked) == 1 else path, *a)
    monkeypatch.setattr(robot.arm, "reach", half_way)
    monkeypatch.setattr(robot.arm, "settle", None)
    robot._reach(robot._across(robot._ref(), hover))
    assert len(asked) == 2 and np.abs(robot.arm.measured[:5] - hover).max() < 1.0
    robot.ready()
    here = robot._ref()[:5].copy()
    monkeypatch.setattr(robot.arm, "reach", lambda path, *a: None)                              # it does not move at all
    with pytest.raises(SkillError, match="stopped .* degrees before it got there"):
        robot._reach(robot._across(robot._ref(), hover))
    assert np.abs(robot._ref()[:5] - here).max() < 0.1


def test_a_posture_that_exists_is_never_called_too_far(bench, monkeypatch):
    """The quick check only saves time: two seconds of standing still with the cube in the hand."""
    _, robot = bench
    _far(monkeypatch, robot)
    rng, too_far, ruled = np.random.default_rng(4), robot._too_far, 0
    for _ in range(60):
        r, b, lean = rng.uniform(170, 425), rng.uniform(-90, 90), float(rng.choice(LEANS))
        no = too_far(far_cal.spot(r, b), 10.0, lean)
        ruled += no
        if no:
            monkeypatch.setattr(robot, "_too_far", lambda *a: False)
            assert robot._posture(far_cal.spot(r, b), 10.0, grasp_point(29), [], lean, 45.0) is None, (r, b, lean)
            monkeypatch.setattr(robot, "_too_far", too_far)
    assert ruled >= 5


def test_after_a_fault_the_arm_comes_back_too(bench, monkeypatch, tmp_path):
    """The fault of 2026-12-31 left the arm stretched out in the air, the cube in its hand, until someone noticed."""
    world, robot = bench
    _far(monkeypatch, robot)
    world.set_plate(560.0, -250.0)
    world.set_cube(265.0, 65.0, 0.0)
    path = tmp_path / "table.json"
    robot.table.save(path)
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(tool, "moving_arm", lambda rig: (robot.arm, {"real": True}, robot.kin.limits, path))
    monkeypatch.setattr(far_cal, "collect_touches", lambda *a, **k: [])
    monkeypatch.setattr(far_cal, "fit_height", lambda touches: None)
    mine = []

    def breaks_off(robot, name, spec, out):
        mine.append(robot)
        robot.pick(name, spec, robot.look().find(name, spec), onto=far_cal.spot(376, 20))
        robot._go([robot._raised(robot._posture(far_cal.spot(376, 20), 10.0, grasp_point(29), [], 45.0, 29.0)[1][-1], 29.0)], 0.5)
        raise MotionFault("the real position is far from the goal")
    monkeypatch.setattr(far_cal, "collect_places", breaks_off)
    with pytest.raises(SystemExit, match="unchanged"):
        tool.far(robot.rig, "cube_plate")
    assert mine[0].at_rest() and not mine[0].holding


def _apart(world, robot, spec, points):
    """How far photo and joints are apart for the cube on each of these real spots (mm). Only the simulation can know."""
    out, local = [], grasp_point(0.0)
    for r, b in points:
        p = far_cal.spot(r, b)
        robot.rest()
        world.set_cube(float(p[0]), float(p[1]), 10.0)
        photo = robot.cam.to_robot(robot.look().find("cube", spec).xy_mm)
        world.set_cube(150.0, -190.0, 0.0)
        posture = next(found for lean in LEANS if (found := robot._posture(p, 20.0, local, [b, b + 90.0] if not lean else [b + 90.0], lean, 20.0)))
        lean = next(v for v in LEANS if abs(robot.kin.tilt_deg(posture[1][-1]) - v) < 7.6)
        robot._go(robot._hover_path(posture[0], local, lean))
        robot._glide(posture[1], 0.35)
        robot.arm.idle(0.5)
        hand = world.data.body("gripper")
        really = (hand.xpos * 1000 + hand.xmat.reshape(3, 3) @ [FIXED_FACE_X, 0, TIP_Z])[:2]
        out.append(np.hypot(*(photo - p - (robot.kin.point(robot.arm.state()["measured"][:5], local)[:2] - really))))
        robot.ready()
    robot.rest()
    return np.array(out)


@pytest.mark.parametrize("stretch", [0.96, 1.0], ids=["photo stretched 4 percent", "nothing wrong"])
def test_the_far_part_is_put_right_and_a_good_calibration_left_alone(monkeypatch, tmp_path, capsys, stretch):
    """The whole command. 2026-12-30: with a left-right scale 4 % off, fitted near the arm, the photo was 12 mm off at 40 cm."""
    world, robot, rig, task = build(seed=3, base_give=0.3, lens_off=(12.7, -30.9))
    spec, path = task["objects"]["cube"], tmp_path / "config" / "table.json"
    _far(monkeypatch, robot)
    robot.cam.correction = np.diag([1.0, stretch]) @ robot.cam.correction
    robot.table.report["wrist"] = {"offset_mm": [1.0, 2.0]}
    robot.table.save(path)
    points = [(235, 40), (340, -45), (380, 10), (400, 42)]
    before = _apart(world, robot, spec, points)
    world.set_cube(200.0, 110.0, 20.0)
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(tool, "moving_arm", lambda rig: (robot.arm, {"real": True}, robot.kin.limits, path))
    tool.far(rig, "cube_plate")
    said = capsys.readouterr().out
    table = Table.load(path)
    assert "passed" in said and table.report["far"]["points"] >= 15
    assert len(list(path.parent.glob("*_before_far.json"))) == 1 and len(list((tmp_path / "runs").glob("*_far_cal.json"))) == 1
    if stretch == 1.0:
        assert table.camera.warp is None and "nothing to correct" in said and "offset_mm" in table.report["wrist"]
        return
    after = _apart(world, Robot(robot.arm, rig, robot.kin.limits, table), spec, points)
    assert before.mean() > 5 and after.mean() < 2.6 and after.max() < 4.5, (before.round(1), after.round(1))
    assert "offset_mm" not in table.report["wrist"]                                             # measured against the old conversion
    world.close()


def test_it_never_stops_stretched_out_with_the_cube_in_the_hand(bench, task, monkeypatch, tmp_path):
    """Held stretched out the shoulder was at 61 C within minutes (2026-12-30). If it cannot go on, the arm comes back, lets the cube go and folds up; the calibration stays."""
    world, robot = bench
    _far(monkeypatch, robot)
    world.set_plate(560.0, -250.0)
    world.set_cube(*far_cal.spot(376, 20), 20.0)
    path = tmp_path / "table.json"
    robot.table.save(path)
    before = path.read_text()
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(tool, "moving_arm", lambda rig: (robot.arm, {"real": True}, robot.kin.limits, path))
    monkeypatch.setattr(far_cal, "collect_touches", lambda *a, **k: [])
    monkeypatch.setattr(far_cal, "fit_height", lambda touches: None)

    def breaks_off(robot, name, spec, out):
        seen = robot.look().find(name, spec)
        robot.pick(name, spec, seen)
        assert robot.holding["lean"] >= 45 and not robot.at_rest()
        raise SkillError("path", "no way on from here")
    monkeypatch.setattr(far_cal, "collect_places", breaks_off)
    with pytest.raises(SystemExit, match="no way on from here. The calibration is unchanged"):
        tool.far(robot.rig, "cube_plate")
    x, y, z, _ = world.body_xy_yaw()
    assert np.abs(np.array(robot.arm.state()["measured"][:5]) - robot.rig["arm"]["rest_deg"]).max() < 5
    assert np.hypot(x - 249, y) < 60 and z < 12 and path.read_text() == before


def test_a_cube_that_rolled_away_is_found_again(bench, task, monkeypatch):
    world, robot = bench
    world.set_cube(300.0, 150.0, 10.0)
    found = far_cal._find(robot, "cube", task["objects"]["cube"], near=(250.0, 60.0))
    assert np.hypot(*(robot.cam.to_robot(found.xy_mm) - [300.0, 150.0])) < 8


def test_a_new_near_calibration_forgets_the_far_one(bench):
    _, robot = bench
    robot.cam.warp = np.array(WARP)
    seen = np.array([[200, 50], [250, -80], [180, 90], [270, 10], [220, -30], [240, 60]], float)
    robot.cam.fit_correction(seen, seen + 1.0)
    assert robot.cam.warp is None


def test_the_desk_must_be_clear(bench, task, monkeypatch, tmp_path, capsys):
    """The hand goes over the whole reach: anything besides the cube is named and outlined, and nothing moves over it."""
    world, robot = bench                                               # with the plate on the desk
    _far(monkeypatch, robot)
    path = tmp_path / "table.json"
    robot.table.save(path)
    _, at, others = far_cal.in_the_way(robot, "cube", task["objects"]["cube"])
    assert np.hypot(*(at - [250, 80])) < 6 and len(others) == 1 and np.hypot(*(others[0].xy - [235, -100])) < 15
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(tool, "moving_arm", lambda rig: (robot.arm, {"real": True}, robot.kin.limits, path))
    with pytest.raises(SystemExit, match="take these away"):
        tool.far(robot.rig, "cube_plate")
    assert "to the right" in capsys.readouterr().out
    drawn = cv2.imread(str(next((tmp_path / "runs").glob("*_far_cal.jpg"))))
    assert ((drawn[..., 2] > 200) & (drawn[..., 1] < 90) & (drawn[..., 0] < 90)).sum() > 300         # the red outline
    assert Table.load(path).camera.warp is None


def test_only_with_the_reach_set_and_the_arm_calibrated(bench, monkeypatch, tmp_path):
    _, robot = bench
    path, rig = tmp_path / "table.json", robot.rig
    table = Table(robot.cam)
    table.save(path)
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(tool, "moving_arm", lambda rig: (robot.arm, {"real": True}, robot.kin.limits, path))
    monkeypatch.setitem(rig["workspace"], "far_mm", 0)
    with pytest.raises(SystemExit, match="clamp the base down"):
        tool.far(rig, "cube_plate")
    monkeypatch.setitem(rig["workspace"], "far_mm", 420.0)
    with pytest.raises(SystemExit, match="calibrate near the arm first"):
        tool.far(rig, "cube_plate")


def test_aim_only_shifts_and_turns():
    """A ring slides outwards as the fingers open: that must not be taken for a stretched photo. On 2026-12-30 it was, and far out photo and hand were then 14 mm apart."""
    marks = []
    for i, (x, y) in enumerate([(180, 60), (250, -70), (220, 110), (270, 10), (190, -40), (240, 60)]):
        a = np.radians(60.0 * (i % 2) + np.degrees(np.arctan2(y, x - PAN_AXIS_X)))
        marks.append({"hand_mm": [x, y], "seen_mm": [x + 3.0, 1.03 * y - 2.0], "grip": [np.cos(a), np.sin(a)]})
    camera = Table.load(ROOT / "tests" / "data" / "real_table.json").camera
    wide = lambda: float(np.linalg.norm(np.subtract(camera.to_robot((380.0, 150.0)), camera.to_robot((380.0, -150.0)))))
    was, found = wide(), aim.solve(marks)
    aim.correct(camera, found)
    assert "stretch" not in found and found["used"] >= 4 and abs(wide() - was) < 0.3, "the photo keeps its scale"


def test_hot_servos_get_a_rest(bench, monkeypatch):
    _, robot = bench
    heat, waited, folded = iter([far_cal.HOT + 2, far_cal.HOT + 2, far_cal.COOL + 3, far_cal.COOL + 1, far_cal.COOL - 1]), [], []
    monkeypatch.setattr(robot.arm, "health", lambda: {"temperature_c": {"shoulder_lift": next(heat)}}, raising=False)
    monkeypatch.setattr(far_cal.time, "sleep", waited.append)
    monkeypatch.setattr(robot, "rest", lambda: folded.append(1))
    far_cal.cool(robot, say=lambda *_: None)
    assert folded == [1] and len(waited) == 2
