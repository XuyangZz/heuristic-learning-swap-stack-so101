"""Calibrating the far part of the desk (tools/calibrate.py far): the hand leaning out, workspace.far_mm set."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import tools.calibrate as tool
from gso101 import aim, far_cal, outline
from gso101.config import ROOT, load_yaml
from gso101.kinematics import FIXED_FACE_X, PAN_AXIS_X, TIP_Z, grasp_point
from gso101.motion import MotionFault
from gso101.safety import Surface
from gso101.skills import LEANS, Robot, SkillError
from gso101.table import Table, smooth
from sim.rehearse import build
from sim.self_cal import with_holder
from sim.swap import bench as swap_bench
from sim.world import AS_THE_REAL_ONE, calibrated_near, fingers

REACH = [[280.0, 5.0, 0.0], [5.6, -2.8, 0.7], [-1.3, 0.4, 0.0]]            # as on the real arm: much on the right, little on the left
WARP = [[1.0, -2.0], [3.0, 1.0], [-2.0, 8.0], [1.5, 0.5], [-3.0, 2.0], [2.0, -1.0]]


def _far(monkeypatch, robot):
    monkeypatch.setitem(robot.rig["workspace"], "far_mm", 420.0)           # the settings are shared by all tests of a run
    monkeypatch.setattr(robot.env, "far", 420.0)


def test_the_correction_goes_both_ways_and_is_kept(bench, tmp_path):
    _, robot = bench
    cam, table = robot.cam, robot.table
    plain = cam.to_robot([300.0, 200.0])
    cam.warp, table.far_surface = np.array(WARP), [4.0, -1.0]
    for reach in (None, np.array(REACH)):
        cam.reach = reach
        for xy in ((200, 30), (315, -60), (300, 250), (420, -90), (60, -400), (700, 0)):        # also beyond what was measured, and where the leaning hand takes over
            assert np.allclose(cam.from_robot(cam.to_robot(xy)), xy, atol=0.05)
    table.save(tmp_path / "table.json")
    assert np.allclose(Table.load(tmp_path / "table.json").camera.reach, REACH)
    cam.reach = None
    assert np.allclose(cam.to_robot([300.0, 200.0]) - plain, smooth(plain) @ cam.warp, atol=1e-9)
    assert np.allclose(smooth([900.0, 900.0]), smooth([440.0, 330.0]))                          # out there it stays what it is at the edge
    table.save(tmp_path / "table.json")
    again = Table.load(tmp_path / "table.json")
    assert np.allclose(again.camera.warp, WARP) and again.far_surface == [4.0, -1.0]
    old = json.loads((tmp_path / "table.json").read_text())
    assert "reach" not in old["camera"]
    del old["camera"]["warp"], old["far_surface"]                                               # a calibration from before this existed
    (tmp_path / "old.json").write_text(json.dumps(old))
    assert Table.load(tmp_path / "old.json").camera.warp is None


def test_near_the_arm_the_short_hand_changes_nothing(bench):
    """Where the hand is upright photo and hand agree, only the leaning one comes out short: what stands within the upright one's reach must be taken as before. Farther out the hand is sent that much farther, along its own direction."""
    _, robot = bench
    cam, near, far = robot.cam, far_cal.spot(275.0, -30.0), far_cal.spot(400.0, 40.0)
    at = {k: cam.from_robot(p) for k, p in (("near", near), ("far", far))}
    cam.reach = np.array(REACH)
    assert np.allclose(cam.to_robot(at["near"]), near)
    b = np.radians(40.0)
    more = cam.to_robot(at["far"]) - far
    assert more @ [np.cos(b), np.sin(b)] == pytest.approx(5.6 - 2.8 * 40 / 45 + 0.7, abs=0.01) and more @ [-np.sin(b), np.cos(b)] == pytest.approx(-1.3 + 0.4 * 40 / 45, abs=0.01)
    assert np.allclose(cam.to_robot(np.array([at["near"], at["far"]])), [cam.to_robot(at["near"]), cam.to_robot(at["far"])])
    turn = cam.turn_deg(cam.from_robot(far_cal.spot(282.5, 45.0)))                              # a box lying there is moved as a whole, not turned
    cam.reach = None
    assert turn == pytest.approx(cam.turn_deg(cam.from_robot(far_cal.spot(282.5, 45.0))), abs=0.01)


def test_the_real_hand_is_seen_to_be_short_and_a_covered_one_is_not_believed():
    """The twelve pictures of the first run on the real arm, 2026-12-31. In six the finger is in view: on the right it is 6 to 7 mm nearer in the photo than by the joints, on the left 3. Drawn back onto
    them, enlarged six times, the outline lies on the edges of the real finger. In the other six the wrist camera or its cable covers it. The outline of the whole hand had come to lie on those: that run
    said 3 mm on average and "passed"."""
    folder, size, cut = ROOT / "tests/data/far_hands", (1280, 720), (230, 210)
    table, rows, sheet = Table.load(folder / "table.json"), json.loads((folder / "hands.json").read_text()), cv2.imread(str(folder / "hands.jpg"))
    shape, hands = outline.ArmShape((2 * size[0], 2 * size[1])), []
    for i, row in enumerate(rows):
        (x, y), (w, h), (r, c) = row["corner"], cut, divmod(i, 6)
        part = sheet[h * r:h * (r + 1), w * c:w * (c + 1)]
        image = np.full((size[1], size[0], 3), np.median(part[:30, :30], axis=(0, 1)), np.uint8)
        image[y:y + h, x:x + w] = part
        hands.append(outline.hand_off(shape, image, row["joints_deg"], row["grip_deg"], table))
    shape.close()
    seen = [h["match"] > far_cal.SEEN for h in hands]
    assert seen == [row["in_view"] for row in rows], [h["match"] for h in hands]
    short = [far_cal.short(table, h)[1][0] for h, ok in zip(hands, seen) if ok]
    assert np.abs(np.array(short) - [7.2, 7.0, 7.4, 2.6, 5.8, 6.0]).max() < 1.5, short
    reach, left, note = far_cal.fit_hands(table, hands)
    table.camera.reach = reach
    there = lambda b: float(table.camera._more(350.0, np.radians(b))[0])
    assert 5.5 < there(-35) < 8.5 and 1.0 < there(48) < 4.5 and left.mean() < 1.2, (there(-35), there(48), left)
    assert "only 1 times on the left" in note


class Plain:
    """A calibration whose pixels are mm in the arm's coordinates."""
    surface, far_surface = (0.0, 0.0, 0.0), None
    camera = SimpleNamespace(to_table=lambda px, high: np.array(px, float), to_robot=lambda p, reaching: np.asarray(p, float))


def _hand(r, b, short, right=0.0, match=0.8) -> dict:
    u = np.array([np.cos(np.radians(b)), np.sin(np.radians(b))])
    joints = np.array([PAN_AXIS_X, 0.0]) + r * u
    return {"joints_mm": [*joints.tolist(), 30.0], "px": (joints - short * u - right * np.array([-u[1], u[0]])).tolist(), "match": match}


def test_one_bad_picture_hardly_counts_and_too_few_are_refused():
    places = [(r, b) for r in (300, 340, 380, 410) for b in (-40, -15, 50)]
    hands = [_hand(r, b, 5.0 - 3.0 * b / 45, -1.0) for r, b in places]
    (_, far, left), rest, note = far_cal.fit_hands(Plain, [*hands, _hand(390, 0, -14.0, 9.0, 0.65), _hand(350, 0, -16.0, -16.0, 0.2)])
    assert np.abs(far - [5.0, -3.0, 0.0]).max() < 0.7 and np.abs(left - [-1.0, 0.0, 0.0]).max() < 0.5 and not note
    (_, over, _), *_ = far_cal.fit_hands(Plain, [_hand(r, b, -6.0) for r, b in places])[0]      # should a hand be farther out than it reads: still no two places that become one
    assert over > 11.0
    assert "0 times on the left" in far_cal.fit_hands(Plain, [h for h, (_, b) in zip(hands, places) if b < 0])[2]
    with pytest.raises(SkillError, match="only 5 of 9"):
        far_cal.fit_hands(Plain, [*hands[:5], *({**h, "match": 0.2} for h in hands[:4])])
    with pytest.raises(SkillError, match="bumped"):
        far_cal.fit_hands(Plain, [_hand(r, b, 30.0) for r, b in places])


def test_an_arm_shorter_than_its_model_reaches_what_the_photo_shows(monkeypatch):
    """Trial 4 of 2026-12-31: links a few mm shorter than the model's. Calibrated near the arm with the hand upright it is right there, and 6 to 10 mm short with the hand leaning far out;
    the fingers closed on the empty slot beside the bar. It looks where its hand is; then the real fingertip comes to where the photo shows a thing."""
    world, robot = swap_bench(load_yaml("config/tasks/slot_swap.yaml"), far_mm=420.0, box=(620.0, 0.0, 0.0), links_mm=AS_THE_REAL_ONE)
    zero, desk = calibrated_near(AS_THE_REAL_ONE)
    table = robot.table
    table.zero, table.surface[0] = [a + b for a, b in zip(table.zero, zero)], table.surface[0] + desk
    again = lambda: Robot(robot.arm, robot.rig, robot.kin.limits, table)
    lens = cv2.Rodrigues(world.R)[0], world.t, world.K, world.dist

    def off(robot, r, b, lean):
        """A thing lies there; the hand is sent to where the photo shows it. How far from it does the fingertip really come (mm)?"""
        there, high = far_cal.spot(r, b), 30.0
        px = cv2.projectPoints(np.array([[*there, world.table_z + high]]), *lens)[0].reshape(-1, 2)
        goal = robot.cam.to_robot(robot.cam.to_table(px, high)[0])
        hover, down = robot._posture(goal, high, grasp_point(0.0), [b + 90.0], lean, 30.0)[:2]
        robot._go_above(hover, grasp_point(0.0), lean)
        robot._lower(down, 45.0)
        robot.arm.idle(0.5)
        q, hand = np.array(robot.arm.state()["measured"][:5]), world.data.body("gripper")
        really = hand.xpos * 1000 + hand.xmat.reshape(3, 3) @ grasp_point(0.0)
        missed = goal - robot.kin.point(q, grasp_point(0.0))[:2]                        # stiff joints stop a little short; that is not what this is about
        robot._back_up([hover, *down])
        return float(np.hypot(*(really[:2] + missed - there)))
    places = ((310, -25, 45.0), (350, 30, 45.0), (385, -10, 60.0), (400, 30, 60.0))
    robot = again()
    robot.start()
    before = [off(robot, *p) for p in places]
    robot.ready()
    said = far_cal.use_hands(table, far_cal.collect_hands(robot, say=lambda *_: None))
    after = [off(again(), *p) for p in places]
    assert min(before) > 4.5 and max(after) < 3.0 and np.mean(after) < 2.0, (np.round(before, 1), np.round(after, 1), said)
    assert said["pictures"] >= 10 and said["left_mm"][0] < 1.5
    world.close()


def test_the_wrist_camera_in_the_way_is_not_taken_for_the_hand():
    """As on the real arm the wrist camera and its holder are in the overhead pictures, and straight ahead and a little to the left they cover the fingers (2026-12-31: six of twelve pictures, and the
    calibration passed with half of what was missing). Such a picture must be refused; the others must be right. The hand is held out at five such places and at the usual ones; on the left the other
    finger covers one side of it, and the lamp lights one of its faces and not the next."""
    world, robot = swap_bench(load_yaml("config/tasks/slot_swap.yaml"), far_mm=420.0, box=(620.0, 0.0, 0.0), links_mm=AS_THE_REAL_ONE)
    with_holder(world)
    zero, desk = calibrated_near(AS_THE_REAL_ONE)
    table = robot.table
    table.zero, table.surface[0] = [a + b for a, b in zip(table.zero, zero)], table.surface[0] + desk
    robot = Robot(robot.arm, robot.rig, robot.kin.limits, table)
    robot.start()
    photo, truth = far_cal._photo, []

    def with_truth(robot):
        view, hand = photo(robot), world.data.body("gripper")
        tip = hand.xpos * 1000 + hand.xmat.reshape(3, 3) @ outline.TIP
        truth.append(cv2.projectPoints(tip[None], cv2.Rodrigues(world.R)[0], world.t, world.K, world.dist)[0].ravel())
        return view
    far_cal._photo = with_truth
    try:
        hands = far_cal.collect_hands(robot, say=lambda *_: None, plan=[*far_cal.HANDS, (300, 3, 45), (345, 18, 50), (385, 2, 55), (385, 30, 55), (410, 20, 60)])
    finally:
        far_cal._photo = photo
    seen = [h["match"] > far_cal.SEEN for h in hands]
    off = [np.abs(far_cal.short(table, h)[1] - far_cal.short(table, {**h, "px": t})[1]).max() for h, t in zip(hands, truth)]
    assert len(hands) == 21 and all(seen[:10]) and sum(seen[10:16]) >= 4 and not any(seen[16:]), [(h["joints_mm"], h["match"]) for h in hands]
    assert max(o for o, ok in zip(off, seen) if ok) < 1.6, [(h["joints_mm"], ok, round(float(o), 1)) for h, ok, o in zip(hands, seen, off)]          # mm
    world.close()


def test_the_hand_alone_can_be_looked_at_again(monkeypatch, tmp_path, capsys):
    """tools/calibrate.py far --hand: two minutes, without the cube, on top of an earlier complete one. What was measured of the desk's height stays."""
    world, robot = swap_bench(load_yaml("config/tasks/slot_swap.yaml"), far_mm=420.0, box=(620.0, 0.0, 0.0), links_mm=AS_THE_REAL_ONE)
    zero, desk = calibrated_near(AS_THE_REAL_ONE)
    table, path = robot.table, tmp_path / "table.json"
    table.zero, table.surface[0], table.report["correction"] = [a + b for a, b in zip(table.zero, zero)], table.surface[0] + desk, {}
    table.save(path)
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(tool, "moving_arm", lambda rig: (robot.arm, {"real": True}, robot.kin.limits, path))
    with pytest.raises(SystemExit, match="measure everything"):
        tool.far(robot.rig, "cube_plate", hand=True)
    table.far_surface, table.report["far"] = [3.0, -0.5], {"before_mm": [2.2, 4.2], "after_mm": [1.8, 4.2], "corrected": False}
    table.save(path)
    tool.far(robot.rig, "cube_plate", hand=True)
    said, new = capsys.readouterr().out, Table.load(path)
    assert "passed" in said and "mm short of where the photo puts things on the right" in said and "touches the desk" not in said
    assert len(list((tmp_path / "runs").glob("*_far_hand/*.jpg"))) >= 10, "the pictures are kept, to look at"
    assert 4.0 < new.camera.reach[1][0] < 10.0 and new.far_surface == [3.0, -0.5] and new.report["far"]["before_mm"] == [2.2, 4.2] and new.report["far"]["hand"]["pictures"] >= 10
    assert np.abs(np.array(robot.arm.state()["measured"][:5]) - robot.rig["arm"]["rest_deg"]).max() < 5 and len(list((tmp_path / "runs").glob("*_far_hand.json"))) == 1
    world.close()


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
    pads = fingers(m)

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
    # this arm is not calibrated out there; where the cube ends varies by 4 mm with the smallest change to the simulated fingers (10.4 to 13.7 mm off in five versions of them, 2027-01-01)
    assert np.hypot(*(np.asarray(world.body_xy_yaw("cube")[:2]) - far_cal.spot(322, -6))) < 15.0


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
    monkeypatch.setattr(far_cal, "collect_hands", lambda *a, **k: [])
    monkeypatch.setattr(far_cal, "use_hands", lambda *a: {"pictures": 0, "of": 0, "short_mm": {"right": 0.0, "ahead": 0.0, "left": 0.0}, "left_mm": [0.0, 0.0]})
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
    monkeypatch.setattr(far_cal, "collect_hands", lambda *a, **k: [])
    monkeypatch.setattr(far_cal, "use_hands", lambda *a: {"pictures": 0, "of": 0, "short_mm": {"right": 0.0, "ahead": 0.0, "left": 0.0}, "left_mm": [0.0, 0.0]})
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
    robot.cam.warp, robot.cam.reach = np.array(WARP), np.array(REACH)
    seen = np.array([[200, 50], [250, -80], [180, 90], [270, 10], [220, -30], [240, 60]], float)
    robot.cam.fit_correction(seen, seen + 1.0)
    assert robot.cam.warp is None and robot.cam.reach is None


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
