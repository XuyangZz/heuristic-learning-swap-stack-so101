"""The arm calibrates the overhead camera by itself (gso101/outline.py, gso101/self_cal.py, tools/self_calibrate.py)."""
import json
import shutil

import cv2
import mujoco
import numpy as np
import pytest

import tools.self_calibrate as tool
from gso101 import far_cal, outline, self_cal
from gso101.camera_cal import rough_camera
from gso101.config import NOMINAL_CALIBRATION, ROOT, joint_limits, load_yaml
from gso101.kinematics import PAN_AXIS_X, Kinematics, grasp_point
from gso101.motion import Executor
from gso101.outline import GRID, Guess, Shots, moved
from gso101.rings import Parts, look_at_parts
from gso101.skills import Robot
from gso101.table import CalibrationError, Table
from gso101.vision import Scene
from sim.self_cal import HOLDER, knock, landing, limits, rig_world, stand
from sim.world import SimWorld

REAL = ROOT / "tests" / "data" / "self_cal"
quiet = dict(say=lambda *_: None)


@pytest.fixture(scope="module")
def posed():
    """A rig the program knows nothing about: camera at the arm's left, tilted, another lens, joints up to 4 deg off. With
    the pictures of all poses, and what the program makes of them."""
    world, zero = rig_world(3)
    shots = stand(world, zero)
    first = self_cal.work_out(shots, [], None, **quiet)
    yield world, zero, shots, first
    world.close()


def test_finds_the_camera_from_nothing(posed):
    world, zero, shots, first = posed
    assert not first.problem, first.problem
    touches = [Kinematics(outline.ANY_ANGLE, zero_deg=zero).solve((PAN_AXIS_X + r * np.cos(np.radians(b)), r * np.sin(np.radians(b)), world.table_z), outline.TIP, b, max_tilt_deg=10.0)
               for r, b in self_cal.free_spots(shots, first.fit.guess)]
    assert len(touches) >= 5
    full = self_cal.work_out(shots, touches, None, near=first.fit, **quiet)
    off = landing(world, zero, full.table)
    assert not full.problem and off[:, 0].mean() < 1.5 and off[:, 0].max() < 2.5 and np.abs(off[:, 1]).max() < 1.5, (full.report, off)
    assert "correction" in full.table.report and full.table.camera.meta["base"]["zero_deg_seen"], "tools/preflight.py and tools/calibrate.py arm look for these"
    # lens and height are right too, not only their ratio: something 50 mm tall is seen where it is
    top = np.array([[260.0, -90.0, 50.0]])
    px = cv2.projectPoints(top, cv2.Rodrigues(world.R)[0], world.t, world.K, world.dist)[0].reshape(-1, 2)
    pan = np.radians(zero[0])
    true = np.array([[np.cos(-pan), np.sin(-pan)], [-np.sin(-pan), np.cos(-pan)]]) @ (top[0, :2] - [PAN_AXIS_X, 0]) + [PAN_AXIS_X, 0]          # the new calibration has no pan zero, see outline.PAN
    assert np.hypot(*(full.table.camera.to_table(px, 50.0)[0] - true)) < 2.5


def test_after_a_knock_only_the_camera_is_new(posed):
    """The joints were calibrated before: the camera is found again without touching anything, the zeros and the wrist
    camera's calibration stay as they were."""
    world, zero, shots, _ = posed
    old = Table(rough_camera({"cameras": {"top": {"width": 1280, "height": 720}}}), zero, (world.table_z, 0.0, 0.0), {"correction": {}, "far": {"corrected": True}, "wrist": {"offset_mm": [3.0, 5.0], "after_mm": 1.0}},
                {"at_mm": [1, 2, 3], "turn": [0, 0, 0]}, (1.0, 0.0, 0.0))
    old.camera.warp = np.ones((6, 2))
    new = self_cal.work_out(shots, [], old, **quiet)
    off = landing(world, zero, new.table)
    assert not new.problem and off[:, 0].mean() < 1.5 and off[:, 0].max() < 2.5, (new.problem, off)
    assert new.table.zero == old.zero and new.table.surface == old.surface and new.table.wrist == old.wrist
    # what was measured far out and with the wrist camera against the old picture must not count as measured any more: tools/trials.py go asks for "far"
    assert new.table.camera.warp is None and new.table.far_surface is None and "far" not in new.table.report and new.table.report["wrist"] == {"after_mm": 1.0}
    assert "far" in old.report and "offset_mm" in old.report["wrist"], "the calibration in use is left alone"


def test_goes_low_only_where_nothing_lies(posed):
    """Close to the desk the hand would run into the cube: poses above or right beside things are not used."""
    world, zero, shots, first = posed
    poses, pan = self_cal.low_poses(shots, first.fit.guess), zero[0]
    assert len(poses) >= 10 and {q[3] > 0 for q in poses} == {True, False}, poses
    things = [world.body_xy_yaw()[:2], world.data.body("plate").xpos[:2] * 1000]
    for thing, size in zip(things, (15.0, 70.0)):
        for r, b, *_ in poses:
            tip = [PAN_AXIS_X + r * np.cos(np.radians(b - pan)), r * np.sin(np.radians(b - pan))]              # the new calibration has no pan zero, see outline.PAN
            assert np.hypot(*(np.array(thing) - tip)) > size + 35, (thing, r, b)
    empty = Shots([np.full_like(shots.images[0], 255)] * 3, shots.readings[:3, :5], shots.readings[:3, 5])
    empty.things[:] = True
    assert self_cal.low_poses(empty, first.fit.guess) == []


def test_refuses_what_it_cannot_trust(posed, tmp_path):
    world, zero, shots, first = posed
    old = Table(first.table.camera, zero + [0, 0, 0, 5.0, 0], (world.table_z, 0.0, 0.0), {"correction": {}})
    assert "--all" in self_cal.work_out(shots, [], old, **quiet).note, "the joints were calibrated again since"
    grey = Shots([np.full_like(shots.images[0], 128)] * len(shots), shots.readings[:, :5], shots.readings[:, 5])
    lost = self_cal.work_out(grey, [], None, **quiet)
    assert "does not show" in lost.problem
    assert "does not fit" in self_cal._judge({"matched": 0.2, "error_px": 1.0, "expected_mm": [0.5, 1.0]}, 0, False)
    assert "touches" in self_cal._judge({**first.report, "touch_error_mm": [0.5, 0.9]}, 3, True)
    path = tmp_path / "table.json"
    path.write_text("the old one")
    with pytest.raises(CalibrationError):
        self_cal.save(lost, path)
    assert path.read_text() == "the old one"
    self_cal.save(first, path)
    assert np.allclose(Table.load(path).camera.t, first.table.camera.t) and len(list(tmp_path.glob("table.*.json"))) == 1, "the old one is kept"


def test_a_saved_calibration_and_back():
    """Also one with a zero error of the base joint and the correction of the put-down-and-look step."""
    table = Table.load(ROOT / "tests/data/real_table.json")
    camera = Guess.of(table).camera(table.camera.size, table.zero[0])
    for x in (150.0, 240.0, 330.0):
        for y in (-150.0, 0.0, 150.0):
            px = table.camera.project([[*table.camera.from_robot([x, y]), 0.0]])
            assert np.hypot(*(camera.to_table(px)[0] - [x, y])) < 1.0


@pytest.mark.parametrize("wrong", [(0, 0, 0, 0, 0), (1, 4, -4, -4, 3), (-1, -4, 4, 4, -3)])
def test_stays_high_and_clear_of_its_own_base(rig, wrong):
    """Before the first calibration the joints may be 4 deg off. From the ready pose to the last pose, with real motion, no
    part of hand and forearm comes near the desk, and the wrist camera stays away from the base."""
    world = SimWorld(cube=(480, 280, 20), plate=(500, -300), offset_deg=wrong, loose_base=2.7)
    m, d, tick, seen = world.model, world.data, world.tick, []
    parts = {g: m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:][:m.mesh_vertnum[m.geom_dataid[g]]][::40] for g in range(m.ngeom)
             if m.geom_group[g] == 2 and m.body(m.geom_bodyid[g]).name in ("lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")}

    def ticked():
        tick()
        if up[0] and int(world.now() * 50) % 5 == 0:
            hand = d.body("gripper")
            eye = hand.xpos * 1000 + hand.xmat.reshape(3, 3) @ np.array(rig["cameras"]["wrist"]["reference_hand_eye"]["at_mm"])
            seen.append((min(((v @ d.geom_xmat[g].reshape(3, 3).T)[:, 2] + d.geom_xpos[g][2]).min() for g, v in parts.items()) * 1000 - world.table_z, np.hypot(eye[0] - PAN_AXIS_X, eye[1])))

    world.tick, up, over = ticked, [False], [False]
    arm = Executor(world, rig, joint_limits(NOMINAL_CALIBRATION, rig["arm"]["drive_margin_deg"]))
    robot = Robot(arm, rig, limits(rig), Table(rough_camera(rig)))
    ready, rest = robot.ready, robot.rest
    robot.ready = lambda: (ready(), up.__setitem__(0, not over[0]))             # watch from the ready pose until it folds up again
    robot.rest = lambda: (over.__setitem__(0, True), up.__setitem__(0, False), rest())
    shots = self_cal.record(robot, **quiet)
    low, near = np.min(seen, axis=0)
    assert len(shots) == len(self_cal.POSES) + 1 and low > 45 and near > 130 and world.rocked() < 0.3, (len(shots), low, near, world.rocked())
    assert np.abs(robot._ref()[:5] - rig["arm"]["rest_deg"]).max() < 8, "folded again"
    world.close()


def test_the_whole_thing(rig, monkeypatch, tmp_path, capsys):
    """As on site, with the command line tool: calibrate everything, knock the camera, notice it, find it again."""
    world = SimWorld(cube=(250, 80, 20), plate=(235, -100), offset_deg=(0.8, 1.5, -3.0, -2.0, 1.5), loose_base=2.7, seed=4)
    arm = Executor(world, rig, joint_limits(NOMINAL_CALIBRATION, rig["arm"]["drive_margin_deg"]))
    arm.info, arm.frame = lambda: {"real": False, "motion": True}, world.frame
    monkeypatch.setattr(tool, "RemoteArm", lambda: arm)
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    path = tmp_path / "table.json"
    monkeypatch.setattr(tool, "table_path", lambda rig, real: path)

    def run(*args):
        monkeypatch.setattr("sys.argv", ["self_calibrate.py", *args])
        tool.main()
        return capsys.readouterr().out

    with pytest.raises(SystemExit, match="not calibrated yet"):
        run("--check")
    parts = {g: world.model.mesh_vert[world.model.mesh_vertadr[world.model.geom_dataid[g]]:][:world.model.mesh_vertnum[world.model.geom_dataid[g]]][::40] for g in range(world.model.ngeom)
             if world.model.geom_group[g] == 2 and world.model.body(world.model.geom_bodyid[g]).name in ("wrist", "gripper", "moving_jaw_so101_v1")}
    photo, low, eye, before = self_cal._photo, [], [], world.body_xy_yaw()

    def photographed(robot):
        d, hand = world.data, world.data.body("gripper")
        eye.append(min((hand.xpos * 1000 + np.array(points, float) @ hand.xmat.reshape(3, 3).T)[:, 2].min() for points, _ in HOLDER) - world.table_z)
        low.append(min(((v @ d.geom_xmat[g].reshape(3, 3).T)[:, 2] + d.geom_xpos[g][2]).min() for g, v in parts.items()) * 1000 - world.table_z)
        return photo(robot)

    monkeypatch.setattr(self_cal, "_photo", photographed)
    out = run()
    zero = np.array([0.8, 1.5, -3.0, -2.0, 1.5])
    off = landing(world, zero, Table.load(path))
    assert "passed, saved" in out and "touch" in out and off[:, 0].mean() < 2.0 and np.abs(off[:, 1]).max() < 2.5, (out, off)
    assert out.count("close to the desk photographed") >= 6 and 4 < min(low[1:]) < 25, (out, np.round(low))          # low[0]: folded
    assert min(eye[1:]) > 40, ("the wrist camera on the lower side of the leaning hand", np.round(eye))
    assert "Clear the desk" in out, "with the plate on the right and the cube on the left there is little room to go down"
    assert np.hypot(*np.subtract(world.body_xy_yaw()[:2], before[:2])) < 1.0, "the cube was pushed"
    assert "still right" in run("--check")
    by_sheet = Table.load(path)
    del by_sheet.report["self"]
    by_sheet.save(tmp_path / "sheet.json")
    monkeypatch.setattr(tool, "table_path", lambda rig, real: tmp_path / "sheet.json")
    assert "made with the sheet" in run("--check"), "no more certain than one photo allows"
    monkeypatch.setattr(tool, "table_path", lambda rig, real: path)

    knock(world, 40, -25, 5, 2)
    with pytest.raises(SystemExit, match="out of date"):
        run("--check")
    assert landing(world, zero, Table.load(path))[:, 0].mean() > 20
    before = Table.load(path)
    out = run()
    off = landing(world, zero, Table.load(path))
    assert "touches nothing" in out and off[:, 0].mean() < 2.0 and out.count("close to the desk photographed") >= 6, (out, off)
    assert Table.load(path).zero == before.zero and "still right" in run("--check")
    assert tool.joints_changed(before, {**NOMINAL_CALIBRATION, "elbow_flex": {**NOMINAL_CALIBRATION["elbow_flex"], "homing_offset": -1400}}) and not tool.joints_changed(before, NOMINAL_CALIBRATION)
    folder = sorted((tmp_path / "runs").glob("*_self_calibration"))[-1]
    assert (folder / "outline.jpg").exists() and len(tool.load(folder)[0]) >= 19, "the pictures are kept, to work it out again"
    world.close()


# ---- the authors' arm, 24 December 2026 ----
@pytest.fixture(scope="module")
def real():
    raw = json.loads((REAL / "shots.json").read_text())
    readings = np.array(raw["readings"])
    return Shots([cv2.imread(str(REAL / f"{i:02d}.jpg")) for i in range(len(readings))], readings[:, :5], readings[:, 5]), raw


def placed(table, raw, slips: bool = False) -> np.ndarray:
    """The arm put the cube down several times and the camera saw where it lay: how far apart are the two (mm)? slips: leave
    out what letting go shifts it by along the closing direction, always the same."""
    kin, cam, out, seen = Kinematics(outline.ANY_ANGLE, zero_deg=table.zero), table.camera, [], []
    for i, p in enumerate(raw["places"]):
        seen.append(cam.to_robot(cam.to_table([p["seen_px"]])[0]))
        o, r = kin.pose(p["joints_deg"])
        local = grasp_point(p["width_mm"])
        if i:                                   # where along the finger face the cube sat: from where it was seen lying before this grasp
            o2, r2 = kin.pose(p["pick_joints_deg"])
            local = local + [0.0, float((r2.T @ np.array([*(seen[i - 1] - o2[:2]), 0.0]))[1]), 0.0]
        off, jaw = seen[i] - (o + r @ local)[:2], r[:2, 0] / np.linalg.norm(r[:2, 0])
        out.append((off @ jaw, off @ [-jaw[1], jaw[0]] if i else 0.0))
    along, across = np.array(out).T
    return np.hypot(along - (np.median(along) if slips else 0.0), across)


def test_real_pictures(real, monkeypatch, tmp_path, capsys):
    """Ten pictures from a recording of another task; camera, lens and joints unknown. The 8 placements were not used;
    calibrated with the sheet and the cube (and fitted to these very placements) they are 2.7 mm off on average, 6.0 at most.
    Worked out with the command line tool from the kept pictures, as after a run."""
    folder = tmp_path / "run"
    shutil.copytree(REAL, folder)
    monkeypatch.setattr("sys.argv", ["self_calibrate.py", "--again", str(folder)])
    tool.main()
    off = placed(Table.load(folder / "table.json"), real[1])
    assert "was not changed" in capsys.readouterr().out and off.mean() < 3.5 and off.max() < 5.5, off
    assert (folder / "outline.jpg").exists(), "the picture the text tells the person to look at"


def test_pictures_the_tool_took_itself():
    """Thirteen of the 27 pictures of its first complete run on a real arm, 31 December 2026: folded, four poses in the air,
    eight close to the desk. Against 13 placements of a cube that it never saw. From the poses in the air alone, the run
    before, it was 3.1 mm off on average; calibrated by hand 2.5, 6.4 at most."""
    shots, touches, _ = tool.load(REAL / "arm")
    near = self_cal.work_out(shots, [], None, **quiet)
    result = self_cal.work_out(shots, touches, None, near=near.fit, **quiet)
    off = placed(result.table, json.loads((REAL / "arm" / "shots.json").read_text()), slips=True)
    assert not result.problem and off.mean() < 2.4 and off.max() < 5.5, (result.problem, np.round(off, 1))


def test_real_photo_tells_whether_the_camera_moved(real):
    shots, raw = real
    table = Table.load(REAL / "self_table.json")            # calibrated like the test above
    shift = lambda im, x, y: cv2.warpAffine(im, np.float32([[1, 0, x], [0, 1, y]]), shots.size, borderMode=cv2.BORDER_REPLICATE)
    for i in (0, 1, 2, 5):
        q, grip = shots.readings[i][:5], shots.readings[i][5]
        still, little, much = (moved(shift(shots.images[i], *by), q, grip, table) for by in ((0, 0), (10, -6), (-18, -75)))
        assert still["clear"] and not still["moved"], (i, still)
        assert little["moved"] and 5 < little["px"] < 18, (i, little)
        assert much["moved"] and 60 < much["px"] < 95, (i, much)          # as on 29 December, when the camera had been moved and the arm missed the cube twice


def test_a_stack_is_read_right(rig):
    """Both rings on the post, flat one below: a photo of 30 December that was read as "wrong order" on two evenings. Sheets
    lying flat had put the lens centre 31 px off, which matters only high above the desk; the arm is seen at all heights.
    (All 46 photos of that series: none right with the sheet's calibration, 39 with the arm's own.)"""
    parts = Parts.from_task(load_yaml("config/tasks/ring_stack.yaml"))
    image, hidden = cv2.imread(str(REAL / "stack.jpg")), [[0, -45], [430, -45], [430, 60], [0, 60]]
    sheet, own = (look_at_parts(Scene(image, Table.load(REAL / f"stack_{k}_table.json").camera, {**rig, "arm_shadow_mm": hidden}), parts) for k in ("sheet", "self"))
    assert tuple(own.on) == ("flat", "tall") and not own.note, own
    assert tuple(sheet.on) != ("flat", "tall"), "if this one is read right too, the test no longer shows anything"


def test_the_far_calibration_puts_right_what_this_one_leaves(rig, tmp_path):
    """On the real arm this calibration is some 3 mm off (24 and 31 December). The far one, made on top of it, must put that
    right everywhere and not take the near part for exact. Touches and placements recorded in simulation."""
    raw = json.loads((REAL / "far_after.json").read_text())
    (tmp_path / "table.json").write_text(json.dumps(raw["table"]))
    for shift in ((0.0, 0.0), (3.0, -2.0), (-3.0, 2.0)):
        table = Table.load(tmp_path / "table.json")
        table.camera.correction[:, 2] += shift
        said = far_cal.apply(table, limits(rig), raw["touches"], raw["places"])
        kin, local = Kinematics(outline.ANY_ANGLE, zero_deg=table.zero), grasp_point(0.0)
        off = [np.hypot(*(table.camera.to_robot(p["seen"]) - p["xy"] - (kin.point(p["joints"], local)[:2] - p["really"][:2]))) for p in raw["probes"]]
        assert np.mean(off) < 1.5 and max(off) < 2.5, (shift, said, np.round(off, 1))
