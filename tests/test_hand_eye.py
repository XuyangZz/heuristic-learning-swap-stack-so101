"""The wrist camera calibration. In simulation: mount the camera differently, let the arm photograph the sheet, and recover
a camera that sees the fingers where the true one does. And two runs recorded on the real arm."""
import json

import cv2
import numpy as np
import pytest

import tools.calibrate_wrist as tool
from gso101 import hand_eye
from gso101.camera_cal import MIDDLE, PLACES
from gso101.config import NOMINAL_CALIBRATION, ROOT
from gso101.kinematics import PAN_AXIS_X
from gso101.skills import SkillError
from gso101.table import Table
from gso101.wrist import FACE_MM, FINGERS_MM, WristCam
from sim.rehearse import lay

# the second lens is that of the authors' webcam: one distortion number cannot describe it
LENSES = [dict(focal_px=690.0, distortion=0.02), dict(focal_px=737.0, distortion=0.15, distortion2=-0.12)]


def turned(axis, deg):
    return cv2.Rodrigues(np.radians(deg) * np.asarray(axis, float))[0]


def as_real(views, lean, play, size, z):
    """The same with a real arm and a real printer: the arm's plane leans sideways by lean degrees, which the joints do not show; each
    pose is off a little (play 1: about 2 mm and 0.6 degrees); the sheet measures these parts of its true size (long side, short side)."""
    rng, out = np.random.default_rng(0), []
    for p, r, board, *rest in views:
        b, ground = np.arctan2(p[1], p[0] - PAN_AXIS_X), np.array([p[0], p[1], z])
        back = turned([np.cos(b), np.sin(b), 0], -lean)
        out.append((ground + back @ (p - ground) + rng.normal(0, 1.2 * play, 3), back @ r @ turned(rng.normal(0, 0.35 * play, 3), 1.0),
                    np.c_[(board[:, :2] - MIDDLE) / size + MIDDLE, board[:, 2]], *rest))
    return out


@pytest.mark.parametrize("lens", LENSES, ids=["mild", "webcam"])
def test_a_differently_mounted_camera_is_found(bench, lens):
    world, robot = bench
    true = dict(world._wrist)
    turn = cv2.Rodrigues(np.radians([8.0, -6.0, 12.0]))[0] @ cv2.Rodrigues(np.array(true["turn"], float))[0]
    true.update(lens, centre_px=[650.0, 372.0], turn=cv2.Rodrigues(turn)[0].ravel().tolist(),
                at_mm=(np.array(true["at_mm"]) + [6.0, -8.0, 4.0]).tolist())
    world._wrist = true
    world._map.pop("wrist", None)                       # its undistortion map is made from these on first use
    place = np.add(PLACES["front"], (8.0, -6.0))
    seen = hand_eye.from_above(lay(world, place, turn_deg=4.0), robot.table.camera)
    assert np.hypot(*np.subtract(seen[:2], place)) < 4.0 and abs(seen[2] - 4.0) < 1.5, seen

    robot.start()
    views = hand_eye.record(robot, say=lambda text: None)
    # only different heights and leans tell the focal length from the distance: they must really have been taken
    high, lean = zip(*((p[2], np.degrees(np.arcsin(-(r[:2, 2] @ [np.cos(b), np.sin(b)])))) for p, r, *_ in views for b in [np.arctan2(p[1], p[0] - PAN_AXIS_X)]))
    assert np.ptp(high) > 35 and np.ptp(lean) > 15, (np.round(high), np.round(lean))

    z = float(robot.env.surface.z(*PLACES["front"]))
    for lean, play, size in ((0.0, 0.0, (1.0, 1.0)), (2.0, 1.0, (0.964, 0.977)), (-3.0, 1.0, (1.01, 0.99))):
        eye, report = hand_eye.fit(as_real(views, lean, play, size, z), lambda x, y: z)
        # whatever the joints and the printer do, the lens comes from the pictures
        assert report["error_px"] < 0.5 and abs(eye["focal_px"] / lens["focal_px"] - 1) < 0.005, (eye, report)
        assert np.abs(np.divide(report["sheet_percent"], 100) - size).max() < 0.012, report
        assert abs(report["arm_leans_deg"] - abs(lean)) < 0.7 and not hand_eye.doubts(report, seen), report
        # what the tasks use: where points at the fingers land in the picture (10 px there is about 1 mm)
        near = np.vstack([np.reshape(FINGERS_MM, (-1, 3)), FACE_MM])
        off = np.linalg.norm(WristCam(eye).project(near) - WristCam(true).project(near), axis=1)
        assert off.mean() < 12.0, f"leaning {lean}: off by {off.mean():.1f} px at the fingers"


def recorded(run):
    """The views of a real run on 2026-12-31 and where the overhead camera saw the sheet meanwhile; the arm had calibrated that one with its
    own outline, and by it the sheet measured 96.3 x 97.8 % of its true size. (Against the edges of the A4 paper it is printed at 99 x 100 %: the
    arm's own millimetres are that much too long.) The solver of that day found focal lengths of 672 and 713 px, and put the sheet 11 and 12 mm
    from there."""
    d, blank = np.load(ROOT / f"tests/data/wrist_sheet_{run}.npz"), np.zeros((720, 1280, 3), np.uint8)
    ends = np.cumsum(d["corners"])[:-1]
    views = [(p, r, np.c_[b, np.zeros(len(b))].astype(float), px.astype(float), blank, float(t))
             for p, r, b, px, t in zip(d["hand_mm"], d["hand_turn"], np.split(d["sheet_mm"], ends), np.split(d["px"], ends), d["wrist_deg"])]
    return views, tuple(d["seen_from_above"])


DESK = lambda x, y: -0.45           # height of the desk in the real arm's coordinates that day


def test_the_real_camera():
    views, seen = recorded("1512")
    eye, report = hand_eye.fit(views, DESK)
    assert report["error_px"] < 0.9 and 15 < report["left_out"] < 50 and report["joints_off_mm"] < 2.5, report
    assert np.abs(np.subtract(report["sheet_percent"], (96.3, 97.8))).max() < 0.7, report
    assert np.hypot(*np.subtract(report["sheet_mm_deg"], seen)[:2]) < 2.0 and not hand_eye.doubts(report, seen), report
    # found without the sheet and the joints, from the outline of the two fingers in the same pictures
    assert np.abs(np.subtract(eye["at_mm"], (0.0, 68.5, -15.6))).max() < 4.0 and np.abs(np.subtract(eye["turn"], (-2.668, -0.012, -0.066))).max() < 0.03, eye


def test_pictures_from_one_height_are_refused():
    """Before 2026-12-31 15:00 the arm took all pictures upright from one height; they fit any focal length from 700 to 1000 px."""
    with pytest.raises(SkillError, match="same angle"):
        hand_eye.fit(recorded("1455")[0], DESK)


@pytest.mark.parametrize("spoil, word", [
    (lambda i, n, p, r: (p - [20.0 * (i > n / 2), 0, 0], r), "disagree"),                    # the sheet was pushed away half way
    (lambda i, n, p, r: (p, r @ turned([1, 0, 0], 4.0 * (i > n / 2))), "disagree"),          # the camera was knocked half way
    (lambda i, n, p, r: (p + [8.0, 6.0, 0], r), "overhead camera"),                          # the arm is not where its calibration says
], ids=["sheet_moved", "camera_knocked", "arm_off"])
def test_a_spoiled_run_is_not_believed(spoil, word):
    views, seen = recorded("1512")
    _, report = hand_eye.fit([(*spoil(i, len(views), p, r), *rest) for i, (p, r, *rest) in enumerate(views)], DESK)
    assert word in hand_eye.doubts(report, seen), report


@pytest.fixture
def desk_tool(bench, rig, tmp_path, monkeypatch):
    """tools/calibrate_wrist.py on the simulated desk, as if it were the real one, over two spots only. Returns (run, table file, result file)."""
    world, robot = bench
    lay(world, PLACES["front"])
    path, out = tmp_path / "table.json", tmp_path / "wrist_camera.json"
    table = Table.load(ROOT / "tests/data/sim_table.json")
    table.wrist, table.report["correction"] = {"at_mm": [0.0, 70.0, -20.0], "turn": [-2.6, 0.0, 0.0]}, {}
    table.save(path)
    robot.arm.info = lambda: {"real": True, "motion": True}
    for name, value in {"load_rig": lambda: {**rig, "files": {"runs": str(tmp_path / "runs")}}, "RemoteArm": lambda: robot.arm, "table_path": lambda *_: path,
                        "setting": lambda *_: None, "load_calibration": lambda *_: NOMINAL_CALIBRATION, "WRIST_CAMERA": out}.items():
        monkeypatch.setattr(tool, name, value)
    monkeypatch.setattr(hand_eye, "SPOTS", hand_eye.SPOTS[1:3])
    monkeypatch.setattr("builtins.input", lambda *_: "")

    def run(*words):
        monkeypatch.setattr("sys.argv", ["calibrate_wrist.py", *map(str, words)])
        tool.main()
    return run, path, out


def test_the_tool_from_pictures_to_saved_file(bench, desk_tool, tmp_path, monkeypatch, capsys):
    """It photographs, solves, compares with the overhead camera and saves; the old desk correction goes, with a copy kept. Then once more from the
    kept pictures without the arm: the same, unless the joints were calibrated differently since, for then the pictures are judged by that."""
    (world, _), (run, path, out) = bench, desk_tool
    run()
    said, saved = capsys.readouterr().out, json.loads(out.read_text())
    assert "saved to" in said and "from where the overhead camera sees it" in said and "measured with the arm, the sheet is" in said, said
    near = np.reshape(FINGERS_MM, (-1, 3))
    assert np.linalg.norm(WristCam(saved["hand_eye"]).project(near) - WristCam(world._wrist).project(near), axis=1).mean() < 15.0, saved
    assert Table.load(path).wrist == {} and len(list(tmp_path.glob("table.*_before_wrist.json"))) == 1
    (folder,) = (tmp_path / "runs").iterdir()
    assert {"fingers.jpg", "views.json", "result.json", "view_00.jpg", "top.jpg"} <= {f.name for f in folder.iterdir()}

    monkeypatch.setattr(tool, "RemoteArm", lambda: pytest.fail("the arm is not needed"))
    out.unlink()
    run("--again", folder)
    assert json.loads(out.read_text())["hand_eye"] == saved["hand_eye"] and (folder / "result_again.json").exists()
    out.unlink()
    table = Table.load(path)
    table.zero[0] += 3.0
    table.save(path)
    with pytest.raises(SystemExit, match="overhead camera sees it"):
        run("--again", folder)
    assert not out.exists()
    with pytest.raises(SystemExit, match="no pictures"):
        run("--again", tmp_path)
    (folder / "top.jpg").unlink()
    with pytest.raises(SystemExit, match="kept no picture from the overhead camera"):
        run("--again", folder)


def test_the_tool_does_not_move_before_the_overhead_camera_sees_the_sheet(bench, desk_tool, monkeypatch):
    bench[0].boards = []
    monkeypatch.setattr(hand_eye, "record", lambda *_: pytest.fail("the arm moved"))
    with pytest.raises(SystemExit, match="does not see the sheet"):
        desk_tool[0]()
