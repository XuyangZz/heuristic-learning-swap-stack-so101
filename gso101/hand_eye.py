"""Calibrate the wrist camera from pictures of the calibration sheet, taken at several arm poses ("hand-eye" calibration).

The sheet lies still on the desk. The pictures alone give the lens, and where over the sheet the camera was each time.
The joint readings say where the hand was; comparing the two gives the camera's place on the hand. The pictures are right
to a pixel, the joints only to a degree or two: so the lens comes first and is not touched again.
tools/calibrate_wrist.py runs it. gso101/wrist.py and the tasks use the result.
"""
from __future__ import annotations

import itertools
import json

import cv2
import numpy as np
from scipy.optimize import least_squares

from .camera_cal import MIDDLE, PLACES
from .kinematics import PAN_AXIS_X, Unreachable, grasp_point
from .safety import SafetyError
from .skills import SkillError
from .table import _R_BASE_BOARD, detect_board

# where the hand hovers (arm coordinates, mm), how high (fingertips above the desk), how far the wrist is turned (deg), and
# how far the fingertips are tilted outwards (deg). The tilted pictures are what tell focal length and camera distance apart.
SPOTS = ((230.0, 0.0), (265.0, 55.0), (265.0, -55.0), (200.0, 45.0), (200.0, -45.0))
HEIGHTS = (70.0, 120.0)
TURNS = (0.0, 45.0, -45.0)
LEANS = (0.0, 22.0, -22.0)
MIN_VIEWS, MIN_CORNERS = 8, 12      # a calibration needs this many views, each with this many corners of the sheet
MIN_ASKEW = 12.0                    # and the most and the least slanted view of the sheet this many degrees apart, or the focal length cannot be told from the distance
FULL = 36                           # corners of the sheet the overhead camera must see (of 54)
STILL_S, STILL_DEG = 0.5, 0.2       # a picture counts only if no joint reading changed by more than this around it
SETTLE_S = 6.0                      # how long to wait for that at one pose
GOOD_PX, GOOD_MM, GOOD_DEG = 2.0, 5.0, 1.2      # a good calibration is well below these; real arm 2026-12-31: 0.8 px, 1.7 mm, 0.5 deg
_GUESS_F = 0.6                      # focal length of a webcam, in picture widths, only to start from
_FAR_OFF = 3.0                      # a corner this many times as far off as usual was not seen right
_JOINTS = np.array([2.5] * 3 + [0.6] * 3)       # how far the joints are usually from the pictures: mm, and degrees
_SLANT = np.radians(3.0)            # how far the arm may lean sideways
_SIZE = 0.05                        # how far from its true size the sheet may measure in the arm's millimetres (print and arm together)


def record(robot, say=print) -> list[tuple]:
    """Hover above the sheet and photograph it with the wrist camera; the hand never goes below HEIGHTS.
    Returns a list of (gripper position, gripper rotation, board corners, pixels, picture, wrist turn in deg, joint readings)."""
    robot.arm.grip(robot.gripper.pct(40.0))
    robot.ready()
    local, views = grasp_point(40.0), []
    for spot in SPOTS:
        bearing = float(np.degrees(np.arctan2(spot[1], spot[0] - PAN_AXIS_X)))
        for height in HEIGHTS:
            for turn, lean in itertools.product(TURNS, LEANS):
                try:
                    q = robot._solve(spot, height, local, bearing + turn, seed_deg=(-bearing, 15, 45, 60, turn), near=True, max_tilt_deg=6.0, lean_deg=lean)
                    _reach(robot, q, local)
                except (Unreachable, SafetyError, SkillError):
                    continue
                view = _look(robot, say)
                if view is not None:
                    views.append((*view[:5], turn, view[5]))
        say(f"  {len(views)} useful views so far")
    robot.ready()
    return views


def _reach(robot, q, local) -> None:
    """To exactly this posture: straight there if the way is free, else over the travel height. (Until 2026-12-31 it stopped above the spot, upright and always at the same height. The heights and leans
    asked for were never taken, and one and the same lens came out with a focal length of 749 one day and 672 another.)"""
    try:
        robot._go([q], tol=2.5)
    except SafetyError:
        robot._go([*robot._hover_path(q, local), q], tol=2.5)


def _look(robot, say=print):
    """A picture taken with the arm at rest, with where the gripper was. None if the arm will not rest or the sheet is
    hardly in the picture. Just after arriving the arm still creeps, so the readings around the picture must agree."""
    since = robot.arm.now()
    while True:
        robot.arm.idle(STILL_S)
        image, stamp = robot.arm.frame("wrist")
        robot.arm.idle(0.05)
        readings = robot.arm.trail(stamp - STILL_S)[:, 1:]
        if len(readings) and np.ptp(readings, axis=0).max() <= STILL_DEG:
            break
        if robot.arm.now() - since > SETTLE_S:
            say("  the arm kept moving at this pose, left out")
            return None
    found = detect_board(image)
    if found is None or len(found[0]) < MIN_CORNERS:
        return None
    q = np.median(readings, axis=0)
    return *robot.kin.pose(q), *found, image, q


def keep(folder, views, top) -> None:
    """Write down what was seen, so that it can be solved again without moving the arm. top: the overhead camera's picture of the sheet."""
    for i, view in enumerate(views):
        cv2.imwrite(str(folder / f"view_{i:02d}.jpg"), view[4])
    cv2.imwrite(str(folder / "top.jpg"), top)
    rows = [{"at_mm": p.tolist(), "rotation": r.tolist(), "board_mm": board.tolist(), "px": px.tolist(), "turn_deg": turn, "joints_deg": q.tolist()}
            for p, r, board, px, _, turn, q in views]
    (folder / "views.json").write_text(json.dumps(rows), encoding="utf-8")


def kept(folder, kin) -> tuple[list[tuple], np.ndarray | None]:
    """The views and the overhead picture of an earlier run. Where the hand was is worked out anew from the joint readings, by the arm's
    calibration of today; runs before 2026-12-31 18:00 kept no readings, they say only where it was by the calibration of then."""
    views = []
    for i, v in enumerate(json.loads((folder / "views.json").read_text(encoding="utf-8"))):
        p, r = kin.pose(v["joints_deg"]) if "joints_deg" in v else (np.array(v["at_mm"]), np.array(v["rotation"]))
        views.append((p, r, np.array(v["board_mm"]), np.array(v["px"]), cv2.imread(str(folder / f"view_{i:02d}.jpg")), v.get("turn_deg", 0.0), v.get("joints_deg")))
    top = folder / "top.jpg"
    return views, cv2.imread(str(top)) if top.exists() else None


def _sheet_rotation(yaw: float) -> np.ndarray:
    """Sheet directions to arm directions, for a sheet lying turned by yaw."""
    return np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]) @ _R_BASE_BOARD


def from_above(image, camera) -> tuple[float, float, float] | None:
    """Where the sheet lies by the overhead camera (a table.TableCamera): its middle in arm coordinates (mm) and how far it is turned (deg). None if it is not in full view."""
    found = detect_board(image)
    if found is None or len(found[0]) < FULL:
        return None
    flat, at = (found[0][:, :2] - MIDDLE) @ _R_BASE_BOARD[:2, :2].T, camera.to_robot(camera.to_table(found[1]))
    (x, y), (u, v) = (flat - flat.mean(0)).T, (at - at.mean(0)).T
    yaw = np.arctan2(x @ v - y @ u, x @ u + y @ v)
    middle = at.mean(0) - [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]] @ flat.mean(0)
    return float(middle[0]), float(middle[1]), float(np.degrees(yaw))


def _lens(views) -> tuple[np.ndarray, np.ndarray, float, list, float, int]:
    """From the pictures alone: the camera matrix, two distortion numbers, the sheet's shape (how much longer its short side is
    than it should be, against the long one), per view (sheet-to-camera rotation, the camera's place seen from the middle of
    the sheet), the error (px) and how many corners were left out.

    The shape, because printers stretch: the authors' sheet came out 1 % longer one way than the other. Taken for exact, it
    looks as if the camera's pixels were taller than wide, and the focal length comes out 4 % short.
    Left out, because a corner half hidden by a finger is found on the edge of the finger instead, up to 16 px off (28 of 1596)."""
    h, w = views[0][4].shape[:2]
    corners, seen = [board[:, :2] - MIDDLE for _, _, board, *_ in views], [np.asarray(px, np.float32) for _, _, _, px, *_ in views]
    flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_ASPECT_RATIO
    k = np.array([[_GUESS_F * w, 0, w / 2], [0, _GUESS_F * w, h / 2], [0, 0, 1.0]])

    def solve(shape):
        sheet = [np.c_[c * [1.0, shape], np.zeros(len(c))].astype(np.float32) for c in corners]
        _, lens, dist, turns, moves = cv2.calibrateCamera(sheet, seen, (w, h), k.copy(), None, flags=flags)
        off = [np.linalg.norm(cv2.projectPoints(s, a, t, lens, dist)[0][:, 0] - u, axis=1) for s, u, a, t in zip(sheet, seen, turns, moves)]
        return lens, dist, turns, moves, off

    shape, first, step = 1.0, sum(map(len, seen)), 0.01
    for _ in range(5):
        errors = [np.mean(np.concatenate(solve(shape + d)[-1])**2) for d in (-step, 0.0, step)]
        bend, slope, _ = np.polyfit((-step, 0.0, step), errors, 2)                 # the error is a parabola in the shape: go to its lowest point
        shape -= float(np.clip(slope / (2 * max(bend, 1e-6)), -0.03, 0.03))
        lens, dist, turns, moves, off = solve(shape)
        limit = max(1.0, _FAR_OFF * 1.48 * float(np.median(np.concatenate(off))))
        good = [d < limit for d in off]
        if all(g.all() for g in good) or any(g.sum() < MIN_CORNERS // 2 for g in good):
            break
        corners, seen = [c[g] for c, g in zip(corners, good)], [u[g] for u, g in zip(seen, good)]
    turns = [cv2.Rodrigues(a)[0] for a in turns]
    return lens, dist.ravel()[:2], float(shape), [(r, -r.T @ t.ravel()) for r, t in zip(turns, moves)], float(np.sqrt(np.mean(np.concatenate(off)**2))), first - sum(map(len, seen))


def _mount(views, places, z: float) -> tuple[np.ndarray, np.ndarray]:
    """The camera on the hand that agrees best with both: where the joints put the hand, and where the pictures put the camera.
    Returns (v, disagreement per view: 3 x mm, 3 x deg), v = camera turn (3) and place (3) on the hand, the sheet's place x, y
    (mm) and turn (rad), its slant (2, rad) and its size (1 = its true size).

    The slant belongs to the arm, not to the sheet: the arm's own plane leans sideways by about 2 degrees (real arm), which no
    joint reading shows, and the higher the hand, the farther it is off. Seen from such an arm a level sheet lies aslant.
    The size is in the arm's own millimetres, in which the tasks work as well, and those need not be true: the authors' sheet is printed
    at 99 x 100 % (by the edges of its A4 paper), but near the base the arm finds it 96 x 98 %: it moves 99 mm where its joints say 96.
    With the sheet held to its true size, rings on the desk were seen 5.8 mm from where the hand had just put them, instead of 4.8."""
    p, r = np.array([v[0] for v in views]), np.array([v[1] for v in views])
    to_camera, eye = (np.array(a) for a in zip(*places))

    def apart(v):
        turn, lie = cv2.Rodrigues(v[:3])[0], cv2.Rodrigues(np.r_[v[9:11], 0.0])[0] @ _sheet_rotation(v[8])
        off = p + r @ v[3:6] - v[11] * eye @ lie.T - [v[6], v[7], z]
        return np.c_[off, [np.degrees(cv2.Rodrigues(turn @ a.T @ lie @ b.T)[0].ravel()) for a, b in zip(r, to_camera)]]

    lie, middle = _sheet_rotation(0.0), np.array([*PLACES["front"], z])           # to start from: the sheet straight ahead, and the average over the views
    u, _, vt = np.linalg.svd(np.einsum("nij,jk,nkl->il", to_camera, lie.T, r))
    turn = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    at = np.median(np.einsum("nji,nj->ni", r, eye @ lie.T + middle - p), axis=0)
    start = np.r_[cv2.Rodrigues(turn)[0].ravel(), at, middle[:2], np.zeros(3), 1.0]
    v = least_squares(lambda v: np.r_[(apart(v) / _JOINTS).ravel(), v[9:11] / _SLANT, (v[11] - 1.0) / _SIZE], start, loss="soft_l1",
                      x_scale=np.r_[[0.01] * 3, [1.0] * 5, [0.01] * 4]).x
    return v, apart(v)


def fit(views, surface_z) -> tuple[dict, dict]:
    """Solve from the views of record(). surface_z(x, y) is the height of the desk. Returns (hand_eye, report).

    Until 2026-12-31 everything was solved at once, believing the joints, and their errors went into the camera:
    on the real arm the same camera came out with focal lengths of 749, 672 and 713 px, up to 18 mm apart on the hand, and the
    sheet 11 to 12 mm from where the overhead camera saw it. From the same pictures the sheet is now within 1 mm of it, and the
    camera within 3 mm of where the outline of the fingers in the picture puts it."""
    if len(views) < MIN_VIEWS:
        raise SkillError("unclear", f"only {len(views)} pictures showed the sheet, {MIN_VIEWS} are needed: is it straight ahead of the arm, "
                                    "lit well, and does the wrist camera look towards the fingertips?")
    k, (k1, k2), shape, places, error, left_out = _lens(views)
    askew = [float(np.degrees(np.arccos(min(1.0, abs(turn[2, 2]))))) for turn, _ in places]
    if np.ptp(askew) < MIN_ASKEW:
        raise SkillError("unclear", f"all pictures show the sheet from much the same angle ({min(askew):.0f} to {max(askew):.0f} deg askew), which does not tell "
                                    "the focal length from the distance: clear the space around the sheet, so that the hand can lean and go higher")
    v, apart = _mount(views, places, float(surface_z(*PLACES["front"])))
    eye = {"focal_px": round(float(k[0, 0]), 1), "centre_px": [round(float(c), 1) for c in k[:2, 2]], "distortion": round(float(k1), 4), "distortion2": round(float(k2), 4),
           "at_mm": [round(float(a), 2) for a in v[3:6]], "turn": [round(float(a), 4) for a in v[:3]]}
    mm, deg = (float(np.median(np.linalg.norm(a, axis=1))) for a in (apart[:, :3], apart[:, 3:]))
    report = {"views": len(views), "error_px": round(error, 2), "left_out": left_out, "joints_off_mm": round(mm, 1), "joints_off_deg": round(deg, 2),
              "arm_leans_deg": round(float(np.degrees(np.hypot(*v[9:11]))), 1), "sheet_percent": [round(100 * float(v[11]), 1), round(100 * float(v[11]) * shape, 1)],
              "sheet_mm_deg": [round(float(v[6]), 1), round(float(v[7]), 1), round(float(np.degrees(v[8])), 1)]}
    return eye, report


def doubts(report, seen) -> str:
    """Why not to believe this result, and what to do; empty if it is good. seen: where the overhead camera saw the sheet (from_above)."""
    if report["error_px"] > GOOD_PX:
        return f"the corners do not fit a flat sheet: they are {report['error_px']} px off, {GOOD_PX:g} is the limit. Press the sheet flat, see that the picture is sharp, and run this again"
    if report["joints_off_mm"] > GOOD_MM or report["joints_off_deg"] > GOOD_DEG:
        return (f"the joints and the pictures disagree by {report['joints_off_mm']} mm and {report['joints_off_deg']} deg, {GOOD_MM:g} mm and {GOOD_DEG:g} deg is the limit. "
                "Did the sheet, the camera or the base move? If not, calibrate the arm again first")
    miss = np.hypot(*np.subtract(report["sheet_mm_deg"], seen)[:2])
    if miss > GOOD_MM:
        return f"the wrist camera puts the sheet {miss:.0f} mm from where the overhead camera sees it, {GOOD_MM:g} mm is the limit. Calibrate the overhead camera and the arm again first"
    return ""
