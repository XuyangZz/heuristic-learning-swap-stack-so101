"""Calibrate the wrist camera from pictures of the calibration sheet, taken at several arm poses ("hand-eye" calibration).

The sheet lies still on the desk. At each pose the joint readings say where the gripper is, so the corners seen from
there fix, all together: the lens, the camera's position and orientation on the gripper, and where the sheet lies.
tools/calibrate_wrist.py runs it. gso101/wrist.py and the tasks use the result.
"""
from __future__ import annotations

import itertools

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
STILL_S, STILL_DEG = 0.5, 0.2       # a picture counts only if no joint reading changed by more than this around it
SETTLE_S = 6.0                      # how long to wait for that at one pose
_GUESS_F = 768.0                    # focal length of a 1280 px wide webcam, only to start from


def record(robot, say=print) -> list[tuple]:
    """Hover above the sheet and photograph it with the wrist camera; the hand never goes below HEIGHTS.
    Returns a list of (gripper position, gripper rotation, board corners, pixels, picture, wrist turn in deg)."""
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
                    views.append((*view, turn))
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
    p, r = robot.kin.pose(np.median(readings, axis=0))
    return p, r, found[0], found[1], image


def _sheet(board, place, z: float) -> np.ndarray:
    """Board corners in arm coordinates, the sheet centre at (x, y), turned by yaw, lying at height z."""
    x, y, yaw = place
    flat = np.c_[board[:, :2] - MIDDLE, np.zeros(len(board))] @ _R_BASE_BOARD.T
    return flat @ np.array([[np.cos(yaw), np.sin(yaw), 0], [-np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]) + [x, y, z]


def _guess(views, z: float) -> tuple[np.ndarray, np.ndarray]:
    """A first guess of the mounting, needing no idea of how the camera is mounted: place the camera from each picture
    alone (assuming a usual lens and the sheet straight ahead), relative to the gripper, and average."""
    k = np.array([[_GUESS_F, 0, 640], [0, _GUESS_F, 360], [0, 0, 1.0]])
    x, y = PLACES["front"]
    m = _sheet_rotation(0.0)
    turns, spots = [], []
    for p, r, board, px, *_ in views:
        ok, rvec, tvec = cv2.solvePnP(np.c_[board[:, :2], np.zeros(len(board))], px, k, None)
        if not ok:
            continue
        rcb = cv2.Rodrigues(rvec)[0]
        centre = m @ (-rcb.T @ tvec.ravel() - [*MIDDLE, 0]) + [x, y, z]
        turns.append(rcb @ m.T @ r)                     # gripper to camera
        spots.append(r.T @ (centre - p))
    u, _, vt = np.linalg.svd(np.sum(turns, axis=0))
    return u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt, np.median(spots, axis=0)


def _sheet_rotation(yaw: float) -> np.ndarray:
    """Board directions to arm directions for a sheet turned by yaw."""
    return np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]) @ _R_BASE_BOARD


def fit(views, surface_z) -> tuple[dict, dict]:
    """Solve from the views of record(). surface_z(x, y) is the height of the desk. Returns (hand_eye, report)."""
    if len(views) < MIN_VIEWS:
        raise SkillError("unclear", f"only {len(views)} pictures showed the sheet, {MIN_VIEWS} are needed: is it straight ahead of the arm, "
                                    "lit well, and does the wrist camera look towards the fingertips?")
    z = float(surface_z(*PLACES["front"]))
    turn, at = _guess(views, z)
    x0 = np.r_[_GUESS_F / 100, 6.4, 3.6, 0.0, cv2.Rodrigues(turn)[0].ravel(), at / 10, np.divide(PLACES["front"], 100), 0.0, 0.0]

    def unpack(v):
        f, cx, cy, k1, k2 = v[0] * 100, v[1] * 100, v[2] * 100, v[3] * 0.1, v[13] * 0.1
        return f, np.array([cx, cy]), (k1, k2), cv2.Rodrigues(v[4:7])[0], v[7:10] * 10, (v[10] * 100, v[11] * 100, v[12])

    def misses(v):
        f, centre, (k1, k2), turn, at, place = unpack(v)
        out = []
        for p, r, board, px, *_ in views:
            q = ((_sheet(board, place, z) - p) @ r - at) @ turn.T
            u = q[:, :2] / np.maximum(q[:, 2:], 1.0)
            r2 = (u**2).sum(1, keepdims=True)
            out.append(u * (1 + k1 * r2 + k2 * r2**2) * f + centre - px)
        return out

    def residual(v):
        f, centre, (k1, k2), *_ = unpack(v)
        prior = [(centre[0] - 640) / 40, (centre[1] - 360) / 40, k1 / 0.1, k2 / 0.1]   # webcams: centre near the middle, mild distortion
        return np.r_[np.concatenate(misses(v)).ravel(), prior]

    v = least_squares(residual, x0, loss="soft_l1", f_scale=2.0, x_scale="jac").x
    f, centre, (k1, k2), turn, at, place = unpack(v)
    off = np.concatenate([np.linalg.norm(e, axis=1) for e in misses(v)])
    eye = {"focal_px": round(float(f), 1), "centre_px": [round(float(c), 1) for c in centre], "distortion": round(float(k1), 4),
           "distortion2": round(float(k2), 4), "at_mm": [round(float(a), 2) for a in at],
           "turn": [round(float(a), 4) for a in cv2.Rodrigues(turn)[0].ravel()]}
    report = {"views": len(views), "error_px": round(float(np.sqrt(np.mean(np.minimum(off, 10)**2))), 2),
              "median_px": round(float(np.median(off)), 2), "sheet_mm_deg": [round(float(place[0]), 1), round(float(place[1]), 1), round(float(np.degrees(place[2])), 1)]}
    return eye, report
