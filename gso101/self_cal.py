"""The arm calibrates the overhead camera by itself: no sheet, no cube, nobody's hands.

It poses in the air a dozen times while the overhead camera watches; gso101/outline.py works out from the pictures where
the camera is and how far off the joints are. Then the closed fingers touch the bare desk lightly in a few places, which
gives its height. tools/self_calibrate.py runs it.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime

import cv2
import numpy as np

from .arm_cal import _touch_round
from .camera_cal import rough_camera
from .kinematics import PAN_AXIS_X, Kinematics, Unreachable, grasp_point
from .outline import ANY_ANGLE, FITS, GRID, MIDDLE, ROUNDS, TIP, TOUCH_MM, ArmShape, Fit, Guess, Shots, halves, looking_down, refine, solve
from .safety import SafetyError
from .skills import READY_DEG, Robot, SkillError
from .table import CalibrationError, Table


# ---- the motion ----
# (distance from the pan axis mm, bearing deg, fingertips above the desk mm, fingertips tilted outwards deg, wrist turned deg).
# Chosen by computation: out of 300 poses, those whose outline tells most about where the fingers will end up. A leaning
# hand shows its length, a turned one its width; near, far, left and right are all needed.
POSES = ((230, 50, 90, 45, -45), (190, 50, 90, 0, -45), (190, 25, 90, 0, 0), (230, 25, 90, 25, 45), (230, 25, 90, 45, 45),
         (230, 0, 120, 25, -45), (230, 0, 90, 45, 45), (230, -25, 120, 25, -45), (190, -25, 90, 0, -45), (230, -25, 90, 45, -45),
         (230, -50, 90, 45, -45), (190, -50, 90, 0, 0))
OPEN_MM = 30.0                              # finger gap in the air: an open hand has more outline
FLOOR_MM = 55.0                             # between the poses the model keeps the fingertips this far above the desk. The joints may be a few degrees off
                                            # before they are calibrated, which takes away up to half of it
ENOUGH = 8                                  # this many pictures are needed
STILL_S, STILL_DEG, SETTLE_S = 0.5, 0.2, 6.0            # a picture counts only if the readings around it agree; how long to wait for that


def record(robot, poses=POSES, say=print) -> Shots:
    """Photograph the arm folded, then in every pose, high above the desk. Ends folded again."""
    views = [_photo(robot)]                                                   # folded, as it stands: a picture for free
    robot.start()
    robot.arm.grip(robot.gripper.pct(OPEN_MM))
    robot.ready()
    local = grasp_point(OPEN_MM)
    for k, (radius, bearing, height, lean, turn) in enumerate(poses, 1):
        b = np.radians(bearing)
        try:
            q = robot._solve((PAN_AXIS_X + radius * np.cos(b), radius * np.sin(b)), height, local, bearing + turn, seed_deg=(-bearing, -20, 40, 50, turn), lean_deg=lean, max_tilt_deg=6.0)
            robot._go([q], 0.8, tip_min=min(FLOOR_MM, robot.env.heights(robot._ref()[:5], robot._gap())[1]), tol=2.5)
        except (Unreachable, SafetyError) as exc:
            say(f"  pose {k} of {len(poses)} left out: {exc}")
            continue
        view = _photo(robot)
        if view is None:
            say(f"  pose {k} of {len(poses)} left out: the arm did not come to rest")
            continue
        views.append(view)
        say(f"  pose {k} of {len(poses)} photographed")
    robot.rest()
    views = [v for v in views if v is not None]
    if len(views) < ENOUGH:
        raise SkillError("unclear", f"only {len(views)} pictures, {ENOUGH} are needed")
    images, joints, grips = zip(*views)
    return Shots(images, joints, grips)


def _photo(robot):
    """(picture, joint readings, gripper angle in the model) with the arm standing still, or None if it will not."""
    since = robot.arm.now()
    while True:
        robot.arm.idle(STILL_S)
        image, stamp = robot.arm.frame("top")
        robot.arm.idle(0.05)
        readings = robot.arm.trail(stamp - STILL_S)[:, 1:]
        if len(readings) and np.ptp(readings, axis=0).max() <= STILL_DEG:
            return image, np.median(readings, axis=0), robot.gripper.model_deg(robot.arm.state()["measured"][5])
        if robot.arm.now() - since > SETTLE_S:
            return None


# ---- where to touch the desk ----
SPOTS = tuple((r, b) for r in (145, 165, 185, 205) for b in range(-40, 41, 8))            # mm from the pan axis, bearing in deg. Farther out light touches are often not felt
ROOM_MM = 45.0                              # nothing may stand nearer than this to where the closed fingers come down
WANTED, SPARE = 6, 6                        # so many good touches are enough; so many more places are tried if some are not felt


def free_spots(shots: Shots, guess: Guess) -> list[tuple[int, int]]:
    """Places on the bare desk to touch: (mm from the pan axis, bearing in deg). The first WANTED lie far apart and are
    sorted from one side to the other; then come the spare ones."""
    camera, free = guess.camera(shots.size), []
    away = cv2.distanceTransform((~shots.things).astype(np.uint8), cv2.DIST_L2, 5)             # px to the nearest thing
    w, h = shots.size
    for r, b in SPOTS:
        xy = np.array([PAN_AXIS_X + r * np.cos(np.radians(b)), r * np.sin(np.radians(b))])
        u, v = camera.project([[*xy, 0.0]])[0]
        edge = min(u, v, w - u, h - v)
        if edge > 0 and min(away[int(v), int(u)], edge) * camera.mm_per_px(*xy) > ROOM_MM:
            free.append((xy, (r, b)))
    if not free:
        return []
    picked = [min(free, key=lambda s: np.hypot(*(s[0] - [PAN_AXIS_X + 165.0, 0.0])))]
    while len(picked) < min(WANTED + SPARE, len(free)):
        picked.append(max(free, key=lambda s: min(np.hypot(*(s[0] - p[0])) for p in picked)))
    spots = [s for _, s in picked]
    return sorted(spots[:WANTED], key=lambda s: s[1]) + spots[WANTED:]


def touch(robot, spots, say=print) -> list:
    """Touch the desk lightly at one spot after the other until WANTED of them were felt. Returns the joint readings."""
    out, deepest = [], -25.0
    for r, b in spots:
        for q in _touch_round(robot, [(r, b, 0)], say, deepest):
            out.append(q)
            tip = robot.kin.tip(np.array(q))
            deepest = float(np.clip(tip[2] - robot.env.surface.z(tip[0], tip[1]) - 15.0, -30.0, -10.0))     # now it is roughly known where the desk is
        if len(out) >= WANTED:
            break
    return out


# ---- the whole procedure ----
WEBCAM = (0.56, 1.0, 0.5, 0.5, 0.0, 0.0)    # what is assumed of the lens: focal length, pixel height/width, middle, no distortion; as shares of the picture's size
PASS = {"error_px": 2.5, "mean_mm": 3.0, "max_mm": 6.0, "touches": 4, "touch_mm": 2.0}
SHOWS = 0.004                               # share of the picture the arm covers at least, in most of the pictures
HELD_DEG = 0.02                             # when only the camera is looked for, the joint zeros stay as they are
STALE_DEG = 3.0                             # but if the pictures would rather have one this far elsewhere, a person should know. No more than that: without
                                            # touches the pictures alone are not sure of the joints (up to 2.4 deg on the authors' arm, all being well)


@dataclass
class Result:
    table: Table
    fit: Fit
    shots: Shots
    touches: list
    report: dict
    problem: str = ""                       # why it must not be saved; empty if it is good
    note: str = ""                          # what a person should know although it is good


def calibrate(arm, rig: dict, limits_deg, table: Table | None, say=print, seen=lambda shots, touches: None) -> Result:
    """The arm moves. table: the calibration so far; if there is one, only the camera is looked for (nothing is touched),
    else everything is measured. seen(shots, touches) is called as soon as there is something worth keeping."""
    first = table or Table(rough_camera(rig), rig["arm"].get("zero_guess_deg", (0.0,) * 5))
    say("the arm poses in the air, the overhead camera watches")
    shots = record(Robot(arm, rig, limits_deg, first), say=say)
    seen(shots, [])
    say("working out where the camera is, about half a minute; the arm rests")
    result = work_out(shots, [], table, say)
    if table is None and not result.problem:
        spots = free_spots(shots, result.fit.guess)
        if len(spots) < PASS["touches"]:
            raise SkillError("crowded", f"only {len(spots)} free places to touch the desk. Clear the desk in front of the arm and start again")
        say("the closed fingers touch the bare desk lightly in a few places")
        robot = Robot(arm, rig, limits_deg, result.table)
        robot._go(robot.ready_pose(), tol=READY_DEG)
        touches = touch(robot, spots, say)
        Robot(arm, rig, limits_deg, first).rest()                             # folds up as it did after the pictures
        seen(shots, touches)
        result = work_out(shots, touches, table, say, result.fit)
    return result


def work_out(shots: Shots, touches, table: Table | None, say=print, near: Fit | None = None) -> Result:
    """The computing part, also for pictures taken earlier. near: the answer without touches, to go on from."""
    w, h = shots.size
    old = Guess.of(table) if table else None
    if np.median([a.mean() for a in shots.arm]) < SHOWS:
        lost = Guess(*looking_down(300.0, 0.0, 560.0), np.array([0.56 * w, 1.0, w / 2, h / 2, 0.0, 0.0]))
        return Result(Table(lost.camera(shots.size)), Fit(lost, np.inf, 0.0, [], np.zeros((len(shots), 5))), shots, [], {"how": "nothing", "pictures": len(shots), "error_px": 99.0, "matched": 0.0, "expected_mm": [99.0, 99.0], "touch_error_mm": []},
                      "the arm does not show in the pictures: is it in the view of the overhead camera, on a green mat?")
    shape, webcam = ArmShape(shots.size), np.array(WEBCAM) * [w, 1, w, h, 1, 1]
    prior = Guess(np.eye(3), np.zeros(3), webcam, old.zero if old else np.zeros(5))
    try:
        free = near or solve(shape, shots, prior=prior if old is None else Guess(np.eye(3), np.zeros(3), webcam))
        if near:
            fit = refine(shape, shots, near.guess, touches, prior=prior, rounds=ROUNDS[2:], wobble=near.wobble)
        elif old:
            start = Guess(free.guess.R, free.guess.t, free.guess.lens, old.zero.copy(), old.desk)
            fit = refine(shape, shots, start, prior=prior, zero_deg=HELD_DEG, rounds=ROUNDS[1:])
            fit.guess.zero[:4] = old.zero[:4]
        else:
            fit = free
        two = halves(shape, shots, fit, touches, prior=prior, **({"zero_deg": HELD_DEG} if old else {})) if fit.share > FITS else np.full(len(GRID), 99.0)
    finally:
        shape.close()
    g = fit.guess
    good = [e for e in fit.touch_mm if abs(e) < 3 * PASS["touch_mm"]]
    report = {"how": "camera only" if old else "everything", "pictures": len(shots), "error_px": round(fit.error_px, 2), "matched": round(fit.share, 2),
              "expected_mm": [round(float(two.mean()), 1), round(float(two.max()), 1)], "touch_error_mm": [round(float(np.mean(np.abs(good))), 2), round(float(np.max(np.abs(good))), 2)] if good else [],
              "time": datetime.now().isoformat(timespec="seconds")}
    problem = _judge(report, len(good), bool(near))
    cam = g.camera(shots.size, table.zero[0] if table else 0.0)
    cam.meta = {"error_px": report["error_px"], "height_mm": round(float(cam.centre[2]), 1), "lean_deg": round(float(np.degrees(np.arccos(np.clip(-cam.R[2, 2], -1, 1)))), 1),
                "time": report["time"], "how": "self_calibrate"}
    if table:
        new = Table(cam, table.zero, table.surface, copy.deepcopy(table.report), table.wrist)
        new.report.pop("far", None)                                           # measured with the old picture: run tools/calibrate.py far again
        new.report.get("wrist", {}).pop("offset_mm", None)                    # likewise
    else:
        new = Table(cam, g.zeros, _surface(g, touches), {"zero_deg": [round(float(v), 2) for v in g.zeros], "table_z_mm": round(g.desk, 2)})
        cam.meta["base"] = {"zero_deg_seen": [round(float(v), 1) for v in g.zeros]}          # where tools/calibrate.py arm starts from, should it be run afterwards
    new.report["self"] = report
    if table or len(touches):               # complete: the other tools look for this
        new.report["correction"] = {"points": len(shots), "after_mean_mm": report["expected_mm"][0], "after_max_mm": report["expected_mm"][1], "how": "self_calibrate"}
    apart = float(np.abs(free.guess.zero[:3] - old.zero[:3]).max()) if old else 0.0
    note = (f"the joint zeros were kept, but the pictures would rather have one of them {apart:.0f} deg elsewhere. If the arm then reaches too low, too high "
            "or beside things, measure everything again with --all") if apart > STALE_DEG else ""
    return Result(new, fit, shots, [np.asarray(q).tolist() for q in touches], report, problem, note)


def _judge(report, touched: int, final: bool) -> str:
    mean, most = report["expected_mm"]
    if report["matched"] < FITS or report["error_px"] > PASS["error_px"]:
        return (f"the outline of the arm does not fit the pictures (only {report['matched']:.0%} of it lies on an edge, {report['error_px']} px off). Is the mat green, "
                "the arm not green, and nothing covering the arm?")
    if mean > PASS["mean_mm"] or most > PASS["max_mm"]:
        return f"two halves of the pictures give answers {2 * mean:.0f} mm apart on average: is the camera, the base or a joint loose?"
    if final and (touched < PASS["touches"] or report["touch_error_mm"][0] > PASS["touch_mm"]):
        return f"the light touches do not agree on the height of the desk ({touched} usable)"
    return ""


def _surface(g: Guess, touches) -> list[float]:
    """The desk as a plane through the touches. It is nearly level: without this a single touch would tilt it."""
    if len(touches) < PASS["touches"]:
        return [g.desk, 0.0, 0.0]
    kin = Kinematics(ANY_ANGLE, zero_deg=g.zeros)
    tips = np.array([kin.point(q, TIP) for q in touches])
    keep = np.abs(tips[:, 2] - g.desk) < 4.0
    x, y, z = tips[keep].T
    a = np.vstack([np.c_[np.ones(len(x)), x - MIDDLE[0], y] / TOUCH_MM, np.diag([1 / 50.0, 1 / 0.004, 1 / 0.004])])
    c = np.linalg.lstsq(a, np.r_[(z - g.desk) / TOUCH_MM, 0, 0, 0], rcond=None)[0]
    return [float(g.desk + c[0] - c[1] * MIDDLE[0]), float(c[1]), float(c[2])]


def save(result: Result, path) -> None:
    """Into the calibration file; the old one is renamed, not overwritten."""
    if result.problem:
        raise CalibrationError(result.problem)
    if path.exists():
        path.rename(path.with_suffix(f".{datetime.now():%Y%m%d_%H%M%S_%f}.json"))
    result.table.save(path)
