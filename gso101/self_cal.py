"""The arm calibrates the overhead camera by itself: no sheet, no cube, nobody's hands.

It poses in the air a dozen times while the overhead camera watches; gso101/outline.py works out from the pictures where
the camera is and how far off the joints are. Then the closed fingers touch the bare desk lightly in a few places, which
gives its height. Last the open hand poses close to the desk, where things are taken: from the air alone the answer would
have to be carried down 10 cm and more. tools/self_calibrate.py runs it.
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


# ---- close to the desk ----
# As POSES. Leaning, the fingers show from above; upright is how the hand takes things near the arm.
# On the real arm (31 December 2026, against 19 placements of a cube) the poses in the air alone left the fingers 3.5 mm off on average, with these 2.1 and 2.2 (two runs); calibrated by hand 2.5.
LEANING = tuple((r, b, h, lean, 90) for r, h, lean in ((200, 24, 30), (240, 26, 45), (285, 26, 45)) for b in range(-45, 46, 15))
UPRIGHT = tuple((r, b, 16, 0, turn) for i, r in enumerate((165, 195, 225)) for b, turn in zip(range(-45, 46, 15), ((0, 75, -75) * 3)[i:]))
SO_MANY = 8, 6                              # leaning, upright. Which ones hardly matters, as long as they lie far apart
ABOVE_MM, TRAVEL_MM = 75.0, 45.0            # where it goes down from; and how high it stays on the way from one to the next: things up to 4 cm may lie about


def low_poses(shots: Shots, guess: Guess, so_many=SO_MANY) -> list[tuple]:
    """Those of LEANING and UPRIGHT with nothing lying under the hand, far from each other, sorted from side to side."""
    room, out = _room(shots, guess), []
    for poses, wanted in zip((LEANING, UPRIGHT), so_many):
        free = [q for q in poses if min(room(q[0], q[1]), room(q[0] - (35 if q[3] else 0), q[1])) > ROOM_MM]
        out += sorted(_far_apart(free, wanted, start=240), key=lambda q: q[1])[::1 if poses is LEANING else -1]
    return out


def record_low(robot, poses, say=print) -> tuple[list, list]:
    """Photograph the open hand in these poses. Goes down gently; if it touches something it leaves that pose out. Ends high
    above the desk. Returns the pictures (see _photo) and the poses they were taken in."""
    views, taken, local = [], [], grasp_point(OPEN_MM)
    robot.arm.grip(robot.gripper.pct(OPEN_MM))
    for k, (radius, bearing, height, lean, turn) in enumerate(poses, 1):
        b = np.radians(bearing)
        xy = (PAN_AXIS_X + radius * np.cos(b), radius * np.sin(b))
        try:
            above = _above(robot, xy, bearing, lean, turn, local)
            down = robot._vertical(above, xy, ABOVE_MM, height, local, robot.kin.jaw_yaw_deg(above), lean)
            _travel(robot, above)
            if robot._lower(down, TRAVEL_MM)[0].status == "contact":
                robot._back_up([above] + down)
                raise SkillError("blocked", "it touched something on the way down")
        except (Unreachable, SafetyError, SkillError) as exc:
            say(f"  pose {k} of {len(poses)} close to the desk left out: {exc}")
            continue
        view = _photo(robot)
        robot._go([above], 0.8, tip_min=min(height, robot.env.heights(robot._ref()[:5], robot._gap())[1]) - 4.0, tol=2.5)
        say(f"  pose {k} of {len(poses)} close to the desk " + ("photographed" if view else "left out: the arm did not come to rest"))
        if view:
            views.append(view)
            taken.append((radius, bearing, height, lean, turn))
    return views, taken


def _above(robot, xy, bearing, lean, turn, local):
    """The pose over such a place. A leaning hand can turn its wrist either way; the camera on it belongs on the upper side, on the other one it is only 2 cm off the desk."""
    if not lean:
        return robot._solve(xy, ABOVE_MM, local, bearing + turn, seed_deg=(-bearing, -20, 40, 50, turn), max_tilt_deg=8.0)
    for roll in (-88.0, 88.0):
        for seed in ((0.0, 40.0, 5.0), (-30.0, 62.0, 25.0), (-20.0, 62.0, 0.0)):
            try:
                return robot._solve(xy, ABOVE_MM, local, bearing + turn, seed_deg=(-bearing, *seed, roll), lean_deg=lean, max_tilt_deg=3.0, near=True)
            except Unreachable:
                continue
    raise Unreachable(f"cannot lean out to ({xy[0]:.0f}, {xy[1]:.0f}) mm")


def _travel(robot, q):
    """To a pose high above the desk without coming low on the way: straight there, or by way of the ready pose."""
    low = min(TRAVEL_MM, robot.env.heights(robot._ref()[:5], robot._gap())[1])
    try:
        robot._go([q], 0.8, tip_min=low, tol=2.5)
    except SafetyError:
        robot._go([robot.ready_pose(grasp_point(OPEN_MM)), q], 0.8, tip_min=low, tol=2.5)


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
    room = _room(shots, guess)
    spots = _far_apart([s for s in SPOTS if room(*s) > ROOM_MM], WANTED + SPARE, start=165)
    return sorted(spots[:WANTED], key=lambda s: s[1]) + spots[WANTED:]


def _room(shots: Shots, guess: Guess):
    """room(mm from the pan axis, bearing): how far that place on the desk is from the nearest thing and from the edge of the picture, mm."""
    camera, (w, h) = guess.camera(shots.size), shots.size
    away = cv2.distanceTransform((~shots.things).astype(np.uint8), cv2.DIST_L2, 5)             # px to the nearest thing

    def room(r, b) -> float:
        xy = PAN_AXIS_X + r * np.cos(np.radians(b)), r * np.sin(np.radians(b))
        u, v = camera.project([[*xy, 0.0]])[0]
        edge = min(u, v, w - u, h - v)
        return float(min(away[int(v), int(u)], edge) * camera.mm_per_px(*xy)) if edge > 0 else 0.0

    return room


def _far_apart(places, count: int, start: float) -> list:
    """So many of these places (mm from the pan axis, bearing, ...), each as far as can be from those before it. The first is the one nearest to straight ahead at start."""
    if not places:
        return []
    at = {p: np.array([p[0] * np.cos(np.radians(p[1])), p[0] * np.sin(np.radians(p[1]))]) for p in places}
    picked = [min(places, key=lambda p: np.hypot(*(at[p] - [start, 0.0])))]
    while len(picked) < min(count, len(places)):
        picked.append(max(places, key=lambda p: min(np.hypot(*(at[p] - at[q])) for q in picked)))
    return picked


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
    first, touches = table or Table(rough_camera(rig), rig["arm"].get("zero_guess_deg", (0.0,) * 5)), []
    say("the arm poses in the air, the overhead camera watches")
    shots = record(Robot(arm, rig, limits_deg, first), say=say)
    seen(shots, touches)
    say("working out roughly where the camera is, some 20 seconds; the arm rests")
    result = work_out(shots, [], table, say)
    if result.problem:
        return result
    note, robot = result.note, Robot(arm, rig, limits_deg, result.table)
    if table is None:
        spots = free_spots(shots, result.fit.guess)
        if len(spots) < PASS["touches"]:
            raise SkillError("crowded", f"only {len(spots)} free places to touch the desk. Clear the desk in front of the arm and start again")
        say("the closed fingers touch the bare desk lightly in a few places")
        robot._go(robot.ready_pose(), tol=READY_DEG)
        touches = touch(robot, spots, say)
        seen(shots, touches)
        result = work_out(shots, touches, None, say, result.fit)
        robot = Robot(arm, rig, limits_deg, result.table)
    else:
        robot._go(robot.ready_pose(), tol=READY_DEG)
    if not result.problem:
        say("the open hand poses close to the desk and touches nothing")
        low, taken = record_low(robot, low_poses(shots, result.fit.guess), say)
        left, right = (sum(side * q[1] >= 15 for q in taken) for side in (1, -1))
        if len(low) < sum(SO_MANY) / 2 or min(left, right) < 2:
            note = f"only {len(low)} pictures close to the desk, {left} on the left and {right} on the right: things lie there. Clear the desk and run this again for the last millimetres. " + note
        shots = shots + low
    Robot(arm, rig, limits_deg, first).rest()                                 # folds up as it did after the first pictures
    seen(shots, touches)
    if not result.problem:
        say("working out exactly where the camera is")
        result = work_out(shots, touches, table, say, result.fit)
        result.note = note.strip()
    return result


def work_out(shots: Shots, touches, table: Table | None, say=print, near: Fit | None = None) -> Result:
    """The computing part, also for pictures taken earlier. near: an answer from the first of these pictures, to go on from."""
    w, h = shots.size
    old = Guess.of(table) if table else None
    if np.median([a.mean() for a in shots.arm]) < SHOWS:
        lost = Guess(*looking_down(300.0, 0.0, 560.0), np.array([0.56 * w, 1.0, w / 2, h / 2, 0.0, 0.0]))
        return Result(Table(lost.camera(shots.size)), Fit(lost, np.inf, 0.0, [], np.zeros((len(shots), 5))), shots, [], {"how": "nothing", "pictures": len(shots), "error_px": 99.0, "matched": 0.0, "expected_mm": [99.0, 99.0], "touch_error_mm": []},
                      "the arm does not show in the pictures: is it in the view of the overhead camera, on a green mat?")
    shape, webcam = ArmShape(shots.size), np.array(WEBCAM) * [w, 1, w, h, 1, 1]
    prior = Guess(np.eye(3), np.zeros(3), webcam, old.zero if old else np.zeros(5))
    held = {"zero_deg": HELD_DEG} if old else {}
    try:
        free = near or solve(shape, shots, prior=prior if old is None else Guess(np.eye(3), np.zeros(3), webcam))
        if near:                            # more pictures may have come since
            fit = refine(shape, shots, near.guess, touches, prior=prior, rounds=ROUNDS[2:], wobble=np.vstack([near.wobble, np.zeros((len(shots) - len(near.wobble), 5))]), **held)
        elif old:
            start = Guess(free.guess.R, free.guess.t, free.guess.lens, old.zero.copy(), old.desk)
            fit = refine(shape, shots, start, prior=prior, rounds=ROUNDS[1:], **held)
        else:
            fit = free
        if old:
            fit.guess.zero[:4] = old.zero[:4]
        two = halves(shape, shots, fit, touches, prior=prior, **held) if fit.share > FITS else np.full(len(GRID), 99.0)
    finally:
        shape.close()
    g = fit.guess
    good = [e for e in fit.touch_mm if abs(e) < 3 * PASS["touch_mm"]]
    report = {"how": "camera only" if old else "everything", "pictures": len(shots), "error_px": round(fit.error_px, 2), "matched": round(fit.share, 2),
              "expected_mm": [round(float(two.mean()), 1), round(float(two.max()), 1)], "touch_error_mm": [round(float(np.mean(np.abs(good))), 2), round(float(np.max(np.abs(good))), 2)] if good else [],
              "time": datetime.now().isoformat(timespec="seconds")}
    problem = _judge(report, len(good), bool(near) and old is None)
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
    apart = float(np.abs(free.guess.zero[:3] - old.zero[:3]).max()) if old and not near else 0.0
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
