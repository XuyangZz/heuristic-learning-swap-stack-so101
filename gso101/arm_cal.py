"""Align arm and camera: measure the joint zero errors, the desk height and the remaining offset between camera and arm.

Two kinds of data:
1. Touching: close the fingers and touch the desk lightly; every fingertip height should equal the desk height.
2. Put down and look: the arm puts the cube where it believes a spot is; the camera sees where it really is.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .kinematics import PAN_AXIS_X, TIP_Z, Kinematics, Unreachable, grasp_point
from .safety import SafetyError, Surface
from .skills import Robot, SkillError, _wrap

# (distance from the pan axis mm, bearing deg, fingertip lean deg). Different leans at one distance show which joint is off.
TOUCHES = [(140, 0, 0), (150, -30, 0), (150, 30, 0), (185, 0, -14), (185, 0, 14), (200, -28, 0), (200, 28, 0),
           (225, 0, -12), (225, 0, 12), (245, -22, 0), (245, 22, 0), (265, 0, 0)]
PLACES = [(185, -34, 0), (185, 34, 0), (215, 0, 20), (235, -30, -20), (235, 30, 20), (240, 0, 0),
          (270, -20, 0), (270, 20, -20), (270, 0, 25)]


def _xy(radius, bearing):
    b = np.radians(bearing)
    return np.array([PAN_AXIS_X + radius * np.cos(b), radius * np.sin(b)])


def collect_touches(robot: Robot, limits_deg, plan=TOUCHES, say=print) -> list:
    """Two passes: near points first, correct the zeros once, then far ones, so a large zero error cannot make them miss."""
    first = _touch_round(robot, plan[:5], say, -30.0)
    if len(first) < 4:
        raise SkillError("no_contact", "most near touch points failed. Check that nothing is under the fingers and that the base has not moved, then check the calibration")
    first = _trustworthy(robot.table, limits_deg, first, say, least=3)
    apply_touches(robot.table, limits_deg, first)
    return _trustworthy(robot.table, limits_deg, first + _touch_round(Robot(robot.arm, robot.rig, limits_deg, robot.table), plan[5:], say, -15.0), say)


def _prior(table):
    """Rough joint zero errors and their uncertainty (deg). Use what tools/find_base.py saw in the photo if it ran,
    otherwise only assume they are small.

    Touches alone cannot pin the zeros down: without this constraint one misread point can pull them off by 10-20 deg.
    """
    seen = table.camera.meta.get("base", {}).get("zero_deg_seen")
    return (np.zeros(5), 5.0) if seen is None else (np.asarray(seen, float), 2.5)


def _trustworthy(table, limits_deg, touches, say, least=6) -> list:
    """A light touch is sometimes misread. Drop points that disagree with the others (4 mm or more) one by one, keeping at least least."""
    touches = list(touches)
    while len(touches) > least:
        off = np.abs(fit(limits_deg, touches, [], _prior(table))["touch_off_mm"])
        if off.max() < 4.0:
            break
        say(f"  one touch point differs from the others by {off.max():.0f} mm, dropping it")
        touches.pop(int(off.argmax()))
    return touches


def _touch_round(robot: Robot, plan, say, floor=-30.0) -> list:
    """Touch the points one by one. floor is how deep the first may go; after one contact the desk is roughly known and
    later points go at most 15 mm below that."""
    out, heights = [], []
    for radius, bearing, lean in plan:
        deepest = float(np.clip(np.median(heights) - 15.0, -30.0, -10.0)) if heights else floor
        for again in (True, False):
            try:
                q = robot.touch(_xy(radius, bearing), lean, deepest)
                break
            except (Unreachable, SafetyError, SkillError) as exc:
                if not again or getattr(exc, "code", "") != "no_contact":       # try once more if the contact was not detected: friction differs every time
                    q = None
                    say(f"  skipping touch point {radius} mm / {bearing} deg: {exc}")
                    break
        if q is None:
            continue
        tip = robot.kin.tip(q)
        heights.append(float(tip[2] - robot.env.surface.z(tip[0], tip[1])))
        out.append(q.tolist())
        say(f"  touch {radius} mm / {bearing:+d} deg / lean {lean:+d}: model fingertip height {tip[2]:+.1f} mm")
    return out


def collect_places(robot: Robot, name: str, spec: dict, plan=PLACES, say=print, out=None) -> list:
    """Start with the cube anywhere in reach. Every later pick is from where it was just put down, so the camera's
    accuracy does not matter.

    The real arm's zeros differ from the model, so the farthest point may be out of reach: skip it and make sure the
    cube ends up put down. Every finished point goes into out, so the data survives a failure.
    """
    scene = robot.look()
    seen = scene.find(name, spec)
    if seen is None:
        raise SkillError("not_found", "cannot see the cube: " + "; ".join(scene.notes))
    width = float(spec["grasp"]["width_mm"])
    robot.pick(name, spec, seen, side_mm=13.0)          # not calibrated yet at the first grasp, so open a bit wider
    out = [] if out is None else out
    for i, (radius, bearing, turn) in enumerate(plan):
        try:
            info = robot.place(_xy(radius, bearing), 0.0, bearing + turn)
        except SkillError as exc:
            if not robot.holding:
                raise
            say(f"  skipping placement {radius} mm / {bearing} deg: {exc}")
            continue
        scene = robot.look()
        seen = scene.find(name, spec)
        if seen is None:
            raise SkillError("not_found", f"cannot see the cube after putting it down at point {i + 1}: " + "; ".join(scene.notes))
        out.append({"joints_deg": info["joints_deg"], "width_mm": width, "pick_joints_deg": robot.last_pick["joints_deg"], "seen_mm": list(seen.xy_mm), "seen_yaw": seen.yaw_deg})
        say(f"  put at ({info['at_mm'][0]:.0f}, {info['at_mm'][1]:.0f}), camera sees ({seen.xy_mm[0]:.0f}, {seen.xy_mm[1]:.0f})")
        if i + 1 < len(plan):
            robot.pick_back(name, spec)
    if robot.holding:
        robot.place(_xy(200, 0), 0.0)
    if len(out) < 6:
        raise SkillError("out_of_reach", f"only {len(out)} placements succeeded, not enough to calibrate")
    return out


def fit(limits_deg, touches, places, prior=((0, 0, 0, 0, 0), 5.0)) -> dict:
    """Solve together: five zero errors, camera shift and rotation relative to the arm, desk height, and the cube's side
    offset in the hand.

    Closing the gripper pushes the cube against the fixed finger but cannot correct an offset along the finger face,
    and it changes a little at every grasp. The first offset is unknown; later ones can be computed: the camera saw
    where the cube was left, and the hand was there at this grasp.
    """
    kin, (guess, spread) = Kinematics(limits_deg), prior
    tq = np.asarray(touches, float).reshape(-1, 5)
    pq = np.asarray([p["joints_deg"] for p in places], float).reshape(-1, 5)
    seen = np.asarray([p["seen_mm"] for p in places], float).reshape(-1, 2)
    yaws = np.asarray([p["seen_yaw"] for p in places], float)
    grabs = np.asarray([p["pick_joints_deg"] for p in places], float).reshape(-1, 5)
    width = [grasp_point(p["width_mm"]) for p in places]

    def rigid(p):
        a = np.radians(p[2])
        return np.array([[np.cos(a), -np.sin(a), p[0]], [np.sin(a), np.cos(a), p[1]]])

    def in_hand(v, world):
        """Where the cube centre sits in the gripper frame at each placement. v[10] is the small shift the moving finger
        gives it on release."""
        out = []
        for i, base in enumerate(width):
            y = v[9]
            if i:
                p, r = kin.pose(grabs[i])
                y = float((r.T @ np.array([world[i - 1][0] - p[0], world[i - 1][1] - p[1], 0.0]))[1])
            out.append(base + [v[10], y, 0.0])
        return out

    def parts(v):
        kin.zero = v[:5]
        t = [kin.point(q, (-8.9, 0.0, TIP_Z))[2] - v[8] for q in tq]
        m = rigid(v[5:8])
        world = seen @ m[:, :2].T + m[:, 2]
        xy = [kin.point(q, local)[:2] - w for q, local, w in zip(pq, in_hand(v, world), world)]
        yw = [_wrap(kin.jaw_yaw_deg(q) - (y + v[7]), 90.0) for q, y in zip(pq, yaws)]
        return np.asarray(t), np.asarray(xy).reshape(-1, 2), np.asarray(yw)

    def cost(v, trim=5.0):
        t, xy, yw = parts(v)
        near = np.r_[(v[:5] - guess) / spread, v[5:7] / 6.0, v[7] / 1.5, v[9] / 8.0, v[10] / 2.0]
        return np.r_[calm(t / 0.8, trim), calm(xy.ravel() / 1.2, trim), calm(yw / 2.0, trim), near]

    def calm(v, trim):
        return v / np.sqrt(1 + (v / trim)**2)            # wildly off points have bounded influence, so they cannot drag the zeros away

    start = np.r_[guess, 0, 0, 0, 0, 0, 0]
    rough = least_squares(cost, start, args=(50.0,)).x           # when the zeros are far off, first do not damp the outliers, so the solver can get close
    sol = min((least_squares(cost, v) for v in (start, rough)), key=lambda r: r.cost)
    t, xy, yw = parts(sol.x)
    return {"zero_deg": sol.x[:5].tolist(), "camera_shift": sol.x[5:8].tolist(), "table_z_mm": float(sol.x[8]), "placed_xy": [kin.point(q, local)[:2].tolist() for q, local in zip(pq, in_hand(sol.x, seen @ rigid(sol.x[5:8])[:, :2].T + rigid(sol.x[5:8])[:, 2]))],
            "rigid": rigid(sol.x[5:8]).tolist(),
            "touch_off_mm": [round(float(v), 2) for v in t],
            "touch_error_mm": [round(float(np.abs(t).mean()), 2), round(float(np.abs(t).max()), 2)] if len(t) else [],
            "place_error_mm": [round(float(np.linalg.norm(xy, axis=1).mean()), 2), round(float(np.linalg.norm(xy, axis=1).max()), 2)] if len(xy) else []}


def apply_touches(robot_table, limits_deg, touches):
    """With touches only, fix the pitch zeros and desk height first, for a steadier first grasp."""
    r = fit(limits_deg, touches, [], _prior(robot_table))
    robot_table.zero, robot_table.surface, robot_table.far_surface = r["zero_deg"], [r["table_z_mm"], 0.0, 0.0], None
    robot_table.report["touch"] = {k: r[k] for k in ("zero_deg", "table_z_mm", "touch_error_mm")}
    return r


def apply_all(table, limits_deg, touches, places):
    """Final result from all data: zeros, desk, camera correction."""
    r = fit(limits_deg, touches, places, _prior(table))
    table.zero = r["zero_deg"]
    kin = Kinematics(limits_deg, zero_deg=table.zero)
    tips = [kin.point(q, (-8.9, 0.0, TIP_Z)) for q in touches]
    table.surface = list(Surface.fit(tips).coef)
    cam = table.camera
    cam.correction, cam.warp, cam.reach = np.array(r["rigid"]), None, None
    table.far_surface = None
    table.report.pop("far", None)                                  # measured on top of the old calibration: run calibrate.py far again
    robot_xy = [np.array(xy) for xy in r["placed_xy"]]
    seen = [p["seen_mm"] for p in places]
    rigid_err = [np.linalg.norm(cam.to_robot(s) - x) for s, x in zip(seen, robot_xy)]
    trial = cam.fit_correction(seen, robot_xy)
    if trial["after_mean_mm"] > np.mean(rigid_err):          # the extra freedom did not help, use the simpler rigid correction
        cam.correction = np.array(r["rigid"])
        cam.meta["correction"] = {"points": len(seen), "after_mean_mm": round(float(np.mean(rigid_err)), 2),
                                  "after_max_mm": round(float(np.max(rigid_err)), 2)}
    table.report.update({"zero_deg": [round(v, 2) for v in table.zero], "camera_shift": [round(v, 2) for v in r["camera_shift"]],
                         "table_z_mm": round(r["table_z_mm"], 2), "touch_error_mm": r["touch_error_mm"],
                         "place_error_mm": r["place_error_mm"], "correction": cam.meta["correction"]})
    table.report.get("wrist", {}).pop("offset_mm", None)          # measured against the old photo conversion
    return table.report
