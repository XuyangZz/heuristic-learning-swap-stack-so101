"""Recalibrate the wrist camera after it has been bumped or pulled: hover above things standing on the desk, look at
them from several positions and wrist angles, and compare with where the overhead photo says they are.

This calibrates the mounting used for looking at things on the desk, stored under wrist in table.json (see
table.Table). Looking at a ring held in the hand still uses cameras.wrist.hand_eye (tools/calibrate_wrist.py).
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares

from .kinematics import Unreachable, grasp_point
from .safety import SafetyError
from .skills import SkillError
from .wrist import WristCam, standing_seen

TURNS = (0.0, 45.0, -45.0, 90.0, -90.0)                 # look once at each of these wrist angles: with a tilted camera the error turns with the wrist,
                                                        # with a photo/arm mismatch it keeps its direction
OFFSETS = ((0, 0), (22, 0), (-22, 0), (0, 22), (0, -22))
CLEAR = 0.5                                             # an outline overlap above this counts as clearly seen


def record(hand, say=print) -> list[dict]:
    """Hover at height and take pictures around, never going down. hand is a stack.Stacker; at least one standing part
    must be on the desk."""
    hand.aside()
    _, view = hand.look()
    if view is None:
        raise SkillError("unclear", "could not see the parts on the table")
    things = [(n, hand.parts.loose(n), p) for n, p in view.rings.items()] + ([("peg", hand.parts.solids(view.on), view.peg)] if view.peg is not None else [])
    if not things:
        raise SkillError("unclear", f"no known part on the table: {view.note}")
    rows, local = [], grasp_point(40.0)
    hand.arm.grip(hand.robot.gripper.pct(40.0))
    for turn in TURNS:
        for name, solids, xy in things:
            out, left = hand._out(xy)
            for a, b in OFFSETS:
                try:
                    q = hand._reach(np.asarray(xy) + out * a + left * b, hand.robot.travel, local, turn=turn)
                    hand._travel(hand._way(q, local, turn))
                    hand._settle_on(q, local)
                except (Unreachable, SafetyError, SkillError):
                    continue
                hand.arm.idle(0.35)
                image = hand._eye("wrist", hand.arm.now())
                if image is not None:
                    rows.append({"name": name, "solids": solids, "xy": np.asarray(xy, float), "pose": hand.kin.pose(hand._q()), "image": image, "desk": float(hand.robot.env.surface.z(*xy)), "turn": turn})
        say(f"  wrist {turn:.0f} deg done, {len(rows)} pictures so far")
    hand.aside()
    return rows


def _look(eye: dict, rows) -> list[tuple[np.ndarray, float]]:
    cam = WristCam(eye)
    return [standing_seen(cam, r["image"], r["solids"], None, r["pose"][::-1], r["xy"], r["desk"]) for r in rows]


def _miss(seen, rows, shift=(0.0, 0.0)) -> np.ndarray:
    """How many mm each clear view is off."""
    return np.array([s - r["xy"] - shift for (s, m), r in zip(seen, rows) if m > CLEAR]).reshape(-1, 2)


def _turned(eye: dict, v) -> dict:
    """Turn the camera by v[:3] degrees and shift it by v[3:6] mm."""
    turn = cv2.Rodrigues(np.radians(np.asarray(v[:3], float)))[0] @ cv2.Rodrigues(np.array(eye["turn"], float))[0]
    return {**eye, "turn": [float(k) for k in cv2.Rodrigues(turn)[0].ravel()], "at_mm": [float(k) for k in np.array(eye["at_mm"], float) + v[3:6]]}


def fit(rows, eye: dict, rounds: int = 3) -> tuple[dict, dict]:
    """Fit a new {"at_mm", "turn"} starting from eye. Returns (new, {before_mm, after_mm, views, clear, offset_mm}), the
    first two being mean errors. offset_mm is how far (forward, left), on average, the wrist camera sees things from where
    the overhead photo puts them: the part of the error that does not turn with the wrist, which no mounting explains."""
    first, now, total = _look(eye, rows), eye, np.zeros(6)
    before, seen, shift = _miss(first, rows), first, np.zeros(2)
    if len(before) < 8:
        raise SkillError("unclear", f"only {len(before)} pictures were clear, cannot calibrate. Put one more part on the table, or use brighter light")
    for _ in range(rounds):
        cam, fixed = WristCam(now), []
        for (s, m), r in zip(seen, rows):                           # where things appear in the picture is the truth: find the calibration that puts the photo's position exactly there
            at, turn = r["pose"]
            z = r["desk"] + 0.6 * max(k[3] for k in r["solids"])
            fixed.append((cam.project((np.array([*s, z]) - at) @ turn)[0], z, m > CLEAR))

        def error(v):
            c, out = WristCam(_turned(now, v)), []
            for (u, z, ok), r in zip(fixed, rows):
                at, turn = r["pose"]
                out += list((c.project((np.array([*(r["xy"] + v[6:8]), z]) - at) @ turn)[0] - u) * ok / 5.0)
            return np.concatenate([out, (total[:3] + v[:3]) / 3.0, (total[3:] + v[3:6]) / 2.0, v[6:8] / 2.0])          # it cannot differ much: a few degrees of turn, a few mm of shift

        v = least_squares(error, np.zeros(8), x_scale=[1, 1, 1, 2, 2, 2, 1, 1], loss="soft_l1").x
        now, total, shift = _turned(now, v), total + v[:6], v[6:8]
        seen = _look(now, rows)
    after = _miss(seen, rows, shift)
    size = lambda d: round(float(np.hypot(*d.T).mean()), 2) if len(d) else 99.0
    apart = _miss(seen, rows)
    offset = [round(float(k), 1) for k in apart.mean(0)] if len(apart) else [0.0, 0.0]
    return {"at_mm": [round(k, 2) for k in now["at_mm"]], "turn": [round(k, 4) for k in now["turn"]]}, {"before_mm": size(before), "after_mm": size(after), "views": len(rows), "clear": len(after), "offset_mm": offset}
