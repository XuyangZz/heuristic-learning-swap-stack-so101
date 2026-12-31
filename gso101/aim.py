"""Measure the overall difference between where the photo sees things and where the hand thinks they are, and improve
the calibration with it.

The arm's base only stands on the table; a bump moves it a few millimetres and the calibration is out of date. Redoing the
whole calibration takes long, so this measures only how much everything has shifted and turned:
pick up a ring, put it down in a few places, photograph each time, and compare where the hand thinks it put it with where
the photo sees it. It takes under three minutes and needs no hands.

Closing the gripper centres a ring only along the line between the two fingers, so each placement measures only that
direction; with the wrist at 0 degrees one time and 60 degrees the next, both in-out and left-right are covered.
"""
from __future__ import annotations

import numpy as np

from .kinematics import PAN_AXIS_X, Unreachable
from .safety import SafetyError
from .skills import SkillError

TURNS = (0.0, 60.0)         # wrist rotations used in turn for gripping. Turned far the other way, the wrist camera cable is too short
ENOUGH = 6                  # if a grip misses half way and this many measurements are in, that is enough; no need to start over
COUNT = 9                   # how many placements. Four things are measured (front-back, left-right, rotation, left-right scale), so more help
NOISE = 0.5                 # error of each measurement, mm
SPIN = 0.5                  # roughly how many degrees the base may have turned
STRETCH = 0.03              # roughly how far off the left-right scale of the photo may be; it shows more off-centre: 2.6% on 2026-12-26, i.e. 4 mm with ring on one side and post on the other
APART = 28.0                # put it at least this many mm from the edges of other things; closer and they merge in the photo


def places(hand, view, name, count=COUNT) -> list:
    """Pick places far from other things, reachable at both wrist angles and well apart from each other. The last one must not be in the way of folding the arm."""
    from .rings import PartsView
    parts, good = hand.parts, []
    others = [(view.peg, parts.base / 2), *((p, parts.rings[n].outer / 2) for n, p in view.rings.items() if n != name), *hand._strangers()]
    for r in np.arange(150, 241, 15.0):
        for b in np.radians(np.arange(-40, 41, 8.0)):
            xy = np.array([PAN_AXIS_X + r * np.cos(b), r * np.sin(b)])
            roomy = all(np.hypot(*(xy - p)) > parts.rings[name].outer / 2 + size + APART for p, size in others)
            if roomy and hand.clear_views([xy, *(p for p, _ in others)]) and len(_turns_at(hand, view, name, xy)) == len(TURNS):
                good.append(xy)
    clear = [p for p in good if not hand._in_the_way(PartsView(None, (), {name: p}))]
    if len(good) < 3 or not clear:
        raise SkillError("crowded", "not enough free space on the table. Please move the post and the other ring to one side")
    picked = [max(clear, key=lambda p: np.hypot(*(p - np.mean(good, 0))))]
    while len(picked) < count:
        picked.append(max(good, key=lambda p: min(np.hypot(*(p - q)) for q in picked[-3:])))          # each time go farthest from the previous few
    return picked[::-1]


def _turns_at(hand, view, name, xy) -> list[float]:
    """With the ring at xy, the angles in TURNS at which it can be gripped and put down."""
    parts, out = hand.parts, []
    others = [(p, parts.rings[n].outer / 2) for n, p in view.rings.items() if n != name] + [(view.peg, parts.base / 2)] + hand._strangers()
    free = hand._turns(xy, parts.rings[name].outer / 2, others)
    for turn in TURNS:
        try:
            if turn in free and hand.robot.env.allows_target(*xy):
                hand.reach_down(name, xy, turn)
                out.append(turn)
        except (Unreachable, SafetyError):
            pass
    return out


def measure(hand, say=print) -> list[dict]:
    """Place and photograph a few times. Returns for each: where the hand thinks it put it, where the photo sees it, and the direction measured accurately this time."""
    view = hand.look()[1]
    if view is None or view.note or view.on:
        raise SkillError("unclear", "all three objects must stand apart on the table to measure this" if view is None or not view.note else view.note)
    name, marks, turns = hand.parts.order[0], [], {True: 0, False: 0}
    first = _turns_at(hand, view, name, view.rings[name])
    if not first:
        try:
            hand.reach_down(name, view.rings[name], 0.0)
        except (Unreachable, SafetyError) as exc:
            raise SkillError("reach", f"the arm cannot get to {hand.parts.names[name]}; please move it closer to the arm's base ({exc})") from exc
        raise SkillError("crowded", f"no room for the fingers next to {hand.parts.names[name]}; please move it more than 5 cm away from other things")
    for i, xy in enumerate(places(hand, view, name)):
        left = bool(xy[1] > 0)                                      # left and right halves alternate their angles separately, else one side would only get in-out and the other only left-right
        turn = TURNS[(turns[left] + left) % len(TURNS)]
        turns[left] += 1
        turn = turn if i or turn in first else first[0]
        try:
            at, grip = hand.carry(view, name, xy, turn)
        except SkillError as exc:
            if len(marks) < ENOUGH:
                raise
            say(f"  grip {i + 1} did not go well ({exc}); {len(marks)} measurements are in, that is enough")
            break
        view = hand.look()[1]
        if name not in view.rings:
            raise SkillError("not_found", f"{hand.parts.names[name]} not seen after putting it down")
        seen = view.rings[name]
        marks.append({"hand_mm": np.round(at, 2).tolist(), "seen_mm": np.round(seen, 2).tolist(), "grip": np.round(grip, 4).tolist()})
        say(f"  put at ({at[0]:.0f}, {at[1]:.0f}), photo sees ({seen[0]:.0f}, {seen[1]:.0f}), off {'in-out' if turn == 0 else 'diagonally'} by {(seen - at) @ grip:+.1f} mm")
    return marks


def solve(marks: list[dict], stretch: bool = True) -> dict:
    """How much the photo is shifted (mm), rotated (degrees) and stretched left-right (ratio) against the hand overall. A measurement that disagrees with the rest is automatically down-weighted.

    stretch False: only shift and rotation, which is what a bump does. For when the scale has been measured over the whole reach already (tools/calibrate.py far):
    judged from a few places near the arm, a stretch of 4 % was a mistake of 12 mm at 40 cm (2026-12-30)."""
    at, seen, grip = (np.array([m[k] for m in marks], float) for k in ("hand_mm", "seen_mm", "grip"))
    middle, off = seen.mean(0), ((seen - at) * grip).sum(1)
    side = np.c_[-(seen - middle)[:, 1], (seen - middle)[:, 0]]             # where each point moves for a small rotation
    rows, weight = np.c_[grip, (side * grip).sum(1), (seen - middle)[:, 1] * grip[:, 1]], np.ones(len(marks))
    for _ in range(30):
        w = np.sqrt(weight)[:, None]
        a = np.vstack([rows * w, [0, 0, NOISE / np.radians(SPIN), 0], [0, 0, 0, NOISE / (STRETCH if stretch else 1e-6)]])
        found = np.linalg.lstsq(a, np.r_[off * w[:, 0], 0.0, 0.0], rcond=None)[0]
        left = np.abs(rows @ found - off)
        weight = 1 / (1 + (left / NOISE)**2)
    good = left < 3 * NOISE
    return {"shift_mm": np.round(found[:2], 2).tolist(), "turn_deg": round(float(np.degrees(found[2])), 2), "stretch": round(float(found[3]), 4), "middle_mm": np.round(middle, 1).tolist(),
            "left_mm": round(float(left[good].max(initial=0.0)), 2), "used": int(good.sum())}


def correct(camera, found: dict) -> None:
    """Remove the measured overall offset from the photo conversion. camera is the TableCamera of the calibration."""
    (x, y), a, c = found["shift_mm"], np.radians(found["turn_deg"]), camera.correction
    back = np.array([[1.0, a], [-a, 1.0 - found.get("stretch", 0.0)]])       # turn back by the same small angle, and scale left-right back
    middle = np.array(found["middle_mm"])
    c[:, 2] = back @ (c[:, 2] - middle) + middle - [x, y]
    c[:, :2] = back @ c[:, :2]
