"""Where things may stand on this very rig: where the arm gets to, and where the overhead camera sees them whole.

Both depend on how the rig is built: how high the camera hangs and where, its lens, how far the base joint turns, whether
the base is clamped so that the hand may lean out. tools/range.py draws the result on a picture of your desk.
"""
from __future__ import annotations

import copy

import cv2
import numpy as np

from .kinematics import PAN_AXIS_X
from .slots import at
from .table import TableCamera
from .vision import FROM_X

THING = 32.0, 41.0          # mm: half across (whichever way it is turned) and height of the largest thing the arm works on, the slot box of task 2
UPRIGHT = 250.0             # mm from the turning axis: so far the upright hand gets at things. Farther out it leans, or tows them in
NEAREST = 150.0             # nearer than this the hand gets in its own way
FOLDED = 226.0, 24.0        # the area the folded hand sweeps when it rises: so far from the base frame's origin, and so far to each side (mm)
STEP = 10.0, 5.0            # grid: mm, degrees
SIDES = 90.0                # degrees to either side at most


def seen_whole(cam: TableCamera, xy, half: float = THING[0], high: float = THING[1], margin: float = 6.0) -> bool:
    """Whether a thing this big standing at xy (arm coordinates) is completely in the picture."""
    turn = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = [cam.from_robot((xy[0] + half * np.cos(a), xy[1] + half * np.sin(a))) for a in turn]
    px = cam.project([[*p, z] for p in ring for z in (0.0, high)])
    return bool(px.min() > margin and px[:, 0].max() < cam.size[0] - margin and px[:, 1].max() < cam.size[1] - margin)


def cells(far_mm: float, turns_deg: float = 180.0) -> list[tuple[float, float, float]]:
    """The desk within reach in small pieces: (mm from the turning axis, degrees left of straight ahead, cm2)."""
    out, most = [], min(turns_deg, SIDES)
    for r in np.arange(NEAREST + STEP[0] / 2, far_mm, STEP[0]):
        for b in np.arange(-most + STEP[1] / 2, most, STEP[1]):
            out.append((float(r), float(b), r * np.radians(STEP[1]) * STEP[0] / 100.0))
    return out


def survey(cam: TableCamera, rig: dict, turns_deg: float) -> list[dict]:
    """For every piece of the desk within the arm's reach: r, b, cm2, and why a thing cannot stand there: "" if it can, else picture, beside (next to the base nothing is looked at
    unless the hand may lean out), hidden (by the folded arm) or folded (the hand would hit it when it rises)."""
    leans, half = bool(rig["workspace"].get("far_mm")), THING[0]
    far = max(float(rig["workspace"].get("far_mm") or 0.0) - 10.0, UPRIGHT)
    shadow, out = np.array(rig["arm_shadow_mm"], np.float32), []
    for r, b, area in cells(far, turns_deg):
        x, y = at(r, b)
        why = ("picture" if not seen_whole(cam, (x, y)) else "beside" if not leans and x - half < FROM_X else "folded" if x < FOLDED[0] + half and abs(y) < FOLDED[1] + half
               else "hidden" if cv2.pointPolygonTest(shadow, (float(x), float(y)), True) > -half else "")
        out.append({"r": r, "b": b, "cm2": area, "why": why})
    return out


def sideways(places: list[dict], r: float) -> tuple[float, float]:
    """How far to the left and to the right (degrees) a thing r mm out is seen whole, starting from straight ahead."""
    ring = sorted((p for p in places if abs(p["r"] - r) <= STEP[0] / 2), key=lambda p: abs(p["b"]))
    out = []
    for side in (1, -1):
        good = 0.0
        for p in ring:
            if p["b"] * side > 0:
                if p["why"] == "picture":
                    break
                good = abs(p["b"]) + STEP[1] / 2
        out.append(good)
    return out[0], out[1]


def moved(cam: TableCamera, back: float, left: float, up: float) -> TableCamera:
    """The same camera hung elsewhere (mm), looking the same way."""
    new = copy.deepcopy(cam)
    new.t = -new.R @ (cam.centre + np.array([-back, left, up], float))
    new.from_robot = cam.from_robot             # the desk stays where it is
    return new


def better_place(cam: TableCamera, rig: dict, turns_deg: float) -> tuple[float, float, float] | None:
    """The smallest move of the overhead camera (back towards the arm, to the left, up; mm) that brings everything within reach into the picture. None if it is already, or up to 30 cm do not do it."""
    far = max(float(rig["workspace"].get("far_mm") or 0.0) - 10.0, UPRIGHT)
    edge = [at(r, b) for r in np.linspace(NEAREST + 20, far, 6) for b in np.arange(-min(turns_deg, SIDES), min(turns_deg, SIDES) + 1, 10.0)]
    ways = sorted(((abs(up) + 1.2 * np.hypot(back, left), back, left, up) for up in range(0, 301, 20) for back in range(-100, 121, 20) for left in range(-80, 81, 20)))
    for _, back, left, up in ways:
        new = moved(cam, back, left, up)
        if all(seen_whole(new, p) for p in edge):
            return None if not (back or left or up) else (float(back), float(left), float(up))
    return None


def view_of(cam: TableCamera) -> tuple[float, float, float, float]:
    """What stretch of desk the picture shows along its middle lines: (nearest, farthest) mm in front of the base frame's origin, (left, right) mm."""
    w, h = cam.size
    ends = cam.to_table([[w / 2, h - 1], [w / 2, 0], [0, h / 2], [w - 1, h / 2]])
    if abs(ends[0][0] - ends[1][0]) < abs(ends[0][1] - ends[1][1]):                 # the camera is mounted turned by 90 degrees
        ends = cam.to_table([[0, h / 2], [w - 1, h / 2], [w / 2, h - 1], [w / 2, 0]])
    p = [cam.to_robot(e) for e in ends]
    xs, ys = sorted((p[0][0], p[1][0])), sorted((p[2][1], p[3][1]))
    return xs[0], xs[1], ys[1], ys[0]


def draw(img, cam: TableCamera, places: list[dict], far_mm: float) -> np.ndarray:
    """Green: things may stand here. Orange: only with the hand leaning or towing. Red: within the arm's reach, but not usable."""
    img, tint = img.copy(), img.copy()

    def piece(r, b):
        ring = [(r - STEP[0] / 2, b - STEP[1] / 2), (r + STEP[0] / 2, b - STEP[1] / 2), (r + STEP[0] / 2, b + STEP[1] / 2), (r - STEP[0] / 2, b + STEP[1] / 2)]
        return np.round(cam.project([[*cam.from_robot(at(*p)), 0.0] for p in ring])).astype(np.int32)

    for p in places:
        cv2.fillPoly(tint, [piece(p["r"], p["b"])], (70, 70, 230) if p["why"] else (90, 210, 90) if p["r"] <= UPRIGHT else (60, 170, 255))
    img = cv2.addWeighted(tint, 0.4, img, 0.6, 0)
    for r, colour in ((UPRIGHT, (90, 210, 90)), (far_mm, (60, 170, 255))):
        if r > NEAREST and r <= far_mm:
            pts = cam.project([[*cam.from_robot(at(r, b)), 0.0] for b in np.arange(-SIDES, SIDES + 1, 3.0)])
            cv2.polylines(img, [np.round(pts).astype(np.int32)], False, colour, 2, cv2.LINE_AA)
    for b in (-90, -60, -30, 0, 30, 60, 90):
        u, v = np.round(cam.project([[*cam.from_robot(at(max(far_mm, UPRIGHT) + 22.0, b)), 0.0]])[0]).astype(int)
        cv2.putText(img, f"{abs(b)}" + (" left" if b > 0 else " right" if b < 0 else ""), (int(np.clip(u - 20, 4, cam.size[0] - 80)), int(np.clip(v, 18, cam.size[1] - 8))), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img
