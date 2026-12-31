"""Two looks before letting go: whether the base of the arm has lifted (overhead picture), and whether the ring in the
hand has moved (wrist picture).

The base only stands on the table. When the hand pushes down a bit hard, its front end lifts. The joint readings keep
going down, as if the object were being lowered, although the hand has not moved down.
Force alone cannot tell: joint friction is larger than the force involved. So look at the overhead picture: the two feet
at the front of the base do not move with the arm, so if they move in the picture the base has lifted.
Measured on the real arm: they move less than 0.3 pixels when it has not lifted, and about 2 to 3 pixels at 1 degree of
lift (recordings of 2026-12-25 and 26).

A base that has not lifted does not mean the ring is on: the two fingers hold only the two sides of the ring, so the top
of the post pushing from one side tips the ring over between the fingers while the hand keeps going down.
The wrist camera is mounted on the gripper, so something held firmly stays in the same place in its picture; if it moved,
the ring has tipped or slid in the hand.
"""
from __future__ import annotations

import cv2
import numpy as np

FEET = (((64, 14, 0), (64, 40, 0), (46, 50, 40), (46, 14, 40)), ((64, -14, 0), (64, -40, 0), (46, -50, 40), (46, -14, 40)))     # the two feet, base coordinates in mm
STILL, MOVED, FAR = 0.6, 0.9, 40.0      # less than this many pixels is "not moved"; more than the second is "moved"; beyond the last the track is lost
FLOW = dict(winSize=(21, 21), maxLevel=2, criteria=(3, 40, 0.01))
FACE = (520, 500, 790, 712)             # where the face of a held ring shows with the authors' wrist camera: left, top, right, bottom
SAME, KEPT = 6.0, 0.6                   # below this many pixels a point has not moved (ring tipped under ~5 degrees); this share unmoved means the ring stayed. Real arm: 0.86+ when still, 0.36- when tipped or slid


def _follow(a, b, p, levels=2):
    """How far corner points p moved from picture a to picture b. Returns (movement of each point, whether it was tracked well)."""
    flow = {**FLOW, "maxLevel": levels}
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **flow)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **flow)
    return (q - p)[:, 0], (ok & ok2).ravel().astype(bool), np.abs(back - p).max((1, 2))


def base_shift(before, after, cam) -> float | None:
    """Between two overhead photos, how many pixels the base's feet moved in the direction of tipping back. 0 if not moved, None if it cannot be told. The arm's posture should be about the same in both.

    The arm and its cables hide part of the feet, and those points follow the arm. As long as some patch of points has not moved, the base has not lifted; if it has, they all move down in the picture together.
    """
    mask = np.zeros(before.shape[:2], np.uint8)
    for foot in FEET:
        px = cam.project([[*cam.from_robot(p[:2]), p[2]] for p in foot])
        cv2.fillConvexPoly(mask, cv2.convexHull(np.round(px).astype(np.int32)), 255)
    mask[-4:], mask[:, :4], mask[:, -4:] = 0, 0, 0
    a, b = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in (before, after))
    p = cv2.goodFeaturesToTrack(a, 80, 0.03, 4, mask=mask, blockSize=5)
    if p is None:
        return None
    d, ok, wrong = _follow(a, b, p)
    d = d[ok & (wrong < 0.4)]
    d = d[np.hypot(*d.T) < FAR]
    if len(d) < 6:
        return None
    if np.count_nonzero(np.hypot(*d.T) < STILL) >= max(5, 0.2 * len(d)):
        return 0.0
    down = d[:, 1][d[:, 1] > MOVED]
    return float(np.median(down)) if len(down) >= max(5, 0.5 * len(d)) else None


def ring_kept(before, after, face=FACE) -> bool | None:
    """Between two wrist pictures: True if the held ring stayed where it was, False if it tipped or slid, None if it cannot be told.
    face is the part of the picture where the ring's face shows, see wrist.WristCam."""
    a, b = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in (before, after))
    x0, y0, x1, y1 = face
    mask = np.zeros(a.shape, np.uint8)
    mask[y0:y1, x0:x1] = 255
    p = cv2.goodFeaturesToTrack(a, 60, 0.02, 6, mask=mask, blockSize=5)
    if p is None or len(p) < 8:
        return None
    d, ok, wrong = _follow(a, b, p, 3)
    return bool(np.mean(ok & (wrong < 1.0) & (np.hypot(*d.T) < SAME)) >= KEPT)
