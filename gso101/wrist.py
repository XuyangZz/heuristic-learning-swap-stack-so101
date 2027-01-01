"""Use the wrist camera to look at the ring in the hand: how many degrees it has tipped between the fingers and how
far it has slid; then whether the post really is inside the ring's hole.

The camera is mounted on the gripper, so what a ring held level looks like in its picture can be computed. Real edges
are searched for along that predicted outline, and the ring's position and angle are adjusted until the two coincide,
which measures them. The camera's focal length, position and orientation are cameras.wrist.hand_eye, calibrated with
tools/calibrate_wrist.py.
"""
from __future__ import annotations

import copy
from pathlib import Path

import cv2
import numpy as np

from .kinematics import FIXED_FACE_X, TIP_Z
from .rings import not_mat

_A = np.linspace(0, 2 * np.pi, 48, endpoint=False)
_UNIT = np.c_[np.cos(_A), np.sin(_A)]
# The two fingers, whose edges are ignored, and the face of a held ring towards the camera, as points on the gripper (mm):
# every camera mounting then finds them where it sees them. The fingers are drawn 3 to 9 mm too large, and must be: where a
# ring touches a finger the two edges are one, and with the true shape a level ring was read as tipped.
FINGERS_MM = [np.array(p, float) for p in ([(-32.6, 0, -73.1), (-13.8, 0, -115.8), (-5.5, 0, -113.9), (-2.6, 0, -71.7)],
                                           [(42.3, 0, -110.8), (57.6, 0, -107.4), (52.8, 0, -70.9), (31.2, 0, -70.9)])]
# Their true shape, from the CAD model, 36 mm open; on the authors' arm within 2 mm of the real ones. For a narrow bar, half of which the large ones would hide.
TRUE_FINGERS_MM = [np.array(p, float) for p in ([(-29.1, 0, -73.1), (-16.2, 0, -102.2), (-13.1, 0, -106.1), (-8.2, 0, -105.5), (-7.2, 0, -88.6), (-10.4, 0, -72.4)],
                                                [(30.4, 0, -89.4), (37.1, 0, -106.5), (43.2, 0, -102.8), (47.3, 0, -85.6), (44.8, 0, -72.0), (27.9, 0, -71.8)])]
FACE_MM = np.array([(-9.0, 15, -91.1), (23.6, 15, -89.0), (18.4, 15, -59.9), (-4.4, 15, -60.6)])
ROUNDS = ((30, 6.0), (15, 3.0), (7, 1.5))       # per round: search for edges this many pixels either side of the outline, and above what error a point is an outlier
STARTS = ((0, 0), (-6, 0), (6, 0), (0, 25), (0, -25))           # where to start: mm off sideways and degrees tipped. Far off or badly tipped, starting from the nominal pose misses the edges
LOOSE = np.array([5.0, 2.0, 12.0])              # sideways mm, up-down mm, tip angle: roughly how far from "held level" it can be; used to stabilise the result
SHIFTS = ((0, 0), (-35, 0), (35, 0), (0, -35), (0, 35))        # where to start looking for the outline in the grip picture, px from where it is drawn
SLACK = np.array([40.0, 40.0])                  # how far off (px) a wrist calibration can be this near the lens: real arm 2026-12-30, 45 px
ANCHOR, FARTHEST = 0.5, 70.0                    # believe the offset only if the grip picture then measures this well (real arm 0.83-0.9) and it is no more px than this: a picture taken before the fingers closed gave a confident 81 px


class WristCam:
    def __init__(self, p: dict):
        self.f, self.centre = float(p["focal_px"]), np.array(p["centre_px"], float)
        self.k1, self.k2 = float(p["distortion"]), float(p.get("distortion2", 0.0))     # radial: 1 + k1 r^2 + k2 r^4
        self.at, self.turn = np.array(p["at_mm"], float), cv2.Rodrigues(np.array(p["turn"], float))[0]
        self._mark()

    def moved(self, by) -> "WristCam":
        """The same camera with its picture centre moved by (du, dv) px."""
        other = copy.copy(self)
        other.centre = self.centre + by
        other._mark()
        return other

    def _mark(self):
        self.fingers = [self.project(f).astype(np.float32) for f in FINGERS_MM]
        face = self.project(FACE_MM)
        self.face = tuple(int(v) for v in np.round(np.clip(np.r_[face.min(0), face.max(0)], 0, [1279, 719] * 2)))   # left, top, right, bottom

    def project(self, p) -> np.ndarray:
        """Points in the gripper frame (mm) to pixels."""
        return self.pixels((np.atleast_2d(p) - self.at) @ self.turn.T)

    def pixels(self, q) -> np.ndarray:
        """Points in camera coordinates (mm) to pixels."""
        u = q[..., :2] / np.maximum(q[..., 2:], 1.0)
        r2 = (u**2).sum(-1, keepdims=True)
        return u * (1 + self.k1 * r2 + self.k2 * r2**2) * self.f + self.centre

    def outline(self, ring, tip_mm, v) -> list[np.ndarray]:
        """The ring's outer outline and the mouth of its hole in the picture, as two convex polygons. v = (sideways mm, mm slid towards the wrist, degrees tipped about the line joining the two fingertips)."""
        a, x0 = np.radians(v[2]), FIXED_FACE_X + ring.outer / 2
        grip = min(ring.height, 16.0) / 2                       # where the finger pads hold the ring: this high above its bottom; it tips about that line
        c, s, out = np.cos(a), np.sin(a), []
        for circles in (((0, ring.outer), (ring.height, ring.outer)), ((ring.height, ring.hole),)):
            p = np.vstack([np.c_[_UNIT * d / 2, np.full(len(_UNIT), z - grip)] for z, d in circles])
            p = np.c_[p[:, 0] + x0, p[:, 1] * c - p[:, 2] * s + v[0], p[:, 1] * s + p[:, 2] * c + TIP_Z - tip_mm + grip + v[1]]
            u = self.project(p)
            out.append(u[cv2.convexHull(u.astype(np.float32), returnPoints=False)[:, 0]])
        return out


def _walk(hull, n=48):
    """Sample points evenly along a convex polygon, with outward normals."""
    d = np.roll(hull, -1, 0) - hull
    size = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
    s, t = np.r_[0, np.cumsum(size)], np.linspace(0, size.sum(), n, endpoint=False)
    i = np.clip(np.searchsorted(s, t, "right") - 1, 0, len(hull) - 1)
    d = d[i] / size[i, None]
    p, m = hull[i] + d * (t - s[i])[:, None], np.c_[d[:, 1], -d[:, 0]]
    return p, m * np.sign(((p - hull.mean(0)) * m).sum(1))[:, None]


def _search(img, p, n, reach, sign, least):
    """From p, search reach pixels both ways along the normal for the clearest edge. sign = -1 means bright inside, dark outside. Returns (points on the edges, whether each was found)."""
    t = np.arange(-reach, reach + 1.0)
    at = (p[:, None] + n[:, None] * t[None, :, None]).astype(np.float32)
    v = cv2.remap(img, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    g = sign * (v[:, 2:] - v[:, :-2])
    k = g.argmax(1)
    q = p + n * t[1 + k][:, None]
    h, w = img.shape
    return q, (g.max(1) > least) & (k > 0) & (k < g.shape[1] - 1) & (q > 4).all(1) & (q[:, 0] < w - 5) & (q[:, 1] < h - 6)


def _inside(hull, p):
    """Distance from each point to the edge of a convex polygon, positive inside."""
    d = np.roll(hull, -1, 0) - hull
    m = np.c_[-d[:, 1], d[:, 0]] / np.maximum(np.linalg.norm(d, axis=1), 1e-6)[:, None]
    m *= np.sign(((hull.mean(0) - hull) * m).sum(1))[:, None]
    return ((p[:, None] - hull[None]) * m[None]).sum(2).min(1)


def _channels(image) -> list[np.ndarray]:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    return [cv2.GaussianBlur(lab[..., k], (5, 5), 0).astype(np.float32) for k in (1, 0)]          # colour for the outer outline (the mat is green), brightness for the mouth of the hole


def anchored(cam: WristCam, image, ring, tip_mm: float, side_mm: float = 0.0) -> WristCam:
    """cam as it sees this ring, from the picture taken just after gripping it off the table. The ring is then known to be level where the grip put it, so any offset between its outline and where cam draws it is cam's own error. Returns cam with its picture centre moved by that offset, or cam itself if the outline is not clearly found.

    A wrist calibration is a few mm off that near, enough that no angle can be measured afterwards (real arm 2026-12-30: 45 px, outline match 0.07, and a level ring going onto the post was taken for a crooked one).
    """
    channels, hulls = _channels(image), cam.outline(ring, tip_mm, np.array([side_mm, 0.0, 0.0]))
    best, shift = -1.0, np.zeros(2)
    for start in SHIFTS:
        d = np.array(start, float)
        for reach, soft in ROUNDS:
            found = []
            for i, (hull, sign, edge) in enumerate(zip(hulls, (-1, 1), (3.0, 6.0))):
                p, n = _walk(hull + d)
                q, ok = _search(channels[i], p, n, reach, sign, edge)
                ok &= np.array([all(cv2.pointPolygonTest((f + d).astype(np.float32), (float(x), float(y)), True) < -6 for f in cam.fingers) for x, y in q])
                found.append(q[ok])

            def error(v):
                return np.concatenate([_inside(h + v, q) for h, q in zip(hulls, found) if len(q)] or [np.zeros(0)])

            d = _fit(error, d, np.zeros(2), SLACK, soft)
        match = float(np.count_nonzero(np.abs(error(d)) < 2.5)) / 60
        if match > best + 0.05:
            best, shift = match, d
        if match > 0.6:
            break
    moved = cam.moved(shift)
    return moved if np.abs(shift).max() <= FARTHEST and ring_in_hand(moved, image, ring, tip_mm, side_mm)[2] >= ANCHOR else cam


def ring_in_hand(cam: WristCam, image, ring, tip_mm: float, side_mm: float = 0.0):
    """Returns (degrees tipped, mm slid towards the wrist, how well the outline matches 0-1, mm off sideways). For a ring held level the first two are close to 0. side_mm is the sideways offset the program assumes."""
    channels = _channels(image)
    best = None
    zero = np.array([side_mm, 0.0, 0.0])
    for side, turn in STARTS:
        v = zero + [side, 0, turn]
        for reach, soft in ROUNDS:
            found = []
            for i, (hull, sign, least) in enumerate(zip(cam.outline(ring, tip_mm, v), (-1, 1), (3.0, 6.0))):
                p, n = _walk(hull)
                q, ok = _search(channels[i], p, n, reach, sign, least)
                ok &= np.array([all(cv2.pointPolygonTest(f, (float(x), float(y)), True) < -6 for f in cam.fingers) for x, y in q])
                found.append(q[ok])

            def error(v):
                return np.concatenate([_inside(h, q) for h, q in zip(cam.outline(ring, tip_mm, v), found) if len(q)] or [np.zeros(0)])

            v = _fit(error, v, zero, LOOSE, soft)
        seen = np.concatenate([_inside(h, q) for h, q in zip(cam.outline(ring, tip_mm, v), found) if len(q)] or [np.zeros(0)])
        match = float(np.count_nonzero(np.abs(seen) < 2.5)) / 60
        if best is None or match > best[2] + 0.05:
            best = (float(v[2]), float(v[1]), min(match, 1.0), float(v[0]))
        if match > 0.4 and abs(v[2]) < 8 and abs(v[1]) < 3:     # clearly still level, no need to try more. Each start takes about 0.1 s while the hand stands waiting
            break
    return best


def _fit(error, x, zero, loose, soft, rounds=10):
    """Robust least squares: outlying edges do not affect the result. loose is how far from zero each quantity can roughly be.
    When only the far edge is visible, a sideways offset and an up-down slide look alike; loose decides which is likelier."""
    step = loose / 50

    def cost(e, x):
        return float((np.sqrt(1 + (e / soft)**2) - 1).sum() + (((x - zero) / loose)**2).sum() / 2)

    e = error(x)
    now = cost(e, x)
    for _ in range(rounds):
        J = np.stack([(error(x + d) - error(x - d)) / 2 / s for d, s in zip(np.diag(step), step)], 1) / soft
        w = 1 / np.sqrt(1 + (e / soft)**2)
        H = (J * w[:, None]).T @ J + np.diag(1 / loose**2)
        d = np.linalg.solve(H, -(J * w[:, None]).T @ (e / soft) - (x - zero) / loose**2)
        for _ in range(5):
            e2 = error(x + d)
            then = cost(e2, x + d)
            if then < now:
                break
            d = d / 3
        else:
            break
        small = (np.abs(d) < loose / 100).all()
        x, e, now = x + d, e2, then
        if small:
            break
    return x


TURNS, SLIDES, SIDES = np.arange(-60.0, 61.0, 5.0), (-4.0, -2.0, 0.0, 2.0), (-3.0, -1.5, 0.0, 1.5, 3.0)       # the angles, up-down slides and sideways offsets tried one by one
_TRIES = {}


def _tries(cam, ring, tip_mm: float):
    """Outline points and normals for every angle and position, computed once and kept."""
    key = (id(cam), ring, round(tip_mm))
    if key not in _TRIES:
        at = [(turn, slid, side) for turn in TURNS for slid in SLIDES for side in SIDES]
        outer, hole = zip(*[[_walk(h, 72) for h in cam.outline(ring, tip_mm, np.array([side, slid, turn]))] for turn, slid, side in at])
        length = np.array([np.linalg.norm(np.diff(p, axis=0, append=p[:1]), axis=1).sum() for p, _ in hole])
        _TRIES[key] = np.array(at), *(np.array([[a[k] for a in part] for k in (0, 1)], np.float32) for part in (outer, hole)), length
    return _TRIES[key]


def ring_turned(cam: WristCam, image, ring, tip_mm: float) -> tuple[float, float]:
    """How many degrees the held ring has tipped: draw it at every angle and see at which one the outline has the clearest
    edges. Returns (degrees tipped, how much clearer than untipped); trust it only if the latter is 0.1 or more.

    ring_in_hand fine-tunes from the level pose. A flat ring has few edges, and right in front of the white base it may
    miss even a thirty degree tip (on 2026-12-27 the real arm let go wrongly twice for this reason).
    """
    lab = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2LAB), (0, 0), 1.6).astype(np.float32)
    at, outer, hole, length = _tries(cam, ring, tip_mm)
    h, w = lab.shape[:2]

    def slope(channel, part):
        """How fast the picture changes along the normals."""
        (p, n), g = part, [cv2.remap(cv2.Sobel(lab[..., channel], cv2.CV_32F, *d, ksize=3) / 8, part[0][..., 0], part[0][..., 1], cv2.INTER_LINEAR) for d in ((1, 0), (0, 1))]
        return g[0] * n[..., 0] + g[1] * n[..., 1]

    fingers = np.zeros((h, w), np.uint8)
    for f in cam.fingers:
        cv2.fillPoly(fingers, [np.round(f).astype(np.int32)], 1)
    fingers = cv2.dilate(fingers, np.ones((13, 13), np.uint8))
    p, n = outer
    x, y = np.round(p[..., 0]).astype(int), np.round(p[..., 1]).astype(int)
    seen = (n[..., 1] > 0.45) & (x > 3) & (x < w - 4) & (y > 3) & (y < h - 4)           # the outer outline on the palm side: beyond it is the green mat, the clearest edge
    seen &= fingers[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)] == 0
    low = (np.clip(-slope(1, outer), 0, 2.0) / 2 * seen).sum(1) / np.maximum(seen.sum(1), 6)
    rim = (np.clip(np.abs(slope(0, hole)), 0, 3.0) / 3).mean(1) * np.minimum(length / 200, 1.0)
    score = low + rim
    k, flat = int(score.argmax()), np.abs(at[:, 0]) <= 10
    return float(at[k, 0]), float(score[k] - score[flat].max())


class TurnedRing:
    """Whether the flat ring in the hand has tipped, and to which side. Real arm only: two small classifiers trained on
    wrist recordings from the night of 2026-12-27 (1517 level frames, 314 tipped right, 166 tipped left), almost
    entirely correct on recordings they had not seen.

    With something else white behind the ring (the base, a tall ring), measuring along the outline goes wrong, and both
    kinds of error happened: a tip reported that was not there, and a tip missed. A held ring is always in the same place
    in the picture, so looking directly at the light-dark edges of that patch works.
    Simulated pictures do not look like real ones, so simulation cannot use this and measures along the outline
    (ring_turned)."""
    BOX, SIZE = (np.s_[430:718], np.s_[480:860]), (80, 64)
    RIGHT, LEFT = -35.0, 65.0           # only tells which side, with a rough angle: lifted on the right it is always 30-40 degrees, on the left it jumps to 60-70

    def __init__(self, path=Path(__file__).with_name("ring_turned.npz")):
        with np.load(path) as d:
            self.sides = [(turn, d[k + "_weights"], d[k + "_mean"], float(d[k + "_middle"])) for k, turn in (("right", self.RIGHT), ("left", self.LEFT))]
        self.hog = cv2.HOGDescriptor(self.SIZE, (16, 16), (8, 8), (8, 8), 9)
        self.scores = (0.0, 0.0)        # from the last look: confidence of tipped right / left, above 0 means tipped. In training all level ones were below -0.34, all tipped ones above 0.72

    def __call__(self, image) -> float:
        """Degrees tipped (roughly): 0 is level, negative means the right side is up, positive the left side."""
        look = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[self.BOX], self.SIZE, interpolation=cv2.INTER_AREA)
        x = self.hog.compute(look).ravel()
        self.scores = tuple(float((x - mean) @ weights) - middle for _, weights, mean, middle in self.sides)
        k = int(np.argmax(self.scores))
        return self.sides[k][0] if self.scores[k] > 0 else 0.0


PEG_LOOSE = np.array([12.0, 12.0, 6.0, 6.0])                    # roughly how far in mm the post can be from straight below (closing direction, sideways), and how many degrees it leans those ways


def _peg_outline(cam, pose, parts, on, under, v) -> list[np.ndarray]:
    """Outlines of the base, the rings already on it, and the post in the picture. under is the point on the table straight below the ring, v = (offset along the closing direction, sideways offset mm, degrees of lean those two ways)."""
    turn, at = pose
    lean = np.hypot(v[2], v[3])
    axis = turn @ np.array([-v[3], v[2], 0.0]) / max(lean, 1e-9)
    tilt = cv2.Rodrigues(axis * np.radians(lean))[0]
    foot = under + turn[:, 0] * v[0] + turn[:, 1] * v[1]
    foot[2] = under[2] + parts.base / 2 * np.sin(np.radians(lean))                  # when leaning it rests on the edge of its bottom
    out = []
    for low, high, z0, z1, _ in [*parts.solids(on), (parts.post, parts.post, parts.base_height, parts.top, 0.0)]:
        p = np.vstack([np.c_[_UNIT * low / 2, np.full(len(_UNIT), z0)], np.c_[_UNIT * high / 2, np.full(len(_UNIT), z1)]])
        u = cam.project((foot + p @ tilt.T - at) @ turn)
        out.append(u[cv2.convexHull(u.astype(np.float32), returnPoints=False)[:, 0]])
    return out


def post_beside(cam: WristCam, image, parts, on, name: str, tip_mm: float, held, pose, desk: float):
    """How far the top of the post is from the ring's axis. Returns (closing direction mm, sideways mm, how well the outline matches 0-1). With the post inside the hole both are close to 0; outside the ring they are a dozen millimetres or more.

    held = (sideways, slid, tipped), see ring_in_hand; pose is (rotation matrix, origin) of the gripper frame; desk is the height of the table straight below the ring. The hand must be vertical.
    """
    a = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[..., 1], (5, 5), 0).astype(np.float32)
    turn, at = pose
    ring = parts.rings[name]
    low = at + turn @ np.array([FIXED_FACE_X + ring.outer / 2, held[0], TIP_Z - tip_mm + held[1]])       # centre of the ring's bottom
    under, cover = np.array([low[0], low[1], desk]), cam.outline(ring, tip_mm, held)[0].astype(np.float32)
    zero, best = np.zeros(4), None
    for start in ((0, 0), (10, 0), (-10, 0), (0, 10), (0, -10)):
        v = np.array([*start, 0.0, 0.0])
        for reach, soft in ((24, 6.0), (12, 3.0), (6, 1.5)):
            hulls, found = _peg_outline(cam, pose, parts, on, under, v), []
            for i, hull in enumerate(hulls):
                p, n = _walk(hull, 40)
                q, ok = _search(a, p, n, reach, -1, 3.0)
                ok &= np.array([cv2.pointPolygonTest(cover, (float(x), float(y)), True) < -5 and all(cv2.pointPolygonTest(f, (float(x), float(y)), True) < -6 for f in cam.fingers) for x, y in q])
                for j, other in enumerate(hulls):
                    if j != i:
                        ok &= _inside(other, q) < -4                                # edges where one hides the other do not count
                found.append(q[ok])

            def error(v):
                return np.concatenate([_inside(h, q) for h, q in zip(_peg_outline(cam, pose, parts, on, under, v), found) if len(q)] or [np.zeros(0)])

            if sum(map(len, found)) < 10:
                break
            v = _fit(error, v, zero, PEG_LOOSE, soft)
        else:
            seen = error(v)
            match = min(float(np.count_nonzero(np.abs(seen) < 2.5)) / 45, 1.0)
            high = low[2] - desk + 2.0                          # at the height of the ring's bottom, how far the post's axis is from the ring's axis
            off = v[:2] + high * np.tan(np.radians(v[2:]))
            if best is None or match > best[2] + 0.05:
                best = (float(off[0]), float(off[1]), match)
            if match > 0.7 and np.hypot(*off) < 6:
                break
    return best or (0.0, 0.0, 0.0)


def _upright_outline(cam, pose, solids, foot) -> list[np.ndarray]:
    """Outlines in the picture of a standing object (a stack of truncated cones). foot is the centre of its bottom face in robot coordinates."""
    (turn, at), out = pose, []
    for low, high, z0, z1, _ in solids:
        p = np.vstack([np.c_[_UNIT * low / 2, np.full(len(_UNIT), z0)], np.c_[_UNIT * high / 2, np.full(len(_UNIT), z1)]])
        u = cam.project((foot + p - at) @ turn)
        out.append(u[cv2.convexHull(u.astype(np.float32), returnPoints=False)[:, 0]])
    return out


NEAR_GUESS, LEAN = np.array([8.0, 8.0]), 2.0         # roughly how far it can be from where the photo says (mm), and how many degrees the hand may lean that the joints do not show: on the real arm some 2 to the side
PLAIN = 0.6                                          # matched this well without such a lean, it is not looked for (stack.SURE trusts it then): it makes the place a little less certain


def standing_seen(cam: WristCam, image, solids, cover, pose, guess, desk: float):
    """Measure where something standing on the table (a ring, or the post with rings on it) is, from the wrist picture. Returns (xy of the bottom centre in robot coordinates, how well the outline matches 0-1).

    solids: see Parts.solids. cover is the outline of the held ring in this picture (edges it hides do not count), None when the hand is empty. guess is the rough position from the overhead photo.
    pose is (rotation matrix, origin) of the gripper frame; any tilt is fine but the hand must be still for the picture. On the real arm it agrees with the overhead photo to within 1 mm (2026-12-27).
    """
    spot, match = _standing(cam, image, solids, cover, pose, guess, desk)
    if match >= PLAIN:
        return spot, match
    other = _standing(cam, image, solids, cover, pose, guess, desk, (LEAN, LEAN))
    return other if other[1] > match + 0.05 else (spot, match)


def _standing(cam, image, solids, cover, pose, guess, desk, lean=()):
    h, w = image.shape[:2]
    a = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[..., 1], (5, 5), 0).astype(np.float32)
    guess, loose, best = np.asarray(guess, float)[:2], np.r_[NEAR_GUESS, lean], None
    (turn, at), foot = pose, np.array([*guess, desk])

    def outline(v):
        tilt = cv2.Rodrigues(np.radians([v[2], v[3], 0.0]))[0] if lean else np.eye(3)
        return _upright_outline(cam, (tilt @ turn, foot + tilt @ (at - foot)), solids, foot + [v[0], v[1], 0.0])

    for start in ((0, 0), (7, 0), (-7, 0), (0, 7), (0, -7)):
        v = np.array([*start, *np.zeros(len(lean))])
        for reach, soft in ((26, 6.0), (13, 3.0), (6, 1.5)):
            hulls, found, asked = outline(v), [], 0
            for i, hull in enumerate(hulls):
                p, n = _walk(hull, 48)
                free = (p[:, 0] > 8) & (p[:, 0] < w - 8) & (p[:, 1] > 8) & (p[:, 1] < h - 8)
                free &= np.array([(cover is None or cv2.pointPolygonTest(cover, (float(x), float(y)), True) < -5) and all(cv2.pointPolygonTest(f, (float(x), float(y)), True) < -6 for f in cam.fingers) for x, y in p])
                for j, other in enumerate(hulls):
                    if j != i:
                        free &= _inside(other, p) < -4                          # edges where one hides the other do not count
                asked += int(free.sum())
                q, ok = _search(a, p, n, reach, -1, 3.0)
                found.append(q[ok & free])

            def error(v):
                return np.concatenate([_inside(k, q) for k, q in zip(outline(v), found) if len(q)] or [np.zeros(0)])

            if sum(map(len, found)) < 14:
                break
            v = _fit(error, v, np.zeros(len(loose)), loose, soft)
        else:
            seen = error(v)
            match = float(np.count_nonzero(np.abs(seen) < 2.5)) / max(asked, 24)
            if best is None or match > best[1] + 0.05:
                best = (guess + v[:2], min(match, 1.0))
            if match > 0.8:
                break
    return best or (guess, 0.0)


def hanging_below(cam: WristCam, image, ring, tip_mm: float, held) -> float:
    """With the ring lifted in the air, how much of the area just below its bottom is white (0-1). With nothing underneath it is all the green of the mat, close to 0; if the post came up with it, close to 1."""
    hull = cam.outline(ring, tip_mm, held)[0]
    p, n = _walk(hull, 72)
    far = (n[:, 1] < -0.75) & (p[:, 1] > 60)                    # the upper part of the picture is the table, the end where the ring's bottom is
    if not far.any():
        return 0.0
    white = not_mat(image)
    at = np.concatenate([p[far] + n[far] * k for k in range(10, 34, 4)]).round().astype(int)
    h, w = white.shape
    at = at[(at[:, 0] >= 0) & (at[:, 0] < w) & (at[:, 1] >= 0) & (at[:, 1] < h)]
    return float(white[at[:, 1], at[:, 0]].mean()) if len(at) else 0.0
