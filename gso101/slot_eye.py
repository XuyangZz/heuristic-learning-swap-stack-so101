"""Use the wrist camera to see how far off the held bar is from the slot below.

The dimensions of the bar and the box are known, so their outlines in the picture can be computed. A rough estimate comes
from the joint readings; then real edges are searched for along the outlines, shifted and turned until they coincide,
which gives the positions of the bar and of the box relative to the camera. Both are in one picture at similar distances,
so a slightly wrong focal length hardly affects "how far off".

The arm leans a degree or two more than the joints say, so the rough estimate can be several millimetres off and edges are
easily confused: the short side of a slot mouth is exactly 5 mm from the short side of the box. So calibrate once right
after gripping (calibrate):
then the bar still stands in the slot and the offset between the two is known; if it does not match, something was
recognised wrongly.

All coordinates are camera coordinates (mm). The box and the bar are each a (rotation, translation), origin at the centre
of the top face, x along the long side towards the camera end, z up.
"""
from __future__ import annotations

import cv2
import numpy as np

from .kinematics import TIP_Z, grasp_point
from .slots import Slots
from .wrist import TRUE_FINGERS_MM, WristCam

ROUNDS = ((30, 8.0), (16, 4.0), (9, 2.0), (6, 1.2))         # per round: search for edges this many pixels either side of the outline, and above what error a point is an outlier
NEAR = ((9, 2.5), (7, 1.5), (5, 1.0))                       # the rough position is known, search only nearby
STEP = np.array([0.002, 0.002, 0.002, 0.1, 0.1, 0.1])       # radians to turn and mm to move when taking derivatives
LOOSE = np.array([0.1, 0.1, 0.1, 8.0, 8.0, 8.0])            # roughly how far off the starting point can be (radians, mm), used to stabilise the result
LEAST = 5.0                                                 # the two sides must differ in colour by at least this much to count as an edge
CLOSE = 1.6                                                 # within this many pixels of the real edge counts as matched
SEEN = 0.6                                                  # an outline matched this well counts as seen clearly
SURE = 0.77                                                 # trust the bar's bottom edge only at this match. Real photos: 0.79 or more when right, under 0.75 when wrong
FROM_ABOVE = (0.8, SEEN)                                     # looking down before gripping only the box has to be right, so it must fit better; the bar, often half in the shadow of the hand, need only agree with it
GOOD = 0.87                                                 # matched this well, no need to try further angles
PITCHES = ((0, (0, -3, 3, -6, 6)), (-4, (0, -3, 3)), (4, (0, -3, 3)))      # angles to start from when looking for the bar's bottom edge: degrees front-back, (degrees of sideways tilt)
GRIP = 7.5                                                  # the fingers hold the bar this many mm below its top face; it turns about this point
SPAN = (12.0, 9.0, 1.5)                                     # when in doubt, search this far around the rough position: along the box, across it, step in mm
FAR = 7.0                                                   # the box cannot move this many mm at once; anything further is usually a confused edge


def _rot(v):
    return cv2.Rodrigues(np.asarray(v, float))[0]


def _rect(cx, cy, l, w):
    c = [(cx + sx * l / 2, cy + sy * w / 2, 0.0) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return [(c[i], c[(i + 1) % 4]) for i in range(4)]


def _block(l, w, h, eye):
    """Edges of a cuboid that the camera can see. Origin at the centre of the top face, eye is the camera in the object's frame. Of the bottom edges only those facing the camera."""
    out, down = _rect(0, 0, l, w), np.array([0, 0, -float(h)])
    for (a, b), n in zip(_rect(0, 0, l, w), ((0, -1), (1, 0), (0, 1), (-1, 0))):
        if np.dot(eye[:2], n) > (w if n[1] else l) / 2 + 2:            # this side face is towards the camera
            out += [(a, a + down), (b, b + down), (a + down, b + down)]
    return out


WIDE = ((34, 14.0), (20, 8.0), (11, 4.0), (6, 2.0), (4, 1.5))               # looking for the whole box from a hand that leans far out, where it may be a centimetre from where photo and joints put it
LOOSER = np.r_[np.radians([6.0, 6.0, 6.0]), 14.0, 14.0, 14.0]
DARKER = 7.0                    # an empty slot is at least this much darker inside than one with the bar in it


class SlotEye:
    def __init__(self, cam: WristCam, geo: Slots, desk: WristCam | None = None):
        """cam is the calibration for looking at things in the hand, desk for things on the table: in the air the hand is a degree or two crooked, which the joint readings do not show; it does not matter for the nearby bar but is a few mm on the box on the table. Without desk, cam serves for both."""
        self.cam, self.geo, self.desk = cam, geo, desk or cam
        self.fingers = [cam.project(f).astype(np.float32) for f in TRUE_FINGERS_MM]
        self.fix = np.eye(3), np.zeros(3)               # how far the camera really sits from where calibration says (rotation and translation in camera coordinates), measured in calibrate

    def pixels(self, x):
        """Points in camera coordinates (mm) to pixels."""
        return self.cam.pixels(x)

    def _seen(self, r, p, cam: WristCam):
        """Orientation and position in hand coordinates, converted to camera coordinates."""
        turn, move = self.fix
        return turn @ cam.turn @ r, turn @ (cam.turn @ (p - cam.at)) + move

    def held(self, tip_mm: float):
        """Rough position of the level bar in camera coordinates. tip_mm is how high the fingertips are above the table when it is fully in. Returns (rotation, translation), x along the long side towards the camera end, origin at the centre of the top face."""
        top = np.array([grasp_point(self.geo.bar[1])[0], 0.0, TIP_Z + self.geo.box[2] + self.geo.proud - tip_mm])
        return self._seen(np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]), top, self.cam)

    def box(self, r_hand, p_hand, centre, yaw):
        """Rough position of the box in camera coordinates. centre is the centre of the box top (mm, robot coordinates), yaw the heading of the long side (radians)."""
        c, s = np.cos(yaw), np.sin(yaw)
        r = r_hand.T @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        if r[1, 0] < 0:                                                 # it looks the same turned half round; take the one with x towards the camera end (the hand's +y)
            r = r @ np.diag([-1.0, -1.0, 1.0])
        return self._seen(r, r_hand.T @ (np.asarray(centre, float) - p_hand), self.desk)

    def _hull(self, size, r, t, grow=6.0):
        l, w, h = size
        c = np.array([(sx * l / 2, sy * w / 2, z) for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, -h)])
        u = self.pixels(c @ r.T + t).astype(np.float32)
        hull = cv2.convexHull(u)[:, 0]
        m = hull.mean(0)
        return (m + (hull - m) * (1 + grow / np.maximum(np.linalg.norm(hull - m, axis=1, keepdims=True), 1))).astype(np.float32)

    def fit(self, img, lines, r, t, masks, rounds=ROUNDS, loose=LOOSE, skip=None):
        """Fit lines (segments in object coordinates) to edges in the picture. skip is an image whose non-zero parts are edges of other things and do not count. Returns (rotation, translation, share matched)."""
        p, d = [], []
        for a, b in lines:
            a, b = np.array(a, float), np.array(b, float)
            size = np.linalg.norm(b - a)
            k = max(4, int(size / 1.5))
            p.append(a + (b - a) * np.linspace(0.05, 0.95, k)[:, None])
            d.append(np.repeat([(b - a) / size], k, 0))
        p, d, x = np.vstack(p), np.vstack(d), np.zeros(6)
        h, w = img.shape[:2]

        def place(x, q):
            return q @ (_rot(x[:3]) @ r).T + t + x[3:]

        def open_(u):                                                    # not hidden by the fingers or the bar, and inside the picture
            ok = (u > 6).all(1) & (u[:, 0] < w - 7) & (u[:, 1] < h - 7)
            for m in masks:
                ok &= np.array([cv2.pointPolygonTest(m, (float(a), float(b)), False) < 0 for a, b in u])
            return ok

        near = shown = np.zeros(len(p), bool)
        for reach, soft in rounds:
            u = self.pixels(place(x, p))
            v = self.pixels(place(x, p + d * 0.5)) - u
            n = np.c_[-v[:, 1], v[:, 0]] / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
            s = np.arange(-reach - 2, reach + 2.5, 0.5)
            at = (u[:, None] + n[:, None] * s[None, :, None]).astype(np.float32)
            c = cv2.remap(img, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            g = np.linalg.norm(c[:, 5:] - c[:, :-5], axis=2)             # how much the colour changes over 2.5 pixels
            mid = s[:-5] + 1.25
            if skip is not None:
                other = cv2.remap(skip, at[:, 2:-3, 0], at[:, 2:-3, 1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
                g = np.where(other > 0, 0.0, g)
            best = (g * np.exp(-0.5 * (mid / (0.6 * reach))**2)).argmax(1)
            shown = open_(u)
            ok = shown & (g[np.arange(len(p)), best] > LEAST) & (best > 0) & (best < len(mid) - 1)
            if ok.sum() < 12:
                return r, t, 0.0
            goal = (u + n * mid[best][:, None])[ok]

            def miss(x):
                return ((self.pixels(place(x, p[ok])) - goal) * n[ok]).sum(1)

            for _ in range(5):
                e = miss(x)
                J = np.stack([(miss(x + dx) - miss(x - dx)) / 2 / st for dx, st in zip(np.diag(STEP), STEP)], 1)
                wt = 1 / (1 + (e / soft)**2)
                move = np.linalg.solve((J * wt[:, None]).T @ J + np.diag(9.0 / loose**2), -(J * wt[:, None]).T @ e - 9.0 * x / loose**2)
                x = x + move
                if (np.abs(move) < STEP / 5).all():
                    break
            near = np.zeros(len(p), bool)
            near[ok] = np.abs(miss(x)) < CLOSE
        return _rot(x[:3]) @ r, t + x[3:], float(near.sum() / max(shown.sum(), 1))

    @staticmethod
    def paint(image):
        """Convert so that colour differences stand out: white and the green mat end up further apart."""
        return cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2LAB), (3, 3), 0).astype(np.float32) * np.array([1.0, 2.0, 2.0], np.float32)

    def _box_lines(self, r, t, y_slot):
        l, w, _ = self.geo.slot
        return _block(*self.geo.box, -r.T @ t) + _rect(0, -y_slot, l, w) + [_rect(0, y_slot, l, w)[1]]

    def _guess(self, lab, r, t, bar, y_slot: float, most: int = 4):
        """When the rough position is off by several millimetres, search coarsely first: shift the whole outline around nearby and see where it is closest to the edges in the picture. Returns the few likeliest (rotation, translation)."""
        g = np.zeros(lab.shape[:2], np.uint8)
        for c in range(3):
            g |= cv2.Canny(np.clip(lab[..., c], 0, 255).astype(np.uint8), 20, 50)
        away = np.minimum(cv2.distanceTransform(255 - g, cv2.DIST_L2, 3), 8.0)
        p = np.vstack([np.asarray(a, float) + (np.asarray(b, float) - a) * np.linspace(0.05, 0.95, 8)[:, None] for a, b in self._box_lines(r, t, y_slot)])
        hidden = np.zeros_like(g)
        for m in (*self.fingers, self._hull(self.geo.bar, *bar, 8.0)):
            cv2.fillConvexPoly(hidden, np.round(m).astype(np.int32), 1)
        h, w = g.shape
        far, wide, step = SPAN
        shift = np.array([(x, y, z) for z in (-4.0, 0.0, 4.0) for x in np.arange(-far, far + 0.1, step) for y in np.arange(-wide, wide + 0.1, step)])
        best = []
        for turn in np.radians((-3.0, 0.0, 3.0)):
            q = r @ _rot([0, 0, turn])
            u = np.round(self.pixels((p @ q.T)[None] + (t + shift @ q.T)[:, None])).astype(int)
            ok = (u[..., 0] > 6) & (u[..., 0] < w - 7) & (u[..., 1] > 6) & (u[..., 1] < h - 7)
            x, y = np.clip(u[..., 0], 0, w - 1), np.clip(u[..., 1], 0, h - 1)
            ok &= hidden[y, x] == 0
            score = np.where(ok, away[y, x], 5.0).mean(1)
            best += [(float(v), q, t + q @ d, d) for v, d in zip(score, shift)]
        out = []
        for v, q, at, d in sorted(best, key=lambda b: b[0]):
            if all(np.hypot(*(d - e)[:2]) > 2.5 for *_, e in out):
                out.append((v, q, at, d))
            if len(out) == most:
                break
        return [(q, at) for _, q, at, _ in out]

    def _pair(self, lab, r, t, y_slot: float, box_least: float = SEEN, bar_least: float = SURE):
        """Find the box, and the bar standing in it, from this rough box position; it counts only if both are seen this well and agree.
        Returns (how sure, box rotation, translation, mm the bar is off along the slot, the bar's (rotation, translation)); how sure is 0 if not clear."""
        up = [0.0, y_slot, self.geo.proud]
        r, t, match = self.find_box(lab, r, t, (r, r @ up + t), y_slot)
        hold, top, clear = self.find_bar(lab, r, r @ up + t)
        x, y, z = r.T @ (top - t) - up
        fits = abs(x) < self.geo.end_gap + 0.8 and abs(y) < self.geo.side_gap + 0.8 and abs(z) < 2.0
        return match + clear if fits and match > box_least and clear > bar_least else 0.0, r, t, x, (hold, top)

    def calibrate(self, lab, r_hand, p_hand, centre, yaw: float, tip_mm: float, y_slot: float):
        """Right after gripping, the bar still stands in the slot: find the bar and the box together; it counts only if the two agree, and this also measures how crooked the camera sits.

        Returns (box rotation, translation, mm the bar is off along the slot in box coordinates, the bar's (rotation, translation)), None if it cannot see clearly.
        """
        first = self.box(r_hand, p_hand, centre, yaw)
        best = self._pair(lab, *first, y_slot)
        if not best[0]:                                                     # not found from the rough position: search coarsely around the calibrated position and take the likeliest
            before, self.fix = self.fix, (np.eye(3), np.zeros(3))
            first = self.box(r_hand, p_hand, centre, yaw)
            best = max((self._pair(lab, *g, y_slot) for g in self._guess(lab, *first, self.held(tip_mm), y_slot)), key=lambda v: v[0])
            if not best[0]:
                self.fix = before
                return None
        _, r, t, x, bar = best
        turn = r @ first[0].T
        self.fix = turn @ self.fix[0], turn @ self.fix[1] + t - turn @ first[1]
        return r, t, float(np.clip(x, -self.geo.end_gap, self.geo.end_gap)), bar

    def full_slot(self, lab, r_hand, p_hand, centre, yaw: float, y_slot: float) -> float | None:
        """With the open hand over the box, leaning and turned anyhow: in which slot does the bar stand? Returns y_slot or -y_slot (box coordinates, yaw as in above), None if it cannot tell.

        Far out the overhead camera often cannot tell, both slots look white. From the hand an empty one is dark inside: 14 to 22 darker than the bar in the other (lightness 0 to 100), in ten pictures from
        the real arm (2027-01-01)."""
        before, self.fix = self.fix, (np.eye(3), np.zeros(3))
        try:
            r, t = self.box(r_hand, p_hand, centre, yaw)
            r, t, match = self.fit(lab, _block(*self.geo.box, -r.T @ t), r, t, [], WIDE, LOOSER)
        finally:
            self.fix = before
        if match < 0.6:
            return None
        light = (lab[..., 0] / 2.55).astype(np.float32)

        def bright(y: float, wide: float) -> float | None:
            """Lightness of a strip of the top face along the slots, None if less than half of it is in the picture."""
            a, b = np.meshgrid(np.linspace(-0.45, 0.45, 30) * self.geo.slot[0], np.linspace(-0.35, 0.35, 9) * wide)
            u = self.pixels(np.c_[a.ravel(), y + b.ravel(), np.zeros(a.size)] @ r.T + t)
            ok = (u > 4).all(1) & (u[:, 0] < lab.shape[1] - 5) & (u[:, 1] < lab.shape[0] - 5)
            return float(np.median(cv2.remap(light, *u[ok].astype(np.float32).T[:, None], cv2.INTER_LINEAR))) if ok.mean() > 0.5 else None

        one, other, edge = bright(y_slot, self.geo.slot[1]), bright(-y_slot, self.geo.slot[1]), abs(y_slot) + self.geo.slot[1] / 2             # where the outer wall begins
        outer = self.geo.box[1] / 2 - edge
        beside = [v - less for v, less in ((bright(0.0, self.geo.wall), DARKER), (bright(edge + outer / 2, outer), 2 * DARKER), (bright(-edge - outer / 2, outer), 2 * DARKER)) if v is not None]
        if one is not None and other is not None:
            return None if abs(one - other) < DARKER else y_slot if one > other else -y_slot
        if not beside or one is None and other is None:
            return None
        y, seen = (y_slot, one) if one is not None else (-y_slot, other)          # only one of them shows: is it as light as a wall? (The outer ones are lighter than a bar.)
        return y if seen > beside[0] else -y

    def above(self, lab, r_hand, p_hand, centre, yaw: float, y_slot: float):
        """With the open hand above the box, before going down: where the box really is, as seen from the hand. The overhead photo can be several mm off against the hand, and only the
        gap beside the fingers makes up for it. Returns (centre of the box top, heading of its long side in radians) in robot coordinates, None if it cannot see clearly."""
        before, self.fix = self.fix, (np.eye(3), np.zeros(3))              # the camera counts as mounted the way it was calibrated
        try:
            r, t = self.box(r_hand, p_hand, centre, yaw)
            best = self._pair(lab, r, t, y_slot, *FROM_ABOVE)
            if not best[0]:
                best = max((self._pair(lab, *g, y_slot, *FROM_ABOVE) for g in self._guess(lab, r, t, (r, r @ [0.0, y_slot, self.geo.proud] + t), y_slot)), key=lambda v: v[0])
        finally:
            self.fix = before
        if not best[0]:
            return None
        turn, at = r_hand @ self.desk.turn.T @ best[1], p_hand + r_hand @ (self.desk.turn.T @ best[2] + self.desk.at)
        found = np.arctan2(turn[1, 0], turn[0, 0])
        return at, float(yaw + (found - yaw + np.pi / 2) % np.pi - np.pi / 2)

    def look(self, lab, r_hand, p_hand, centre, yaw: float, tip_mm: float, y_slot: float):
        """Find the box. After calibrate, the box is most likely where it was predicted, with about the same heading and height. Returns (rotation, translation), None if it cannot see clearly."""
        first, bar = self.box(r_hand, p_hand, centre, yaw), self.held(tip_mm)

        def found(r, t):
            r, t, match = self.find_box(lab, r, t, bar, y_slot)
            turned, off = np.degrees(np.linalg.norm(cv2.Rodrigues(r @ first[0].T)[0])), r.T @ (t - first[1])
            far = np.hypot(*off[:2])
            return match if turned < 5.0 and abs(off[2]) < 4.5 and far < FAR else 0.0, r, t, far

        best = found(*first)
        if best[0] < SEEN + 0.1 or best[3] > 3.5:                           # the box may have been carried several mm, or an edge confused: search coarsely nearby and take the likeliest
            best = max([best, *(found(*g) for g in self._guess(lab, *first, bar, y_slot))], key=lambda v: v[0])
        return best[1:3] if best[0] > SEEN else None

    def _top_lines(self):
        """The clearest edges of the bar's top face: both ends, and the half of each side towards the fingers (the mat is behind it)."""
        l, w, _ = self.geo.bar
        return [((x, -w / 2, 0), (x, w / 2, 0)) for x in (-l / 2, l / 2)] + [((-l / 2, y, 0), (0, y, 0)) for y in (-w / 2, w / 2)]

    def find_bar(self, lab, r, t):
        """The bar standing in the slot. It is upright and aligned with the box, so only its position is sought."""
        return self.fit(lab, self._top_lines(), r, t, self.fingers, loose=LOOSE * [0.02, 0.02, 1, 1, 1, 1])

    def find_foot(self, lab, r, t, box, y_slot: float, turned: bool = True):
        """Where the bottom edge of the lifted bar is. (r, t) is the rough position, box the already recognised box. Returns (rotation, translation, share matched).

        Besides the top face, look at the end face towards the slot, which shows down to the bottom edge. Bar and box are both white, so the bar's edges are faint while the edges of the slot mouth are clear; where those are is already known, so they are skipped.
        The bar leans sideways a few degrees between the fingers, so search from several angles and take the best fit. turned: after touching the slot mouth it may also have turned a few degrees front-back, try those too.
        """
        (l, w, h), (rb, tb) = self.geo.bar, box
        eye = -r.T @ t
        end = l / 2 * np.sign(eye[0]) if abs(eye[0]) > l / 2 else -l / 2
        low = ((end, -w / 2, -h), (end, w / 2, -h))                         # the bottom edge matters most, count it twice
        lines = self._top_lines() + [low, low] + [((end, y, 0), (end, y, -h)) for y in (-w / 2, w / 2)]
        skip, (sl, sw, _) = np.zeros(lab.shape[:2], np.uint8), self.geo.slot
        for a, b in _block(*self.geo.box, -rb.T @ tb) + _rect(0, -y_slot, sl, sw) + _rect(0, y_slot, sl, sw):
            u = np.round(self.pixels(np.array([a, b], float) @ rb.T + tb)).astype(int)
            cv2.line(skip, tuple(int(v) for v in u[0]), tuple(int(v) for v in u[1]), 1, 5)
        best, hold = (r, t, 0.0), np.array([0.0, 0.0, -GRIP])
        for pitch, rolls in PITCHES if turned else PITCHES[:1]:
            for roll in rolls:
                turn = _rot(np.radians([roll, pitch, 0.0]))
                found = self.fit(lab, lines, r @ turn, t + r @ (hold - turn @ hold), self.fingers, NEAR, LOOSE * [0.6, 1, 1, 0.3, 0.3, 0.3], skip)
                best = max(best, found, key=lambda v: v[2])
            if best[2] > GOOD:
                break
        return best

    def find_box(self, lab, r, t, bar, y_slot: float):
        """The slot box. y_slot is the y, in box coordinates, of the slot the bar is at: its long side is next to the bar and easily confused, so only the short side towards the camera is used."""
        return self.fit(lab, self._box_lines(r, t, y_slot), r, t, [*self.fingers, self._hull(self.geo.bar, *bar, 8.0)])
