"""Stands up a post that has fallen on the table or a tall ring lying on its side, and fetches rings that have rolled far
away, so the arm can carry on by itself when nobody is there.

The gripper has only two fingers, and a part pinched between them can only turn along with the hand. So it takes two steps:
1. With the gripper vertical, pinch the lying part, lift it and turn the wrist, so that it lies with its axis along the
arm's direction. Turn one way only: on that side the wrist camera cable gets slacker.
2. Pinch it again with the gripper tilted, lift it and move along the arm's direction, tilting towards the other end on
the way. The part turns about sixty degrees with it, base end down.
   Lower it until it touches the table and let go: it stands itself up. A tall ring crooked by less than 36 degrees, or
   the post by less than 53, rights itself when released.
One lying with the post top towards the base is pinched leaning forward and pulled in, which ends leaning back; one lying
with the top away is pinched leaning back and pushed out, which ends leaning forward.
The tall ring is the same at both ends, so it is done the pushing-out way: once standing it is far from the base, not
hidden in photos and easy to grab.

A post pushed out of reach is also pinched by its base, leaning forward, and dragged back. If everything stands but two
things are just too close, one ring is taken to a free spot.

tidy() is the entry point: take a photo, see what has fallen, rolled away or got too close, deal with one thing, take
another photo, until all three stand, apart and within reach.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import minimize

from .config import wrist_mount
from .kinematics import FIXED_FACE_X, PAN_AXIS_X, TIP_Z, Unreachable
from .rings import HOLE, Parts, PartsView, hole_depth, look_at_parts, merged, not_mat
from .safety import SafetyError, densify
from .skills import SkillError
from .stack import ASIDE, START_SWEEP
from .unstack import LIGHTLY, _hits, handle, shift, to_peg

LOW = 1.5                   # the lowest point of the gripper stays at least this high above the table, mm
CAMERA = 22.0               # rough size of the wrist camera with its mount (half width, mm); it must not touch the table when tilted
SIDE = 7.0                  # gap on each side of the fingers when going in to pinch, mm
# when standing something up: how many degrees the hand leans back to pinch, and leans forward at the end. A bare post lies with its top low and the tall ring is slim and tall, so both need more turn
TILT = {"peg": (-20.0, 46.0), "bare": (-20.0, 50.0), "ring": (-25.0, 48.0), "stack": (-21.0, 50.0)}
ON_DESK, DOWN_AGAIN = 7.0, 2       # a carried thing is down when it is less than this (mm) above where it should lie; if not, lower it again at most this often
LOOSE = 3.0                 # when re-pinching at another tilt after setting down, how far each finger opens (mm): enough for the hand to lean back in place, without the part rolling away
STAND = 200.0               # after standing something up the hand stops this far from the axis; the thing stands about here
ROLL = (-92.0, 91.0)        # the wrist only turns within this range (degrees). At +90 the wrist camera is on the inner side of the hand, at -90 on the outer side. The cable is long enough both ways (turned on the real arm, 2026-12-27)
NOOK = (74.0, 112.0)        # with the camera centre nearer to the axis than the first number and lower above the table than the second, it runs into the arm's own base and cannot move. Measured on the real arm: pulling in with the camera inside it stopped at 61-70 mm; with the camera outside it came in to 90 mm without touching
CLOSE = 28.0                # the closing direction may be this many degrees off the part; closing squares it up. So there is a way to pinch it whichever way it fell
PASS = 10.0                 # swinging a held ring over the post, its bottom stays this far above the top of the post, mm
LANE = 56.0                 # standing something up, the hand travels a lane along the arm's direction; other things must be this far from its centre line, mm
GOOD = 0.7                  # the outline must match at least this much to count as recognised
CLEARLY = 0.84              # matching this much, it is certainly that thing
SAME_LOOK = 0.04            # two explanations of a patch that match alike within this cannot be told apart by it
GAP = 8.0                   # two standing things need at least this gap, edge to edge, mm, to be told apart in a photo
KEPT, ITER = 5, 40          # for two things touching: how many placements to keep after the rough look, and how many steps to refine each. All 60 heaps recognised in simulation; with fewer it starts getting them wrong
FINE = 2, 300, 200
_A = np.linspace(0, 2 * np.pi, 48, endpoint=False)


# ---- recognising from the photo ----
def _rims(segments) -> np.ndarray:
    """Rims of a chain of truncated cones: for each point, how far along the axis and how far to the side in two directions. segments are (diameter 1, diameter 2, from, to)."""
    return np.vstack([np.c_[np.full(len(_A), s), D / 2 * np.cos(_A), D / 2 * np.sin(_A)] for a, b, s1, s2 in segments for D, s in ((a, s1), (b, s2))])


def _hulls(cam, points) -> list[np.ndarray]:
    """The outline of each truncated cone in the picture. Projecting all points at once is several times faster than segment by segment."""
    return [cv2.convexHull(p) for p in cam.project(points).astype(np.float32).reshape(-1, 2 * len(_A), 2)]


class Lying:
    """Something lying on its side: the tall ring, or the post (wearing the rings listed in on)."""

    def __init__(self, parts: Parts, name: str, on: tuple[str, ...] = ()):
        self.name, self.on, z = name, on, parts.base_height
        if name == "peg":
            self.segments, wide = [(parts.base, parts.base_top, 0.0, z)], (parts.rings[on[0]].outer, z) if on else (parts.base_top, z)
            for n in on:
                self.segments.append((parts.rings[n].outer, parts.rings[n].outer, z, z + parts.rings[n].height))
                z += parts.rings[n].height
            if z < parts.top:
                self.segments.append((parts.post, parts.post, z, parts.top))
            self.radius, self.length = parts.base / 2, max(z, parts.top)
            self.dip = np.arctan2(parts.base / 2 - wide[0] / 2, wide[1] + (parts.rings[on[0]].height / 2 if on else 0.0))        # the base is wide, so lying down the top end of the post sits lower
            self.width, self.hold = parts.post, (z + parts.top) / 2 + 1.0 if on else z + 16.0      # pinch the bare stretch of the post. A bare post lies with its top almost on the table, so pinch near the base, but keep the fingers off the base's shoulder
            self.whole = len(on) == len(parts.order)
            if self.whole:                                      # a full stack: the rings cover the post, so pinch the top ring, a bit low, keeping the fingers off the ring below
                self.width, self.hold = parts.rings[on[-1]].outer, z - parts.rings[on[-1]].height + 14.0
        else:
            r, self.whole = parts.rings[name], False
            self.segments, self.radius, self.length, self.dip, self.width, self.hold = [(r.outer, r.outer, 0.0, r.height)], r.outer / 2, r.height, 0.0, r.outer, r.height / 2
        self.rims = _rims(self.segments)

    def axis(self, a) -> np.ndarray:
        return np.array([np.cos(a) * np.cos(self.dip), np.sin(a) * np.cos(self.dip), -np.sin(self.dip)])

    def size(self, cam, xy) -> float:
        """About how many pixels it covers in the photo when near xy."""
        return sum((a + b) / 2 * (s2 - s1) for a, b, s1, s2 in self.segments) / cam.mm_per_px(*xy)**2

    def outlines(self, cam, v) -> list[np.ndarray]:
        """v = table position of the bottom face centre, and the direction (radians) in which the axis points from the bottom face upwards."""
        ca, sa, cd, sd = np.cos(v[2]), np.sin(v[2]), np.cos(self.dip), np.sin(self.dip)
        turn = np.array([[ca * cd, sa * cd, -sd], [-sa, ca, 0.0], [sd * ca, sd * sa, cd]])               # the three directions: along the axis, sideways, up and down
        return _hulls(cam, self.rims @ turn + [v[0], v[1], self.radius * cd])

    def find(self, scene, others=()):
        """Look for it alone in the photo. Returns (bottom centre, axis direction, match score) in robot coordinates, or None. others are the positions of other things; patches close to them are skipped."""
        cam, fits = scene.cam, []
        for blob in _blobs(scene):
            if not any(_covers(cam, blob, cam.from_robot(p)) for p in others):
                fits += _best(cam, blob, [[self]])
        best = max(fits, key=lambda f: f[0], default=None)
        return None if best is None or best[0] < GOOD else (*self.robot(scene.cam, best[2]), best[0])

    @staticmethod
    def robot(cam, v) -> tuple[np.ndarray, np.ndarray]:
        """Convert (x, y, heading) in table coordinates into a position and direction in robot coordinates."""
        a, b = (np.asarray(cam.to_robot(p), float) for p in ((v[0], v[1]), (v[0] + np.cos(v[2]), v[1] + np.sin(v[2]))))
        return a, (b - a) / np.hypot(*(b - a))


class Standing:
    """Something standing properly: a ring lying flat, or the post with the rings on it. Touching a fallen thing, they merge into one patch in the photo and must be recognised together; also used to compare whether "standing" or "fallen" looks more alike."""

    def __init__(self, parts: Parts, name: str, on: tuple[str, ...] = ()):
        self.name, self.on, self.length = name, on, 0.0
        self.solids = parts.solids(on) if name == "peg" else parts.loose(name)
        self.radius = max(s[0] for s in self.solids) / 2
        self.rims = _rims([(low, high, z0, z1) for low, high, z0, z1, _ in self.solids])[:, [1, 2, 0]]

    def axis(self, a) -> np.ndarray:
        return np.array([np.cos(a), np.sin(a), 0.0])

    def size(self, cam, xy) -> float:
        """The farther from right below the lens, the more of the side shows, so draw it at that spot and count."""
        hulls = self.outlines(cam, [*xy, 0.0])
        low, high = np.min([h.min((0, 1)) for h in hulls], 0) - 2, np.max([h.max((0, 1)) for h in hulls], 0) + 2
        return float(np.count_nonzero(_paint(tuple(np.ceil(high - low).astype(int)[::-1]), np.floor(low), hulls)))

    def outlines(self, cam, v) -> list[np.ndarray]:
        return _hulls(cam, self.rims + [v[0], v[1], 0.0])


def _blobs(scene, standing=()) -> list[tuple[np.ndarray, np.ndarray]]:
    """Patches in the photo that are not the mat: (shape of the patch, where its top left corner is). standing are the (Standing, table coordinates) already recognised for certain, erased from the picture first."""
    cam, solid = scene.cam, (not_mat(scene.image) & scene.visible).astype(np.uint8)
    for what, xy in standing:
        gone = _paint(solid.shape, np.zeros(2), what.outlines(cam, [*xy, 0.0]))
        solid[cv2.dilate(gone.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0] = 0
    solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))          # a side facing away from the light is dark and can split the post from its base; join them first
    n, labels, stats, _ = cv2.connectedComponentsWithStats(solid)
    mm, out = cam.mm_per_px(*cam.to_table([[cam.size[0] / 2, cam.size[1] / 2]])[0]), []
    for i in range(1, n):
        if 350 < stats[i, 4] * mm**2 < 4500:
            x0, y0 = max(0, stats[i, 0] - 12), max(0, stats[i, 1] - 12)
            y1, x1 = stats[i, 1] + stats[i, 3] + 12, stats[i, 0] + stats[i, 2] + 12
            mine = labels[y0:y1, x0:x1] == i
            wide = cv2.dilate(mine.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            if not (wide & (scene.visible[y0:y1, x0:x1] == 0)).any():               # touching a hidden area: either the arm itself, or cut off half way, so cannot be recognised reliably
                out.append((mine, np.array([x0, y0], float)))
    return out


def _covers(cam, blob, xy) -> bool:
    """Whether the thing standing at table coordinates xy is this patch. A ring has a hole that shows the mat, so look at an area bigger than the hole."""
    real, corner = blob
    u, v = np.round(cam.project([[*xy, 6.0]])[0] - corner).astype(int)
    w = int(np.ceil(9.0 / cam.mm_per_px(*xy)))
    return bool(0 <= v < real.shape[0] and 0 <= u < real.shape[1] and real[max(0, v - w):v + w + 1, max(0, u - w):u + w + 1].any())


def _paint(shape, corner, hulls, shift=(0.0, 0.0)) -> np.ndarray:
    want = np.zeros(shape, np.uint8)
    for h in hulls:
        cv2.fillConvexPoly(want, np.round((h.reshape(-1, 2) + shift - corner) * 16).astype(np.int32), 1, shift=4)
    return want > 0


class _Match:
    """If this patch is the things, which placement looks most alike. A rough look first, then refinement; a placement is [x, y, heading of each], the match score 0-1."""

    def __init__(self, cam, blob, things):
        self.cam, self.things, (self.real, self.corner) = cam, things, blob
        self.filled = np.count_nonzero(self.real)

    def draw(self, v) -> np.ndarray:
        return _paint(self.real.shape, self.corner, [h for what, part in zip(self.things, np.reshape(v, (-1, 3))) for h in what.outlines(self.cam, part)])

    def alike(self, v) -> float:
        want = self.draw(v)
        both = np.count_nonzero(want & self.real)
        return both / max(1, np.count_nonzero(want) + self.filled - both)

    def refine(self, v, most: int) -> tuple[float, np.ndarray]:
        step = np.tile([4.0, 4.0, 0.25], len(self.things))
        r = minimize(lambda x: -self.alike(x), v, method="Nelder-Mead", options={"initial_simplex": np.vstack([v, v + np.diag(step)]), "xatol": 0.05, "fatol": 1e-4, "maxiter": most})
        return -r.fun, r.x

    def middle(self, mask, radius) -> np.ndarray:
        return self.cam.to_table((np.argwhere(mask)[:, ::-1].mean(0) + self.corner)[None], radius)[0]

    @staticmethod
    def placed(what, centre, a) -> np.ndarray:
        return np.array([*(np.asarray(centre) - what.axis(a)[:2] * what.length * 0.42), a])

    def rough(self) -> list[tuple[float, np.ndarray]]:
        """Rough look: the most alike placements [(score, placement)], best first. Empty if the size is far off."""
        cam, real, corner, first = self.cam, self.real, self.corner, self.things[0]
        size = [t.size(cam, self.middle(real, 0.0)) for t in self.things]
        if not 0.55 * sum(size) < self.filled < 1.9 * sum(size):
            return []
        here = self.middle(real, first.radius)
        if len(self.things) == 1:                                   # turn all the way round to see which headings look most alike
            turns = np.arange(0, 2 * np.pi, np.pi / 8) if first.length else [0.0]
            starts = sorted((self.placed(first, here, a) for a in turns), key=self.alike, reverse=True)[:3]
            return sorted((self.refine(v, 40) for v in starts), key=lambda f: -f[0])
        # two things touching: first see where the big one fits inside the patch; the rest belongs to the other
        second, tries = self.things[1], []
        spots = np.argwhere(real)[:, ::-1]
        spots = spots[(spots % 6 == 0).all(1)] + corner
        from_ = cam.project([[*here, first.radius]])[0]
        for a in np.arange(0, 2 * np.pi, np.pi / 12) if first.length else (0.0,):
            hulls = first.outlines(cam, self.placed(first, here, a))
            for p in spots:                                         # for a rough look, moving a few cm is treated as shifting the whole shape
                want = _paint(real.shape, corner, hulls, p - from_)
                tries.append((np.count_nonzero(want & real) / max(1, np.count_nonzero(want)), p, a))
        kept, out = [], []
        for inside, p, a in sorted(tries, key=lambda t: -t[0]):
            if inside < 0.8 or len(kept) >= KEPT:
                break
            if any(np.hypot(*(p - q)) < 9 and abs(np.angle(np.exp(1j * (a - b)))) < 0.4 for q, b in kept):
                continue
            kept.append((p, a))
            v = self.placed(first, cam.to_table(p[None], first.radius)[0], a)
            rest = cv2.morphologyEx((real & ~_paint(real.shape, corner, first.outlines(cam, v))).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
            if np.count_nonzero(rest) < 0.3 * size[1]:
                continue
            box = cv2.boxPoints(cv2.minAreaRect(np.argwhere(rest)[:, ::-1].astype(np.float32)))
            long = max((box[1] - box[0], box[2] - box[1]), key=np.linalg.norm)
            ends = cam.to_table(np.array([box.mean(0), box.mean(0) + long]) + corner, second.radius)
            turn = np.arctan2(ends[1, 1] - ends[0, 1], ends[1, 0] - ends[0, 0])
            starts = [np.r_[v, self.placed(second, self.middle(rest, second.radius), b)] for b in ((turn, turn + np.pi / 2) if second.length else (0.0,))]
            out.append(self.refine(max(starts, key=self.alike), ITER))
        return sorted(out, key=lambda f: -f[0])

    def fine(self, roughly) -> tuple[float, np.ndarray]:
        """Refine starting from the two most alike placements of the rough look."""
        if len(self.things) == 1:
            return max((self.refine(v, 150) for _, v in roughly[:2]), key=lambda f: f[0])
        return max((self.refine(self.refine(v, FINE[1])[1], FINE[2]) for _, v in roughly[:FINE[0]]), key=lambda f: f[0])


def _best(cam, blob, ways, most: int = 3) -> list[tuple]:
    """Which of ways (each being one thing or two) this patch looks most like. All get a rough look, only the best `most` are refined. Returns [(score, which, placement)]; two things lose 0.03: if one thing can explain it, use one."""
    seen = [(m, r) for m in (_Match(cam, blob, w) for w in ways) for r in [m.rough()] if r]
    out = []
    for m, r in sorted(seen, key=lambda x: -x[1][0][0])[:most]:
        match, v = m.fine(r)
        out.append((match - 0.03 * (len(m.things) - 1), m.things, v))
    return out


def _alike(cam, blob, what) -> float:
    return max((f[0] for f in _best(cam, blob, [[what]])), default=0.0)


def cannot_tell(scene, parts: Parts, view) -> str | None:
    """The tall ring, if it is said to be on the post but the post would look the same without it: right below the lens it hides nothing and sticks out nowhere."""
    name = next((n for n in view.on[::-1] if parts.rings[n].height > 20), None)
    if name is None or view.peg is None:
        return None
    spot = next((xy for (kind, _), xy, _ in view.seen if kind == "peg"), scene.cam.from_robot(view.peg))
    post = next((b for b in _blobs(scene) if _covers(scene.cam, b, spot)), None)
    without = tuple(n for n in view.on if n != name)
    return name if post is not None and _alike(scene.cam, post, Standing(parts, "peg", without)) > _alike(scene.cam, post, Standing(parts, "peg", view.on)) - SAME_LOOK else None


def not_on_after_all(scene, parts: Parts, view) -> PartsView:
    """Where the photo cannot tell whether the tall ring is on the post, it is explained the way that leaves nothing missing. But if that ring lies on its side somewhere, that is where it is:
    a run that had dropped it was called done (simulation, 2026-12-31). Returns view as it is, or without that ring on the post."""
    known = [(Standing(parts, "peg", what[0]) if kind == "peg" else Standing(parts, what), xy) for (kind, what), xy, _ in view.seen]
    tall = next((n for n in view.on[::-1] if parts.rings[n].height > 20), None)
    if tall is None or max((_alike(scene.cam, b, Lying(parts, tall)) for b in _blobs(scene, known)), default=0.0) < CLEARLY or cannot_tell(scene, parts, view) is None:
        return view
    return _without(view, tall, parts)


def _without(view, name: str, parts: Parts) -> PartsView:
    less = tuple(n for n in view.on if n != name)
    seen = [(("peg", (less, None)), xy, s) if kind == "peg" else ((kind, what), xy, s) for (kind, what), xy, s in view.seen]
    return PartsView(view.peg, less, view.rings, f"not found: {parts.names[name]}", seen, view.unsure)


def fallen(scene, parts: Parts, view) -> list[tuple]:
    """See what has fallen. Returns each thing lying on its side as (Lying, bottom centre, axis direction), in robot coordinates. Things merged into one patch are recognised too.

    A tall ring on its side looks like a rectangle from above and is sometimes mistaken for a standing post. So recognised things are compared again: if "fallen" looks more alike, it is removed from view.
    Conversely, something standing properly that was missed only because it touched something else is added to view.
    """
    cam, blobs, out = scene.cam, _blobs(scene), []
    ons = [parts.order[:k] for k in range(len(parts.order) + 1)]
    alone = [Lying(parts, n) for n in parts.order] + [Lying(parts, "peg", on) for on in ons]
    tall = [n for n in parts.order if parts.rings[n].height > 20]
    sure, odd, was = [], "wrong order" in view.note or "resting on" in view.note, list(view.seen)            # told the rings are in the wrong order or one rests on the post top: most likely the whole stack fell, or two things touch, mistaken as standing

    def score(k, ways):
        return max((f[0] for f in _best(cam, blobs[k], ways)), default=0.0)

    for (kind, what), xy, _ in list(view.seen):
        name, on = (what, ()) if kind == "ring" else ("peg", what[0])
        k, standing = next((k for k, b in enumerate(blobs) if _covers(cam, b, xy)), None), Standing(parts, name, on)
        up = 0.0 if k is None else score(k, [[standing]])
        if k is not None and up < CLEARLY:                          # something else may be touching it, merged into one patch
            beside = [Standing(parts, n) for n in parts.order if n != name and n not in on] + [Lying(parts, n) for n in tall if n != name and n not in on]
            up = max(up, score(k, [[standing, b] for b in beside] + ([[Standing(parts, "peg", o), standing] for o in ons if name not in o] if name != "peg" else [])))
        heaps = [[p, x] for p in alone if p.name == "peg" for x in alone if x.name in tall and x.name not in p.on] if name == "peg" and (odd or up < CLEARLY) else []
        down = 0.0 if k is None else max(score(k, [[w] for w in alone]), score(k, heaps))
        if k is None or down >= GOOD and down > up + (-0.03 if odd else 0.05):            # next to a hidden area and not fully seen also does not count; look again from the other side
            view.unsure.append(np.asarray(cam.to_robot(xy), float))
            if name == "peg":
                view.peg, view.on = None, ()
            else:
                view.rings.pop(name, None)
            view.seen = [s for s in view.seen if s[0] != (kind, what)]
        else:
            sure.append((standing, xy))
    blobs = _blobs(scene, sure)
    lost = [n for n in parts.order if n not in view.on and n not in view.rings]
    pegs = [on for on in ons if set(on) <= set(lost)] if view.peg is None else []
    # a patch may be one thing or two touching. S standing, L lying
    S, L = (lambda n, on=(): Standing(parts, n, on)), (lambda n, on=(): Lying(parts, n, on))
    ones = [[L(n)] for n in lost] + [[k("peg", on)] for on in pegs for k in (L, S)] + [[S(n)] for n in lost]
    twos = [[a("peg", on), b(n)] for on in pegs for n in lost if n not in on for a in (L, S) for b in ((L, S) if n in tall else (S,))]
    twos += [[a(t), S(f)] for t in lost if t in tall for f in lost if f not in tall for a in (L, S)]
    found = []
    for k, blob in enumerate(blobs):
        fits = _best(cam, blob, ones)
        if max((f[0] for f in fits), default=0.0) < CLEARLY:        # if one thing explains it well, do not wonder whether it is two touching
            fits += _best(cam, blob, twos)
        found += [(match, k, w, v) for match, w, v in fits if match >= GOOD]
    used, names = set(), set()
    for match, k, way, v in sorted(found, key=lambda f: -f[0]):
        mine = {n for w in way for n in (w.name, *w.on)}
        if k in used or mine & names:
            continue
        if any(w.name in parts.rings and not isinstance(w, Lying) and hole_depth(scene, parts.rings[w.name], tuple(p[:2])) < HOLE for w, p in zip(way, np.reshape(v, (-1, 3)))):
            continue                                                # standing it would show its hole. Lying on its side towards the lens it has much the same outline
        used, names = used | {k}, names | mine
        for w, part in zip(way, np.reshape(v, (-1, 3))):
            foot, axis = Lying.robot(cam, part)
            if isinstance(w, Lying):
                out.append((w, foot, axis))
            elif match < CLEARLY - 0.03:                            # something the hand will go and grab needs more certainty
                view.unsure.append(foot)
            else:
                view.seen.append((("peg", (w.on, None)) if w.name == "peg" else ("ring", w.name), tuple(part[:2]), round(match, 3)))
                if w.name == "peg":
                    view.peg, view.on = foot, w.on
                else:
                    view.rings[w.name] = foot
    if "not found" in view.note or [s[0] for s in view.seen] != [s[0] for s in was]:
        gone = ["the post"] * (view.peg is None) + [parts.names[n] for n in parts.order if n not in view.on and n not in view.rings]
        view.note = "not found: " + ", ".join(gone) if gone else ""
    return out


# ---- hand postures ----
def _wrap(a):
    return (a + 90.0) % 180.0 - 90.0


class Raiser:
    def __init__(self, hand):
        self.hand, self.robot, self.arm, self.kin = hand, hand.robot, hand.arm, hand.kin
        model = self.kin.model
        self.jaws = [g for g in range(model.ngeom) if model.geom_dataid[g] >= 0 and model.body(model.geom_bodyid[g]).name in ("gripper", "moving_jaw_so101_v1")]
        self.eye = np.array(wrist_mount(self.robot.rig)["at_mm"], float)
        self.pinched = None                                                     # what is pinched now: (how wide, the point on the hand)

    def lowest(self, q, pct: float) -> float:
        """At this posture, how high above the table the lowest point of the gripper (fingers opened to pct) and wrist camera is."""
        kin, model, data = self.kin, self.kin.model, self.kin.data
        data.qpos[kin._grip_adr] = np.radians(self.robot.rig["gripper"]["touch_deg"] + pct / 100 * self.robot.rig["gripper"]["span_deg"])
        p, r = kin.pose(q)
        low = min(float((data.geom_xpos[g][2] + (model.mesh_vert[model.mesh_vertadr[i]:model.mesh_vertadr[i] + model.mesh_vertnum[i]] @ data.geom_xmat[g].reshape(3, 3).T)[:, 2].min()) * 1000)
                  for g in self.jaws for i in [model.geom_dataid[g]])
        data.qpos[kin._grip_adr] = 0.0
        eye = p + r @ self.eye
        desk = float(self.robot.env.surface.z(*(p + r @ np.array([0, 0, TIP_Z]))[:2]))
        return min(low, float(eye[2]) - CAMERA) - desk

    def jammed(self, q) -> bool:
        """Whether at this posture the wrist camera would run into the arm's base."""
        p, r = self.kin.pose(q)
        x, y, z = p + r @ self.eye
        return bool(np.hypot(x - PAN_AXIS_X, y) < NOOK[0] and z < NOOK[1])

    def lean(self, q) -> float:
        """How many degrees the fingertips lean outwards."""
        up, a = self.kin.pose(q)[1][:, 2], np.radians(-(q[0] + self.kin.zero[0]))
        return float(np.degrees(np.arctan2(-(up[0] * np.cos(a) + up[1] * np.sin(a)), up[2])))

    def solve(self, xy, height, local, lean, yaw, seed) -> np.ndarray:
        """Bring the point local of the hand to (xy, height above the table), fingertips leaning lean degrees outwards, closing direction yaw degrees (counterclockwise from the x axis)."""
        goal = np.array([xy[0], xy[1], float(self.robot.env.surface.z(xy[0], xy[1])) + height])
        lo, hi, seed = self.kin.limits[:, 0] + 0.01, self.kin.limits[:, 1] - 0.01, np.array(seed, float)[:5]

        def off(q):
            p, r = self.kin.pose(q)
            return np.r_[p + r @ local - goal, 1.5 * (self.lean(q) - lean), 1.5 * _wrap(np.degrees(np.arctan2(r[1, 0], r[0, 0])) - yaw)]

        for lift, elbow in ((seed[1], seed[2]), (0.0, 20.0), (40.0, 0.0), (20.0, 50.0), (-20.0, 40.0)):         # if no solution from the given posture, try a few other starting points
            q = np.array([seed[0], lift, elbow, 95.0 - lean - lift - elbow if (lift, elbow) != (seed[1], seed[2]) else seed[3], seed[4]])
            for _ in range(40):
                f = off(q)
                if np.abs(f).max() < 0.05:
                    break
                j = np.array([(off(q + e) - off(q - e)) / 0.2 for e in np.eye(5) * 0.1]).T
                q = np.clip(q - np.clip(np.linalg.solve(j.T @ j + 0.02 * np.eye(5), j.T @ f), -8, 8), lo, hi)
            if np.abs(off(q)).max() <= 1.0:
                return q
        raise Unreachable(f"cannot reach ({xy[0]:.0f}, {xy[1]:.0f}) at height {height:.0f} mm, tilted {lean:.0f} degrees")

    def path(self, q, local, a, b, n=24) -> list:
        """Move smoothly from a to b, where a, b = (bearing in degrees, mm from the axis, height mm, lean in degrees, closing direction relative to straight out in degrees). Returns the joint angles of each step."""
        out = []
        for s in np.linspace(0, 1, n + 1)[1:]:
            bearing, r, h, lean, turn = np.array(a, float) + (np.array(b, float) - a) * s
            t = np.radians(bearing)
            q = self.solve((PAN_AXIS_X + r * np.cos(t), r * np.sin(t)), h, local, lean, bearing + turn, q)
            out.append(q)
        return out

    def check(self, path, pct) -> None:
        path = densify(np.vstack(path))
        lo, hi = self.kin.limits[:, 0] - 3.5, self.kin.limits[:, 1] + 3.5
        if np.any(path < lo) or np.any(path > hi):
            raise SafetyError("out of joint range")
        if any(self.jammed(q) for q in path[::3]):
            raise SafetyError("too close to the base, the wrist camera would jam")
        low, floor = min(self.lowest(q, pct) for q in path[::2]), min(LOW - 0.2, self.lowest(path[0], pct) - 0.3)        # if already low, just do not go lower
        if low < max(floor, 0.5):
            raise SafetyError(f"the gripper is only {low:.1f} mm above the table")

    def go(self, path, speed, pct, press=None, must=False, landing=False):
        """Follow a path; downward parts go by feel, see Stacker._run. must: not arriving counts as failure. landing: the held thing is meant to touch the table, stop only on a hard hit."""
        self.hand.fresh = False
        self.check([self.robot._ref()[:5], *path], pct)
        whole = densify(np.vstack([self.robot._ref()[:5], *path]))
        done = self.hand._run(whole, speed, 3.5, press, landing=landing)
        if must and done.status in ("stuck", "contact") and not press:
            raise SkillError("blocked", "something is in the arm's way; did not get there" if done.status == "stuck" else "touched something; stopped")
        return done

    # ---- actions ----
    @staticmethod
    def polar(xy) -> tuple[float, float]:
        v = np.asarray(xy, float) - [PAN_AXIS_X, 0]
        return float(np.degrees(np.arctan2(v[1], v[0]))), float(np.hypot(*v))

    def pinch(self, xy, height, width, lean, turn, tip, slant=False):
        """Go down to (xy, height) with fingers open and close on something width wide. tip is how far the pinch point is from the fingertips. Returns the point on the hand once gripped.
        slant: when leaning forward, go down slanted along the fingers, else the fingertips brush the base at the far end and roll the post. The inner side must be clear."""
        robot, (b, r) = self.robot, self.polar(xy)
        pct = robot.gripper.pct(width + 2 * SIDE)
        wide = np.array([FIXED_FACE_X + width / 2 + SIDE, 0.0, TIP_Z + tip])
        tilted = max(lean, -6.0)                                    # cannot lean back that far up high; lean back while descending
        along = np.tan(np.radians(lean)) if slant and lean > 0 else 0.0
        for lift, k in [(l, along) for l in (45.0, 34.0, 25.0)] + [(l, 0.0) for l in (45.0, 34.0, 25.0) if along]:          # cannot rise that high far out
            try:
                above = self.solve(self._at(b, r - k * lift), height + lift, wide, tilted, b + turn, [-b, 10.0, 30.0, 60.0 - tilted, turn])
                down = self.path(above, wide, (b, r - k * lift, height + lift, tilted, turn), (b, r, height, lean, turn), 14)
                break
            except Unreachable:
                if (lift, k) == (25.0, 0.0):
                    raise
        self.check([above, *down], pct)
        r_need = (robot.rig["workspace"]["x_min_mm"] - 10.0 - PAN_AXIS_X) / max(np.cos(np.radians(b)), 0.25)
        over = self.solve(self._at(b, float(np.clip(max(r, r_need), 152.0, 205.0))), robot.travel, wide, 0.0, b, [-b, 10.0, 30.0, 60.0, 0.0])         # first swing vertically to above nearby, then open and tilt over
        self.hand._travel(robot._hover_path(over, wide))
        self.arm.grip(pct)
        self.go([above], 0.5, pct)
        short = self.go(down, 0.5, pct).status == "contact" and self.state(wide)[2] > height + 7.0
        if not short:
            self.arm.grip(0.0, 0.5)
        gap = robot._gap()
        if short or not width - (10 if width > 33 else 5) < gap < width + 7:    # readings are low when wide open: the real arm holding the 38 mm base reads 31
            self.arm.grip(pct, 0.5)
            self.arm.comply()
            here = min(range(len(down)), key=lambda k: np.abs(down[k] - self.hand._q()).max())
            self.go(down[:here][::-1] + [above], 0.5, pct)
            raise SkillError("missed", "the fingers touched something on the way down; did not pinch" if short else f"missed it; the fingers closed to {gap:.0f} mm apart")
        self.arm.comply()
        self.pinched = width, np.array([FIXED_FACE_X + width / 2, 0.0, TIP_Z + tip])
        return self.pinched[1]

    @staticmethod
    def _at(b, r) -> np.ndarray:
        return np.array([PAN_AXIS_X + r * np.cos(np.radians(b)), r * np.sin(np.radians(b))])

    def state(self, local) -> tuple:
        """The hand as it is now, as the five numbers path takes."""
        q = self.hand._q()
        p, r = self.kin.pose(q)
        c = p + r @ local
        b, far = self.polar(c[:2])
        return b, far, float(c[2] - self.robot.env.surface.z(c[0], c[1])), self.lean(q), float(np.degrees(np.arctan2(r[1, 0], r[0, 0]))) - b

    def let_go(self, width, local, up=45.0):
        pct, self.pinched = self.robot.gripper.pct(width + 2 * SIDE), None
        self.arm.comply()
        self.arm.grip(pct, 0.4)
        now = self.state(local)
        upright = (*now[:3], 0.0, now[4])                                       # the fingers are on both sides of the part, so straightening in place does not touch it. Leaning back it cannot be raised high
        path = self.path(self.robot._ref()[:5], local, now, upright, 10)
        for far, rise in ((200.0, up), (185.0, up), (170.0, up), (185.0, 30.0), (170.0, 24.0)):             # near in, a high rise needs a little forward lean to reach; far out, pull back while rising
            try:
                more = self.path(path[-1], local, upright, (now[0], min(now[1], far), now[2] + rise, 15.0 if now[1] < 160 else 4.0, now[4]), 12)
                break
            except Unreachable:
                if rise == 24.0:
                    raise
        self.go(path + more, 0.5, pct)

    def give_up(self) -> None:
        """Stuck half way with something still pinched: lower it right there, lay it back on the table and recognise it again later. If it cannot be lowered, let go where it is."""
        if self.pinched is None:
            return
        (width, local), now = self.pinched, self.state(self.pinched[1])
        pct = self.robot.gripper.pct(width)
        for lean in (now[3], now[3] / 2, 0.0):
            try:
                self.go(self.path(self.robot._ref()[:5], local, now, (now[0], now[1], max(width / 2, 12.0) + 3.0, lean, now[4]), 16), 0.35, pct)
                break
            except (Unreachable, SafetyError):
                continue
        try:
            self.let_go(width, local)
        except (Unreachable, SafetyError):                                      # the fingers are already open; leave raising the hand to neutral
            pass

    def fetch(self, name: str, xy, others=(), near: float = 222.0) -> None:
        """Fetch a ring that is out of reach and set it down standing on free space. others are the positions of other things.
        Next to the base: wrist at -90 degrees with the camera outside, pinch vertically, lift over the post top and swing across. Rolled too far: wrist at 90 degrees, pinch leaning forward, lift a little, swing out there, then pull in."""
        ring, (b, r), failed = self.hand.parts.rings[name], self.polar(xy), None
        height, tip = min(ring.height / 2 + 0.8, 9.0), 4.0
        xmin = self.robot.rig["workspace"]["x_min_mm"] + 4.0
        free = [a for a in np.arange(-50.0, 50.1, 4.0) if self._at(a, near)[0] >= xmin and min([np.hypot(*(self._at(a, near) - p)) for p in others] + [99.0]) > 75]
        if not free:
            raise SkillError("crowded", "no free space on the table to put the fetched ring")
        way = min(free, key=lambda a: abs(a - b))
        wide, picked = np.array([FIXED_FACE_X + ring.outer / 2 + SIDE, 0.0, TIP_Z + tip]), None
        for lean in (0.0, 20.0, 28.0, 36.0, 44.0):                              # try pinching vertically first; if out of reach lean forward, the more the farther it reaches
            for turn in ((90.0, -90.0) if lean else (-90.0, 90.0)):             # vertical, the camera must face out or it jams on the base; leaning forward, facing out it hits the table first, so face in
                try:
                    q = self.solve(xy, height, wide, lean, b + turn, [-b, 40.0 if lean else 15.0, 0.0 if lean else 20.0, 60.0 - lean, turn])
                    if self.lowest(q, self.robot.gripper.pct(ring.outer + 2 * SIDE)) < LOW + 0.4:
                        raise SafetyError("the gripper would hit the table")
                    q_hi = self.solve(xy, height + (55.0 if not lean else 45.0), wide, lean, b + turn, q)
                    if self.jammed(q) or self.jammed(q_hi):
                        raise SafetyError("too close to the base, the wrist camera would jam")
                    picked = (lean, turn)
                    break
                except (Unreachable, SafetyError) as exc:
                    failed = exc
            if picked is not None:
                break
        if picked is None:
            raise SkillError("out_of_reach", f"the {self.hand.parts.names[name]} is at ({xy[0]:.0f}, {xy[1]:.0f}) mm, out of reach even leaning forward") from failed
        lean, turn = picked
        local, pct = self.pinch(xy, height, ring.outer, lean, turn, tip), self.robot.gripper.pct(ring.outer)
        now = self.state(local)
        if lean:                                                                # far out: lift a little above the table and swing out there; everything else is further in
            over, out, high = (now[0], now[1] - 8.0, now[2] + 6.0, now[3], now[4]), now[1] - 8.0, now[2] + 6.0
        else:                                                                   # near in: the post may stand along the way, so the ring bottom must be above its top before swinging, or it knocks the post over. Reach out only after the swing: far out it cannot rise that high
            over, out, high = (now[0], min(now[1], 190.0), now[2] + self.hand.parts.top + PASS, now[3], now[4]), float(np.clip(now[1], 165.0, 190.0)), 62.0
        self.go(self.path(self.robot._ref()[:5], local, now, over, 10), 0.4, pct)
        aside = (way, out, over[2], now[3], now[4])
        self.go(self.path(self.robot._ref()[:5], local, over, aside, 24), 0.4, pct)
        back = (way, near, high, 12.0 if lean else 0.0, now[4])
        self.go(self.path(self.robot._ref()[:5], local, aside, back, 30), 0.5, pct)
        self.go(self.path(self.robot._ref()[:5], local, back, (way, near, now[2] + 0.5, 12.0 if lean else 0.0, now[4]), 10), 0.4, pct)
        self.let_go(ring.outer, local)

    def blocks(self, p, peg, near: float = 205.0) -> bool:
        """Whether a thing standing at p is in the way when the post at peg is dragged straight back to near from the axis."""
        b, r = self.polar(peg)
        out, d = self._at(b, 1.0) - self._at(b, 0.0), np.asarray(p, float) - self._at(b, 0.0)
        return near - 45 < d @ out < r + 30 and abs(d @ [-out[1], out[0]]) < 52

    def pull(self, xy, others=(), on=(), near: float = 205.0) -> None:
        """The post is too far to reach vertically: leaning forward, pinch the flat ring from left and right (the rod of a bare post) and drag it straight back just above the table. No tall ring may be on it."""
        (b, r), (width, low), tip, failed = self.polar(xy), handle(self.hand.parts, self.hand.feel, on), 4.0, None
        height = low + tip                                                      # height of the pinch above the table
        if any(self.blocks(p, xy, near) for p in others):
            raise SkillError("crowded", "something is in front of the post; it cannot be dragged over")
        wide = np.array([FIXED_FACE_X + width / 2 + SIDE, 0.0, TIP_Z + tip])
        for lean in (12.0, 20.0, 28.0, 36.0, 44.0):                             # the more it leans the farther it reaches
            try:
                q = self.solve(xy, height, wide, lean, b + 90.0, [-b, 40.0, 0.0, 60.0 - lean, 90.0])
                if self.lowest(q, self.robot.gripper.pct(width + 2 * SIDE)) < LOW + 0.4:
                    raise SafetyError("the gripper would hit the table")
                self.solve(xy, height + 45.0, wide, lean, b + 90.0, q)
                break
            except (Unreachable, SafetyError) as exc:
                failed = exc
        else:
            raise SkillError("out_of_reach", f"the post is at ({xy[0]:.0f}, {xy[1]:.0f}) mm, out of reach even leaning forward") from failed
        local, pct = self.pinch(xy, height, width, lean, 90.0, tip), self.robot.gripper.pct(width)
        now = self.state(local)
        self.go(self.path(self.robot._ref()[:5], local, now, (now[0], near, now[2] + LIGHTLY, now[3], now[4]), 30), 0.4, pct)       # keep the same lean so the post does not tip with it
        self.let_go(width, local)

    def _grips(self, what: Lying, foot, axis, s: float, others=()) -> list[tuple]:
        """Pinch s from the bottom face. To turn it in the air so its bottom faces the arm and the post top faces away, how far the wrist turns for the pinch. Wrist angles 180 degrees apart pinch the same; take the one it can turn to, preferring the camera outside.
        A ring is the same at both ends; pick one as the bottom. Returns the ways that work, best first: (where to pinch, wrist turn when pinching, turn afterwards)."""
        ways = []
        for f, e in ((foot, axis), (foot + axis * what.length, -axis))[:1 if what.name == "peg" else 2]:
            at = f + e * s * np.cos(what.dip)
            a = float(np.degrees(np.arctan2(e[1], e[0]))) - self.polar(at)[0]
            near = min([np.hypot(*(at - p)) for p in others] + [99.0])                  # if something touches one side, pinch the far end
            for side in (-90.0, 90.0):
                turn = (a + side + 180.0) % 360.0 - 180.0
                t = float(np.clip(turn, *ROLL))
                ways.append((abs(turn - t) + max(0.0, 46.0 - near) + (0.0 if side < 0 else 6.0) + 0.02 * abs(t - side), at, t, side, abs(turn - t)))
        ways = [w[1:4] for w in sorted(ways, key=lambda w: w[0]) if w[4] <= CLOSE]
        if not ways:
            raise SkillError("angle", "the wrist cannot turn to a direction that can pinch it")
        return ways

    def _pinch_lying(self, what: Lying, ways, high: float) -> tuple:
        """Pinch it the first way that works, upright or, too far out for that, leaning forward a little. Right beside the base the wrist camera may be in the way of the best one; then with
        the camera on the other side. Returns (the point on the hand that holds it, wrist turn, turn afterwards)."""
        failed = None
        for at, turn, side in ways:
            for lean, tip in ((0.0, 9.0), (13.0, 6.0)):
                try:
                    return self.pinch(at, high, what.width, lean, turn, min(tip, high - LOW - 2.2)), turn, side
                except (Unreachable, SafetyError) as exc:
                    failed = failed or exc
        raise failed

    def _visible(self, b: float, places) -> bool:
        """Whether spots at these distances on bearing b are all fully visible with the arm moved aside to one side. places are [(distance from the axis, radius)]. Near the base and off to the left, both sides get hidden."""
        eye = self.robot.cam.centre
        foot, spots = np.asarray(self.robot.cam.to_robot(eye[:2])), []
        for r, size in places:                                      # things have height: in the picture the top leans away from below the camera, which for things near the base means towards the base
            p = self._at(b, r)
            spots += [(p, size), (foot + (p - foot) * eye[2] / (eye[2] - 34.0), size - 3)]
        return any(all(cv2.pointPolygonTest(self.hand._shadow(*s), (float(p[0]), float(p[1])), True) < -size - 6 for p, size in spots) for s in ASIDE)

    @staticmethod
    def _places(what: Lying, r: float) -> tuple[list, list]:
        """With the pinch point r from the axis: which spots it covers lying, and where it stands once upright. The bottom always faces in."""
        if what.name != "peg":                                      # for the tall ring r means its middle
            return [(r - 12, 14), (r + 12, 14)], [(STAND + 3, 14)]
        return [(r - what.hold, 20), (r + (what.length - what.hold), 6)], [(STAND, 20)]

    def lane(self, others, *views, near: float | None = None) -> float:
        """Which bearing has a lane along the arm's direction free of other things, visible both lying and once upright (views, see _places). Returns the bearing (degrees). With near, take the nearest one that is clear enough."""
        def room(b):
            out, left = np.array([np.cos(np.radians(b)), np.sin(np.radians(b))]), np.array([-np.sin(np.radians(b)), np.cos(np.radians(b))])
            gaps = [abs((np.asarray(p) - [PAN_AXIS_X, 0]) @ left) for p in others if 90 < (np.asarray(p) - [PAN_AXIS_X, 0]) @ out < 295]
            return min(gaps + [90.0]) - 0.15 * abs(b)

        xmin = self.robot.rig["workspace"]["x_min_mm"] + 4.0
        ways = [b for b in np.arange(-52.5, 52.6, 2.5) if all(self._visible(b, v) for v in views) and all(self._at(b, q)[0] >= xmin for v in views for q, _ in v)]
        best = max(ways, key=room, default=None)
        if best is None or room(best) < LANE - 0.15 * abs(best):
            raise SkillError("crowded", "other things are too close; no room to stand it up")
        wide = [b for b in ways if room(b) > LANE + 8 - 0.15 * abs(b)]
        return float(best if near is None or not wide else min(wide, key=lambda b: abs(b - near)))

    def stand(self, what: Lying, foot, axis, others=(), slide: float = 0.0) -> list:
        """Stand it up in one go: pinch vertically, lift, turn the wrist in the air so the bottom faces the arm, set it on the table; open the fingers a few mm, lean the hand back in place and pinch again, then push out while turning it upright. Returns where it stands [(position, radius)].
        Only leaning forward and back can turn something upright, so pinch leaning back first to get enough turn. slide moves the pinch point up by this many mm."""
        s = (what.hold if what.name == "peg" else 14.0) + slide
        ways = self._grips(what, foot, axis, s, others)
        high, (b, _) = what.radius * np.cos(what.dip) - s * np.sin(what.dip), self.polar(ways[0][0])
        r = 164.0 if what.name == "peg" else 150.0
        lane = self.lane(others, *self._places(what, r + (0.0 if what.name == "peg" else 4.0)), near=b)
        local, turn, side = self._pinch_lying(what, ways, high)
        self._carry(what, local, side - turn, high, (lane, r), others)
        local = self._lean_back(what, local, high, TILT[self._kind(what)][0])
        self._swing(what, local, s, *TILT[self._kind(what)])
        self.let_go(what.width, local)
        if what.name == "peg":
            self.hand.felt = what.on                                            # the post and the rings on it are standing again
        return [(self._at(lane, q), size) for q, size in self._places(what, r)[1]]

    @staticmethod
    def _kind(what: Lying) -> str:
        return "ring" if what.name != "peg" else "stack" if what.whole else "peg" if what.on else "bare"

    def _lean_back(self, what: Lying, local, high: float, lean: float) -> np.ndarray:
        """The thing lies on the table with the fingers on both sides: open them a few mm, lean the hand back to lean degrees in place and pinch again. Returns the point on the hand that holds it."""
        self.arm.comply()
        self.arm.grip(self.robot.gripper.pct(what.width + 2 * LOOSE), 0.4)
        self.pinched, now = None, self.state(local)
        tip, pct = float(local[2] - TIP_Z), self.robot.gripper.pct(what.width + 2 * LOOSE)
        for up in (0.0, 2.0, 4.0):                                              # leaning back lowers the fingertips a bit; if they would touch the table, pinch a bit higher
            wide = np.array([FIXED_FACE_X + what.width / 2 + LOOSE, 0.0, TIP_Z + tip - up])
            try:
                path = self.path(self.robot._ref()[:5], wide, now, (now[0], now[1], max(high, now[2] - 0.5), lean, now[4]), 14)
                self.check(path, pct)
                break
            except (Unreachable, SafetyError):
                if up == 4.0:
                    raise
        self.go(path, 0.5, pct)
        self.arm.grip(0.0, 0.5)
        if not what.width - (10 if what.width > 33 else 5) < self.robot._gap() < what.width + 7:
            raise SkillError("missed", f"re-pinching at another angle missed; fingers {self.robot._gap():.0f} mm apart")
        self.arm.comply()
        self.pinched = what.width, np.array([FIXED_FACE_X + what.width / 2, 0.0, wide[2]])
        return self.pinched[1]

    def lay_radial(self, what: Lying, foot, axis, to=None, slide: float = 0.0, others=()) -> list:
        """Backup way, step one: pick the lying thing up, turn the wrist and lay it with its axis along the arm, post top away. to is where (bearing, pinch distance from the axis); if not given, pick a free lane.
        slide moves the pinch along the axis. Returns the spots it now covers [(position, radius)], so photos can keep clear of them."""
        s = what.hold + slide
        ways = self._grips(what, foot, axis, s)
        high, r = what.radius * np.cos(what.dip) - s * np.sin(what.dip), 172.0 if what.name == "peg" else 148.0
        room = self._places(what, r)
        to = to or (self.lane(others, *room, near=self.polar(ways[0][0])[0]), r if what.name == "peg" else r + s - what.length / 2)          # for the tall ring r means its middle
        local, turn, side = self._pinch_lying(what, ways, high)
        return self._lay(what, local, side - turn, high, to, room[0])

    def _carry(self, what: Lying, local, spin: float, high: float, to, others=()) -> None:
        """Holding a lying thing: lift it, turn the wrist another spin degrees so the axis lies along the arm, and set it down at to (bearing, pinch distance from the axis) without letting go. others are standing things; passing them, lift above them all."""
        pct, now = self.robot.gripper.pct(what.width), self.state(local)
        way = [self._at(now[0] + (to[0] - now[0]) * k, now[1] + (to[1] - now[1]) * k) for k in np.linspace(0, 1, 9)]
        low = min([np.hypot(*(p - q)) for p in way for q in others] + [99.0]) > what.length / 2 + 38
        clear, fails = self.hand.parts.top + what.radius + 8.0, None
        for r, h in ([(215.0, high + 32.0)] if low else []) + [(r, h) for h in (clear, clear - 9.0, clear - 18.0, high + 32.0) for r in (200.0, 185.0, 170.0)]:            # far out, where it cannot rise that high, pull in while rising; failing that, pass a bit lower
            over = (now[0], min(max(now[1], 150.0), r), h, 0.0, now[4])
            spun, above = (now[0], over[1], h, 0.0, now[4] + spin), (to[0], to[1], h, 0.0, now[4] + spin)
            try:
                lift = self.path(self.robot._ref()[:5], local, now, over, 12)
                way = self.path(lift[-1], local, over, spun, 30)
                way += self.path(way[-1], local, spun, above, 24)
                self.check([*lift, *way], pct)
                break
            except (Unreachable, SafetyError) as exc:
                fails = exc
        else:
            raise fails
        self.go(lift, 0.5, pct)
        self.go(way, 0.85, pct)
        self.go(self.path(self.robot._ref()[:5], local, above, (to[0], to[1], high + 0.5, 0.0, spun[4]), 14), 0.4, pct)
        for _ in range(DOWN_AGAIN):                                             # a stiff joint feels like a touch: it stopped 24 mm up, the fingers opened, and leaning back from there was out of reach
            now = self.state(local)
            if now[2] < high + ON_DESK:
                return
            self.go(self.path(self.robot._ref()[:5], local, now, (to[0], to[1], high + 0.5, 0.0, now[4]), 14), 0.3, pct, landing=True)
        if self.state(local)[2] > high + ON_DESK:
            raise SkillError("blocked", "something keeps it from being set down")

    def _lay(self, what: Lying, local, spin: float, high: float, to, places) -> list:
        """Like _carry, but let go after setting down and move away. places are the [(distance from the axis, radius)] covered once down."""
        self._carry(what, local, spin, high, to)
        self.let_go(what.width, local)
        return [(self._at(to[0], q), size) for q, size in places]

    def ready(self, what: Lying, foot, axis, others=()):
        """Whether it already lies along the arm in a good spot with the post top away, ready for a tilted pinch. If so returns (bottom centre, axis, pinch distance along the axis, wrist turn), else None."""
        b = self.polar(foot + axis * what.length / 2)[0]
        out = np.array([np.cos(np.radians(b)), np.sin(np.radians(b))])
        if axis @ out < 0:
            if what.name == "peg":
                return None
            foot, axis = foot + axis * what.length, -axis                       # the tall ring is the same at both ends; take the inner end as the bottom
        s = what.hold if what.name == "peg" else 14.0                           # pinch the tall ring near its lower end: pressing it to the table then straightens it
        at = foot + axis * s * np.cos(what.dip)
        b, r = self.polar(at)
        off = (np.degrees(np.arctan2(axis[1], axis[0])) - b + 180.0) % 360.0 - 180.0         # degrees off the arm's direction
        left = np.array([-np.sin(np.radians(b)), np.cos(np.radians(b))])
        clear = all(abs((np.asarray(p) - [PAN_AXIS_X, 0]) @ left) > LANE - 8 for p in others)
        if abs(off) > 18 or not clear or not self._visible(b, self._places(what, r)[1]) or not 118 < r < (178 if what.name == "peg" else 164):
            return None
        return foot, axis, s, max(off - 90.0, ROLL[0])                          # camera facing out

    def raise_up(self, what: Lying, foot, axis) -> list:
        """Backup way, step two: it lies along the arm with the post top away. Pinch leaning back, push out while leaning forward so the bottom end goes down, and let go on touching the table. Returns where it stands [(position, radius)]."""
        found = self.ready(what, foot, axis)
        if found is None:
            raise SkillError("angle", "it is not lying along the arm's direction; cannot pinch it")
        foot, axis, s, turn = found
        at, high = foot + axis * s * np.cos(what.dip), what.radius * np.cos(what.dip) - s * np.sin(what.dip)
        b = self.polar(at)[0]
        lean, end = TILT[self._kind(what)]
        tip = 3.0
        while tip < 9.0:                                                        # reach the fingertips as low as possible without touching the table
            wide = np.array([FIXED_FACE_X + what.width / 2 + SIDE, 0.0, TIP_Z + tip + 0.5])
            if self.lowest(self.solve(at, high, wide, lean, b + turn, [-b, 20.0, 30.0, 65.0 - lean, turn]), self.robot.gripper.pct(what.width + 2 * SIDE)) < LOW:
                break
            tip += 0.5
        local = self.pinch(at, high, what.width, lean, turn, tip, True)
        self._swing(what, local, s, lean, end)
        self.let_go(what.width, local)
        return [(self._at(b, q), size) for q, size in self._places(what, 172.0)[1]]

    def _swing(self, what: Lying, local, s: float, lean: float, end: float) -> None:
        """Pinched leaning back s from the bottom, post top away: tilt some twenty degrees clear of the table first, then touch the bottom edge down and swing the hand in an arc about that edge to stand it up.
        The bottom edge must not drag outwards on the table: the mat is grippy and would pull it back over. At the end pull the hand in a bit more, so it turns upright between the fingers."""
        r, now, pct = what.radius, self.state(local), self.robot.gripper.pct(what.width)
        rise, off = (lambda a: s * np.sin(a) + r * np.cos(a)), (lambda a: s * np.cos(a) - r * np.sin(a))          # with the axis raised by a: how much higher and farther out the pinch is than the edge on the table
        last, first, fails = np.radians(end - now[3]) - what.dip, np.radians(22.0), None
        for more in (0.0, 8.0, 16.0, -10.0):
            foot = STAND + 18.0 - off(last) + more                              # where the grounded edge lands: once upright the hand is at about STAND
            far = foot + off(first)
            spots = [(now[1] + (far - now[1]) * k, a, 7.0) for k, a in zip(np.linspace(0, 1, 7), np.linspace(-what.dip, first, 7))]
            spots += [(foot + off(a) - 6.0 * k, a, 6.0 - 7.0 * k) for k, a in zip(np.linspace(0, 1, 10)[1:], np.linspace(first, last, 10)[1:])]
            way, q, here = [], self.robot._ref()[:5], now
            try:
                for away, a, gap in spots:
                    there = (now[0], away, rise(a) + gap, now[3] + np.degrees(a + what.dip), now[4])
                    way += self.path(q, local, here, there, 6)
                    q, here = way[-1], there
                push = self.path(q, local, here, (now[0], here[1] - 12.0, rise(np.radians(82.0)) - 1.5, end, now[4]), 16)
                self.check([*way, *push], pct)
                break
            except (Unreachable, SafetyError) as exc:
                fails = exc
        else:
            raise fails
        self.go(way, 0.5, pct, must=True, landing=True)
        self.hand.held = local
        self.go(push, 0.3, pct, (self.hand._rise(push[-1]), 1.5, 5.0))

    def strip(self, what: Lying, foot, axis, others=()) -> list:
        """The whole stack fell with the tall ring still on the post: pinch the ring, pull it off along the post and lay it down in free space. Returns the spots it now covers [(position, radius)]."""
        name, s = what.on[-1], what.length - 10.0
        ring, tall = self.hand.parts.rings[name], Lying(self.hand.parts, name)
        at, high, places = foot + axis * s * np.cos(what.dip), ring.outer / 2, self._places(tall, 148.0)
        try:
            lane = self.lane([foot, foot + axis * what.length * 0.6, *others], *places)
        except SkillError:                                                      # no other free space: pull it out and leave it there
            lane = None
        b, _ = self.polar(at)
        turn = _wrap(np.degrees(np.arctan2(axis[1], axis[0])) - 90.0 - b)
        turn = min((turn, turn + 180.0, turn - 180.0), key=lambda t: abs(t - np.clip(t, *ROLL)) + (0.0 if t < 0 else 3.0))           # the fingers are alike, so half a turn pinches the same way; use whichever side it can turn to, preferring the camera outside
        local = self.pinch(at, high, ring.outer, 0.0, float(np.clip(turn, *ROLL)), min(9.0, high - LOW - 2.2))
        pct, now = self.robot.gripper.pct(ring.outer), self.state(local)
        for far, lean in ((42.0, 0.0), (36.0, 0.0), (42.0, 12.0), (34.0, 22.0)):            # pulling out takes thirty-odd mm at least. Pulling towards the base, too close in means leaning forward a little
            eb, er = self.polar(at + axis * far)
            try:
                way = self.path(self.robot._ref()[:5], local, now, (eb, er, now[2] + 1.0, lean, now[4] + now[0] - eb), 24)
                up = self.path(way[-1], local, (eb, er, now[2] + 1.0, lean, now[4] + now[0] - eb), (eb, er, high + 30.0, max(lean, 8.0 if er < 140 else 0.0), now[4] + now[0] - eb), 12)
                self.check([*way, *up], pct)
                break
            except (Unreachable, SafetyError):
                if far == 34.0:
                    raise
        self.go(way, 0.35, pct, must=True)
        if lane is None:
            self.let_go(ring.outer, local)
            return [(at + axis * far, 16)]
        self.go(up, 0.4, pct)                                                   # lift straight up first, clear of the post top
        have = self.state(local)[4]
        return self._lay(tall, local, min((-90.0, 90.0), key=lambda t: abs(t - have) + (0.0 if t < 0 else 25.0)) - have, high, (lane, 148.0), places[0])

    def neutral(self) -> None:
        """Stopped half way, the wrist may still be turned and the gripper tilted: rise and square up first, then do other things."""
        local = np.array([FIXED_FACE_X + 15.0, 0.0, TIP_Z])
        now = self.state(local)
        turn = float(self.hand._q()[4])                                         # how far to turn back is taken from the wrist reading; going by direction would be half a turn off
        if abs(turn) < 3 and abs(now[3]) < 14:
            return
        self.arm.comply()
        seed, pct = self.robot._ref()[:5], self.arm.state()["measured"][5]
        for r, h in ((min(max(now[1], 150.0), 200.0), 78.0), (175.0, 72.0), (150.0, 66.0)):
            try:
                up = self.path(seed, local, now, (now[0], r, h, 6.0, now[4]), 16)
                self.go(up + self.path(up[-1], local, (now[0], r, h, 6.0, now[4]), (now[0], r, h, 4.0, now[4] - turn), 24), 0.5, pct)
                return
            except (Unreachable, SafetyError):                                  # failing to square up does not matter; moving aside will try again
                continue


# ---- entry point ----
def _too_far(hand, view) -> str | None:
    """Which standing thing the hand cannot reach. Places the stacking never grabs from (such as next to the base, see Envelope.allows_target) count too."""
    for name, xy in view.rings.items():
        if not hand.robot.env.allows_target(*xy):
            return name
        try:
            hand.reach_down(name, xy, 0.0)
        except (Unreachable, SafetyError):
            return name
    if view.on == hand.parts.order:                                 # all rings on: the tall ring would bump the gripper and cannot be dragged; take it off first
        return None
    held = hand.held
    try:
        name = hand.parts.order[0]
        hand.held = np.array([FIXED_FACE_X + hand.parts.rings[name].outer / 2, 0.0, TIP_Z - hand.feel["tip_mm"][name]])
        hand._catch_path(name, view.peg, 0.0, 0.0)
        to_peg(hand, view)                                          # the post has to be pinched and dragged before taking rings off
    except (Unreachable, SafetyError):
        return "peg"
    finally:
        hand.held = held
    return None


def _too_near(hand, view) -> bool:
    """Whether standing things are too close: they merge in the photo, or the fingers have no room when grabbing and stacking next."""
    parts, held = hand.parts, hand.held
    things = [(view.peg, parts.base / 2)] + [(p, parts.rings[n].outer / 2) for n, p in view.rings.items()]
    if any(np.hypot(*(a - p)) < r + s + GAP for a, r in things for p, s in hand._strangers()):          # touching other things on the table
        return True
    if any(np.hypot(*(a - b)) < r + s + GAP for i, (a, r) in enumerate(things) for b, s in things[:i]):
        return True
    try:
        for i in range(len(view.on), len(parts.order)):
            if parts.order[i] in view.rings:                            # one that lies on its side is not among them, and is stood up by itself
                hand.plan(PartsView(view.peg, parts.order[:i], {n: view.rings[n] for n in parts.order[i:] if n in view.rings}), parts.order[i])
    except SkillError as exc:
        return exc.code == "crowded"
    finally:
        hand.held = held
    return False


def _free_spot(hand, name: str, xy, others, fine=lambda p: True):
    """The free spot nearest xy that fits name, reachable and visible. others are where other things are, fine an extra requirement. None if none. On a crowded table, a tighter spot when no roomy one exists."""
    ground = sorted((Raiser._at(b, r) for r in (165.0, 185.0, 205.0, 225.0, 245.0) for b in np.arange(-40.0, 41.0, 8.0)), key=lambda p: np.hypot(*(p - xy)))
    for apart in (74.0, 64.0, 56.0):
        for spot in ground:
            if min(np.hypot(*(spot - p)) for p in others) < apart or not fine(spot) or hand._in_the_way(PartsView(None, (), {name: spot})) or not hand.clear_views([spot]):
                continue
            try:
                hand.reach_down(name, spot, 0.0)
                return spot
            except (Unreachable, SafetyError):
                continue
    return None


def _drag_near(hand, view, raiser, strays, say) -> None:
    """The post is too far: drag it closer. If the base cannot be reached vertically, pinch leaning forward and drag. A ring in the way is taken aside first this time."""
    parts, peg, (b, _) = hand.parts, view.peg, raiser.polar(view.peg)
    try:
        to_peg(hand, view)
        ways = [raiser._at(np.clip(b + d, -36, 36), r) for r in (192.0, 205.0, 178.0) for d in (0, 8, -8, 16, -16)]
        to = next((w for w in ways if not any(_hits(hand, peg, w, p, parts.rings[n].outer / 2 + 4) for n, p in view.rings.items()) and not any(_hits(hand, peg, w, p, 20) for p in strays)), None)
        blocking, fine = [n for n, p in view.rings.items() if _hits(hand, peg, ways[0], p, parts.rings[n].outer / 2 + 4)], lambda p: not _hits(hand, peg, ways[0], p, 24)
    except (Unreachable, SafetyError):
        to, blocking, fine = None, [n for n, p in view.rings.items() if raiser.blocks(p, peg)], lambda p: not raiser.blocks(p, peg)
        if not blocking:
            say("  the post is too far; dragging it closer")
            return raiser.pull(peg, strays, view.on)
    if to is not None:
        say("  the post is too far; dragging it closer")
        shift(hand, view, to)
        return None
    if not blocking:
        raise SkillError("crowded", "something is in front of the post; it cannot be dragged over")
    name = blocking[0]
    others = [(peg, parts.base / 2)] + [(p, parts.rings[n].outer / 2) for n, p in view.rings.items() if n != name] + hand._strangers()
    spot, turns = _free_spot(hand, name, view.rings[name], [p for p, _ in others] + strays, fine), hand._turns(view.rings[name], parts.rings[name].outer / 2, others)
    if spot is None or not turns:
        raise SkillError("crowded", f"the {parts.names[name]} is in front of the post and there is nowhere to move it")
    say(f"  the post is too far and the {parts.names[name]} is in front of it; moving that aside first")
    hand.carry(view, name, spot, turns[0])
    return None


def _make_room(hand, view) -> tuple | None:
    """When things are too close, pick a ring the fingers can get at and take it to free space. Returns (which ring, where to put it, wrist turn), or None."""
    parts, best = hand.parts, None
    for name, xy in view.rings.items():
        radius, rest = parts.rings[name].outer / 2, [(view.peg, parts.base / 2)] + [(p, parts.rings[n].outer / 2) for n, p in view.rings.items() if n != name] + hand._strangers()
        if min(np.hypot(*(xy - p)) - r for p, r in rest) - radius > 30:            # it has room around it; no need to move it
            continue
        spot = _free_spot(hand, name, xy, [p for p, _ in rest])
        if spot is None:
            continue
        solved = not _too_near(hand, PartsView(view.peg, view.on, {**view.rings, name: spot}))
        for turn in np.arange(ROLL[0], ROLL[1], 5.0):
            free = min(hand.room(xy, radius, turn, rest), 6.0)
            if free < 0.5 or best and (solved, free, -abs(turn)) <= best[0]:
                continue
            try:
                hand.reach_down(name, xy, turn)
            except (Unreachable, SafetyError):
                continue
            best = (solved, free, -abs(turn)), name, spot, float(turn)
    return best and best[1:]


def _survey(hand, expect=()) -> tuple[PartsView, list, list]:
    """Take photos to see what stands and what has fallen. First move to the side that does not hide expect (where things roughly are, [(position, radius)]); if not all is seen, shoot from elsewhere, three at most, and combine.
    Returns (standing, fallen, places with unrecognised things), fallen as in fallen. Unrecognised things must be avoided too."""
    view, down, odd, now, doubted = None, {}, [], -float(hand.robot._ref()[0]), None
    hides = {s: sum(cv2.pointPolygonTest(hand._shadow(*s), (float(p[0]), float(p[1])), True) > -size - 5 for p, size in expect) for s in ASIDE}
    first = min(ASIDE, key=lambda s: (hides[s], abs(s[0] - now)))
    second = min((s for s in ASIDE if s[0] * first[0] < 0), key=lambda s: (hides[s], abs(s[0] - first[0])))
    third = next(s for s in ASIDE if s[0] * first[0] > 0 and s != first)
    for spot in (first, second, third):
        scene = hand.snap(hand.aside(spots=[spot]))
        now = look_at_parts(scene, hand.parts, hand.felt)
        for found in fallen(scene, hand.parts, now) if now.note else []:
            down.setdefault(found[0].name, found)
        odd += now.unsure + _things(scene)
        view = now if view is None else merged(view, now, hand.parts) or (now if len(now.seen) > len(view.seen) else view)
        lying = {n for w, *_ in down.values() for n in (w.name, *w.on)}
        if spot == first and not view.note and (doubted := cannot_tell(scene, hand.parts, view)):          # it may lie where the arm hides it: look from the other side before believing that all is well
            continue
        if doubted in lying:
            view = _without(view, doubted, hand.parts)
        if not view.note or {"peg", *hand.parts.order} <= lying | {*view.rings, *view.on} | ({"peg"} if view.peg is not None else set()):
            break
    standing = {*view.rings, *view.on} | ({"peg"} if view.peg is not None else set())
    down = [d for d in down.values() if not {d[0].name, *d[0].on} & standing]
    known = [*view.rings.values(), *([view.peg] if view.peg is not None else []), *(f + a * w.length / 2 for w, f, a in down)]
    return view, down, [p for p in [*odd, *hand.strange] if min([np.hypot(*(p - k)) for k in known] + [99.0]) > 34]


def _things(scene) -> list[np.ndarray]:
    """Places in the photo that have something, whatever it is."""
    middles = [scene.cam.to_table((np.argwhere(real)[:, ::-1].mean(0) + corner)[None], 10.0)[0] for real, corner in _blobs(scene)]
    return [np.asarray(scene.cam.to_robot(m), float) for m in middles]


def can_rise(hand, scene) -> bool:
    """The arm is still folded and something on the table has fallen: rise to tidy only if all three are seen and raising the hand would not sweep them."""
    view = look_at_parts(scene, hand.parts, hand.felt)
    down = fallen(scene, hand.parts, view) if view.note else []
    if view.whole(hand.parts):                                      # most likely just the ring order is wrong and nothing has fallen: something far from the parts is another thing, such as the slot box of task 2; do not take it for a fallen part
        down = [d for d in down if min(np.hypot(*(d[1] - p)) for p in [view.peg, *view.rings.values()]) < 45]
    seen = {n for w, *_ in down for n in (w.name, *w.on)} | {*view.rings, *view.on} | ({"peg"} if view.peg is not None else set())
    far, half = START_SWEEP
    spots = [f + a * w.length * k for w, f, a in down for k in (0.0, 0.5, 1.0)]
    return {"peg", *hand.parts.order} <= seen and not hand._in_the_way(view) and all(p[0] - 20 >= far or abs(p[1]) - 20 >= half for p in spots)


def tidy(hand, say=print, steps: list | None = None, tries: int = 12) -> bool:
    """Tidy up by itself when something has fallen or rolled away, with a new photo after every step. Returns whether all three now stand, are recognised and are within reach. Records what it did into steps.

    Returning True without doing anything means all was fine. A thing that fails twice in a row is not tried again: returns False and waits for a person.
    """
    raiser, parts, failed, laid, tried, missed, expect = Raiser(hand), hand.parts, {}, {}, {}, set(), [(p, 20) for p in hand._known()]
    called, steps = (lambda what: "whole stack" if what.whole else parts.names.get(what.name, "post")), [] if steps is None else steps
    for _ in range(tries):
        if hand.robot.holding or hand.robot.at_rest():              # do not rise by itself when folded: what is in front cannot be seen fully
            return False
        try:
            raiser.neutral()
            view, down, strays = _survey(hand, expect)
        except (SafetyError, Unreachable) as exc:
            say(f"  the arm cannot get out of the way: {exc}")
            return False
        hand.view, hand.fresh = view, True
        if view.note and not down and not view.whole(parts):        # only the ring order is wrong: nothing to tidy, see cycles._misplaced
            say(f"  could not tell what has fallen: {view.note}")
            return False
        up = [*view.rings.values(), *([view.peg] if view.peg is not None else [])]
        expect = [(p, 20) for p in up] + [(f + a * k * w.length, 16) for w, f, a in down for k in (0.0, 1.0)]
        what, name = None, None
        try:
            if down:
                down.sort(key=lambda d: (failed.get(called(d[0]), 0), tried.get(called(d[0]), 0), d[0].name == "peg"))           # rings first so they do not block the post; leave what just failed for later
                (what, foot, axis), rest = down[0], [f + a * w.length * k for w, f, a in down[1:] for k in (0.1, 0.9)]
                name, others = called(what), [*up, *rest, *strays]
                steps.append(f"{name} fell")
                tried[name] = tried.get(name, 0) + 1
                spot = raiser.ready(what, foot, axis, others)
                if what.name != "peg" and parts.rings[what.name].height <= 20:
                    if not hand.push_flat(what.name, foot + axis * what.length / 2, axis, others, laid.get(name, 0)):
                        raise SkillError("on_edge", "standing on its edge and cannot be pushed")
                    laid[name] = laid.get(name, 0) + 1
                elif tried[name] <= 2:                              # stand it up in one go. If the pinch misses, next time pinch a little higher
                    say(f"  the {name} has fallen; standing it up")
                    expect = expect[:len(up)] + [(p, 16) for p in rest] + raiser.stand(what, foot, axis, others, 5.0 * failed.get(name, 0))
                elif what.whole and spot and tried[name] >= 6:      # the whole stack just will not stand up: pull the top ring off and stand them up one by one
                    say(f"  the whole stack has fallen; pulling the {parts.names[what.on[-1]]} off first")
                    expect = [(p, 20) for p in (foot, foot + axis * what.length * 0.6)] + raiser.strip(what, foot, axis, strays)
                elif spot and name not in missed:                   # it did not stay up twice; use the slower way: lay it squarely first, then pick it up tilted
                    say(f"  the {name} has fallen; standing it up another way")
                    missed.add(name)
                    expect = expect[:len(up)] + [(p, 16) for p in rest] + raiser.raise_up(what, foot, axis)
                    missed.discard(name)
                else:
                    say(f"  the {name} has fallen; turning it square first")
                    missed.discard(name)
                    ends = [foot + axis * (what.length / 2 + k) for k in (9.0, -9.0)]
                    far = [min([np.hypot(*(e - p)) for p in others] + [99.0]) for e in ends]
                    slide = 6.0 * min(failed.get(name, 0), 2) if what.whole else 0.0 if what.name == "peg" or min(far) > 52 else 9.0 if far[0] >= far[1] else -9.0              # normally pinch the middle, so it does not swing when lifted; pinch the far end only if something is next to it
                    expect = expect[:len(up)] + [(p, 16) for p in rest] + raiser.lay_radial(what, foot, axis, None, slide, others)
            else:
                name, near = _too_far(hand, view), _too_near(hand, view)
                if name is None and not near:
                    return True
                move = _make_room(hand, view) if near else None
                if not move and name is None:
                    say("  things on the table are too close for the fingers to get in")
                    return False
                if move:
                    ring, spot, turn = move
                    name = parts.names[ring]
                    steps.append(f"{name} next to something else")
                    say(f"  the {name} is too close to something else; moving it to free space")
                    hand.carry(view, ring, spot, turn)
                    expect = [(p, 20) for p in up]
                    continue
                steps.append(f"{parts.names.get(name, 'post')} too far")
                if name == "peg":
                    name = "post"
                    _drag_near(hand, view, raiser, strays, say)
                else:
                    others, ring, name = [p for n, p in view.rings.items() if n != name] + [view.peg, *strays], name, parts.names[name]
                    say(f"  the {name} is too far; fetching it")
                    raiser.fetch(ring, view.rings[ring], others)
        except (SkillError, SafetyError, Unreachable) as exc:
            failed[name] = failed.get(name, 0) + 1
            say(f"  could not tidy the {name}: {exc}")
            raiser.give_up()
            if failed[name] >= 2 and all(failed.get(called(d[0]), 0) >= 2 for d in down):
                return False
    try:                                                            # out of tries; the last one may have done it, so look once more
        raiser.neutral()
        view, down, _ = _survey(hand, expect)
    except (SafetyError, Unreachable):
        return False
    hand.view, hand.fresh = view, True
    return not down and view.whole(parts) and _too_far(hand, view) is None and not _too_near(hand, view)
