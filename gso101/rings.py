"""The post and the two rings: dimensions, and finding in a top-down photo where each is and which are already on.

All three are white. Two things are looked at: faces pointing up should be bright, and nowhere within the whole outline
(sides included) should it be the green of the mat. Sides are sometimes in shadow, so they need not be bright.
The base with the flat ring on it and the flat ring alone look about the same size from above, and one patch on its own
cannot be told apart, so the white patches of the photo are taken together and the most plausible arrangement is sought.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations

import cv2
import numpy as np
from scipy.optimize import minimize

from .vision import Scene


@dataclass(frozen=True)
class Ring:
    """Dimensions in mm."""
    outer: float
    hole: float
    height: float


@dataclass(frozen=True)
class Parts:
    """Dimensions in mm. The base is a truncated cone, narrower at the top, with the post standing in its middle."""
    base: float
    base_top: float
    base_height: float
    post: float
    post_height: float
    rings: dict[str, Ring]
    order: tuple[str, ...]          # bottom to top
    names: dict[str, str] = field(default_factory=dict)         # names shown to people

    @classmethod
    def from_task(cls, task: dict) -> "Parts":
        p = task["peg"]
        rings = {n: Ring(r["outer_mm"], r["hole_mm"], r["height_mm"]) for n, r in task["rings"].items()}
        parts = cls(p["base_mm"], p["top_mm"], p["base_height_mm"], p["post_mm"], p["post_height_mm"], rings, tuple(task["order"]),
                    {n: r.get("name", n) for n, r in task["rings"].items()})
        parts.check()
        return parts

    def check(self):
        """Say so early when the dimensions contradict each other; usually something was measured wrong or typed in the wrong field."""
        wrong = []
        if set(self.order) != set(self.rings) or len(self.order) != len(self.rings):
            wrong.append("order must list every ring exactly once")
        for name, r in self.rings.items():
            if r.hole <= self.post:
                wrong.append(f"{self.names.get(name, name)}: the hole {r.hole} is not larger than the post {self.post}, it cannot go on")
            if r.outer <= r.hole + 4:
                wrong.append(f"{self.names.get(name, name)}: the outer diameter {r.outer} is too close to the hole {r.hole}")
        if not self.post < self.base_top <= self.base:
            wrong.append("it must be post diameter < base top diameter <= base bottom diameter")
        if not wrong and self.level(self.order[-1]) >= self.top - 3:
            wrong.append("the post is too short to hold the top ring")
        if wrong:
            raise ValueError("the task 3 dimensions do not add up: " + "; ".join(wrong))

    @property
    def top(self) -> float:
        """Height of the top of the post above the table."""
        return self.base_height + self.post_height

    def level(self, name: str) -> float:
        """Height above the table of this ring's bottom face when all are on in order."""
        return self.base_height + sum(self.rings[n].height for n in self.order[:self.order.index(name)])

    def solids(self, on: tuple[str, ...] = (), stuck: str | None = None) -> list[tuple]:
        """The base plus the rings already on, bottom to top: (lower diameter, upper diameter, bottom height, top height, hole diameter). stuck is a ring resting on top of the post that has not slid down."""
        out, z = [(self.base, self.base_top, 0.0, self.base_height, 0.0)], self.base_height
        for n in on:
            r = self.rings[n]
            out.append((r.outer, r.outer, z, z + r.height, r.hole))
            z += r.height
        if z < self.top:
            out.append((self.post, self.post, z, self.top, 0.0))
        if stuck:
            r = self.rings[stuck]
            out.append((r.outer, r.outer, max(z, self.top), max(z, self.top) + r.height, r.hole))
        return out

    def loose(self, name: str) -> list[tuple]:
        """A ring standing alone on the table."""
        r = self.rings[name]
        return [(r.outer, r.outer, 0.0, r.height, r.hole)]


@dataclass
class PartsView:
    """What one photo shows. All positions are robot coordinates."""
    peg: np.ndarray | None                          # centre of the base
    on: tuple[str, ...]                             # rings already on the post, bottom to top
    rings: dict[str, np.ndarray]                    # rings still standing on the table
    note: str = ""                                  # what is wrong; empty means everything was recognised
    seen: list = field(default_factory=list)        # for drawing: (name, shape, table coordinates, match score)
    unsure: list = field(default_factory=list)      # where something probably is but was not recognised for sure; the hand must avoid it

    def whole(self, parts: "Parts") -> bool:
        """The post and every ring were recognised. A wrong ring order still counts: that is a wrong stack, not a failure to see."""
        return self.peg is not None and {*self.on, *self.rings} == set(parts.order)


STRANGER = 18.0             # other things on the table are represented by circles; radius of each, mm
_CIRCLE = np.c_[np.cos(np.linspace(0, 2 * np.pi, 48, endpoint=False)), np.sin(np.linspace(0, 2 * np.pi, 48, endpoint=False))] / 2
OUT, ANY, WHITE = 0, 1, 2


class _Model:
    """What each pixel of the photo should be if these truncated cones stood somewhere on the table: outside, anything, or white. Drawn from low to high, the higher covering the lower."""

    def __init__(self, cam, solids, loose: bool, at, shape, corner, zoom):
        self.at, self.shape, self.steps = np.asarray(at, float), shape, []
        rings = {}

        def circle(d, z):       # the circle's position in the enlarged image, and how it changes with (x, y)
            if (d, z) not in rings:
                p = np.vstack([np.c_[_CIRCLE * d + self.at, np.full(48, z)], [[*self.at + s, z] for s in ((-5, 0), (5, 0), (0, -5), (0, 5))]])
                uv = (cam.project(p) - corner + 0.5) * zoom - 0.5
                rings[d, z] = uv[:48], np.c_[uv[49] - uv[48], uv[51] - uv[50]] / 10
            return rings[d, z]

        for low, high, z0, z1, hole in solids:
            self.steps += [((circle(low, z0), circle(high, z1)), ANY), ((circle(high, z1),), WHITE)]
            if hole:
                self.steps.append(((circle(hole, z1),), ANY))
                if loose:               # a ring alone on the table: what shows of the mat straight through its hole is certainly not white
                    _, through = cv2.intersectConvexConvex(*(cv2.convexHull(circle(hole, z)[0].astype(np.float32)) for z in (z1, z0)))
                    if through is not None and len(through) >= 3:
                        self.steps.append((((through.reshape(-1, 2), circle(hole, z1)[1]),), OUT))

    def draw(self, xy) -> np.ndarray:
        canvas, move = np.zeros(self.shape, np.uint8), np.asarray(xy, float) - self.at
        for circles, value in self.steps:
            p = np.vstack([uv + turn @ move for uv, turn in circles]).astype(np.float32)
            cv2.fillConvexPoly(canvas, np.round((cv2.convexHull(p) if len(circles) > 1 else p) * 16).astype(np.int32), value, lineType=cv2.LINE_8, shift=4)
        return canvas


def _beside_mat(bgr) -> tuple[np.ndarray, np.ndarray]:
    """How much each pixel differs from the mat around it: (brightness, green to red)."""
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (3, 3), 0), cv2.COLOR_BGR2LAB)
    h, w = lab.shape[:2]
    small = cv2.resize(lab, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
    return tuple(lab[..., k].astype(np.int16) - cv2.resize(cv2.medianBlur(small[..., k], 61), (w, h), interpolation=cv2.INTER_LINEAR) for k in (0, 1))


def not_mat(bgr) -> np.ndarray:
    """Places that are not mat: not as green as the surrounding mat, and not a shadow (shadows are much darker). The shaded sides of white parts count too.

    Where the mat reflects light it turns greyish, about as green as white, and only brightness can tell: much brighter than the surroundings also counts.
    """
    light, green = _beside_mat(bgr)
    # bright edges bloom a little in real photos; take a larger colour difference, or an empty post and one with the flat ring are hard to tell apart
    return ((green > 14) & (light > -30) | (light > 38)).astype(np.uint8)


def in_shade(bgr) -> np.ndarray:
    """What is dark but not green: a side face turned away from the light, far from the middle of the picture. Shadows on the mat stay greenish. Black cables look the same,
    so this only excuses a side face that should be there and looks too dark; nothing is recognised by it."""
    light, green = _beside_mat(bgr)
    return (green > 22) & (light > -75)


def strangers(scene: Scene, ours, bodies=()) -> list[np.ndarray]:
    """Things in the photo that are neither post nor ring; hand and parts must avoid them. ours is where post and rings are. Each thing is covered by a few circles of radius STRANGER mm, returned as points.

    Only the outline in the photo is used and the height is unknown, so it takes up a bit more than the real thing, which serves as margin.
    bodies are (shape, position) of the post and each ring: they are erased from the photo first, or a ring next to something else would merge with it and count as part of it."""
    cam, ours, out = scene.cam, [np.asarray(p, float)[:2] for p in ours], []
    solid = (not_mat(scene.image) & scene.visible).astype(np.uint8)
    turn = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    for solids, xy in bodies:
        x, y = cam.from_robot(np.asarray(xy, float)[:2])
        rims = np.vstack([np.c_[x + (d / 2 + 2) * np.cos(turn), y + (d / 2 + 2) * np.sin(turn), np.full(len(turn), z)] for low, high, z0, z1, _ in solids for d, z in ((low, z0), (high, z1))])
        cv2.fillConvexPoly(solid, np.round(cv2.convexHull(cam.project(rims).astype(np.float32))).astype(np.int32), 0)
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, middles = cv2.connectedComponentsWithStats(cv2.morphologyEx(solid, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    mm = cam.mm_per_px(*cam.to_table([[cam.size[0] / 2, cam.size[1] / 2]])[0])
    for i in range(1, n):
        if stats[i, 4] * mm**2 < 120:                                           # threads and reflections on the mat
            continue
        middle = np.asarray(cam.to_robot(cam.to_table(middles[i][None], 0.0)[0]), float)
        if any(np.hypot(*(middle - p)) < 34 for p in ours):
            continue
        edge = max(cv2.findContours((labels == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)[:, 0].astype(float)
        around = np.array([cam.to_robot(q) for q in cam.to_table(cv2.boxPoints(cv2.minAreaRect(edge.astype(np.float32))).astype(float), 0.0)], float)
        out.append(middle)
        for a, b in zip(around, np.roll(around, -1, 0)):                        # pull the four sides in by one radius; if they are far apart, add points in between
            for k in np.linspace(0, 1, max(1, int(np.hypot(*(b - a)) // 30)), endpoint=False):
                p = a + (b - a) * k
                away = p - middle
                if (far := float(np.hypot(*away))) > STRANGER:
                    out.append(middle + away * (far - STRANGER) / far)
    return out


def _fit(cam, blob, solid, solids, loose, visible, shade=None):
    """Adjust the position until photo and drawing look most alike. Returns (x, y, match of the up-facing faces, overall match, share not hidden), all 0-1."""
    zoom, (ys, xs) = 2, np.nonzero(blob)
    x0, y0, x1, y1 = max(0, xs.min() - 30), max(0, ys.min() - 30), min(blob.shape[1], xs.max() + 31), min(blob.shape[0], ys.max() + 31)
    size = ((x1 - x0) * zoom, (y1 - y0) * zoom)
    seen = cv2.resize(visible[y0:y1, x0:x1], size, interpolation=cv2.INTER_NEAREST) > 0
    white, body = ((cv2.resize(m[y0:y1, x0:x1].astype(np.float32), size, interpolation=cv2.INTER_LINEAR) > 0.5) & seen for m in (blob, solid))
    dim = np.zeros(white.shape, bool) if shade is None else (cv2.resize(shade[y0:y1, x0:x1].astype(np.float32), size, interpolation=cv2.INTER_LINEAR) > 0.5) & ~body
    widest = max(solids, key=lambda s: s[1])            # the centre of the largest up-facing face is about the centre of this white patch
    start = cam.to_table([[xs.mean(), ys.mean()]], widest[3])[0]
    model = _Model(cam, solids, loose, start, white.shape, np.array([x0, y0]), zoom)

    def match(p):
        want = model.draw(p)
        top, whole = want == WHITE, (want > OUT) & seen
        whole = whole & (top | ~dim)                    # a side face in the shade does not count as missing
        tops = np.count_nonzero(top & white) / max(1, np.count_nonzero(top & seen) + np.count_nonzero((want == OUT) & white))
        both = np.count_nonzero(whole & body)
        return tops, 0.6 * tops + 0.4 * both / max(1, np.count_nonzero(whole) + np.count_nonzero(body) - both)

    tries = [start + np.array([dx, dy]) for dx in (-6, 0, 6) for dy in (-6, 0, 6)]          # a quick look first; if it is far off, do not refine
    scores = [match(t) for t in tries]
    k = int(np.argmax([v for _, v in scores]))
    if scores[k][1] < 0.45:
        return float(tries[k][0]), float(tries[k][1]), *scores[k], 1.0
    start = tries[k]
    best = minimize(lambda p: -match(p)[1], start, method="Nelder-Mead", options={"initial_simplex": [start, start + [3, 0], start + [0, 3]], "xatol": 0.05, "fatol": 1e-4, "maxiter": 70})
    want = model.draw(best.x) > OUT
    return float(best.x[0]), float(best.x[1]), *match(best.x), float((want & seen).sum() / max(1, want.sum()))


MIN_MATCH = 0.82        # below this match score it is not accepted
WEAK = 0.8              # a confident recognition scores above 0.95, a barely passable one 0.8-0.9
HOLE = 6.0              # the hole must be at least this much darker than the ring face around it (0-100) to count as lying flat or standing: standing 20 and more in real photos, on its side 1 at most
LOST = 0.02             # subtracted from the total for each thing unaccounted for: between similar explanations, prefer the one where everything is accounted for
TIE = 0.03                  # when two stackings cannot be told apart, the one in the wrong order scores this much less
EDGE = 0.6              # a flat ring on its edge must match at least this much of the outline. Real photos exceed 0.95; in simulation the sides are too dark, only 0.6-0.7
JOIN_MM = 11.0          # white patches closer than this count as one stack: what separates them is the shadow on a side face
APART_MM = 3.0          # if not everything is recognised that way, two things may be very close: split at this distance and try again


def hole_depth(scene: Scene, ring: Ring, xy) -> float:
    """How much darker the hole of a ring standing on the table is than the face around it (brightness 0-100). A ring lying on its side has no hole in the middle: 1 at most in real photos.

    What counts is the darkest tenth of the hole. Far from below the camera one looks into a deep hole from the side and mostly sees its wall, in the light: 41 cm out on the real desk (2027-01-01) the
    middle of the tall ring's hole was 5.5 to 6.7 darker than the face, so every other photo was taken for a ring on its side; its darkest tenth was 20 darker."""
    light = cv2.GaussianBlur(cv2.cvtColor(scene.image, cv2.COLOR_BGR2LAB)[..., 0], (0, 0), 0.7)

    def inside(a, b):               # brightness between diameters a and b at the height of the ring face
        d, t = np.meshgrid(np.linspace(a, b, 8), np.linspace(0, 2 * np.pi, 40, endpoint=False))
        uv = scene.cam.project(np.c_[xy[0] + d.ravel() / 2 * np.cos(t.ravel()), xy[1] + d.ravel() / 2 * np.sin(t.ravel()), np.full(d.size, ring.height)]).astype(np.float32)
        return cv2.remap(light, uv[:, 0], uv[:, 1], cv2.INTER_LINEAR).ravel() / 2.55

    return float(np.median(inside(ring.hole + 4, min(ring.hole + 12, ring.outer - 3))) - np.percentile(inside(0, 0.8 * ring.hole), 10))


def look_at_parts(scene: Scene, parts: Parts, expect: tuple[str, ...] | None = None) -> PartsView:
    """Find the post and the rings. If not all are recognised, note says why; positions are given only for those recognised for sure.

    expect is the rings the hand has just felt going on. Between similar explanations it is preferred; if the photo clearly disagrees, the photo wins.
    """
    view = _recognise(scene, parts, expect)
    if view.note or view.peg is None or not view.on:
        return view
    from .upright import not_on_after_all                          # not at the top: upright builds on this module
    return not_on_after_all(scene, parts, view)


def _recognise(scene: Scene, parts: Parts, expect) -> PartsView:
    joined = _pieces(scene, parts, JOIN_MM)
    view = _look(scene, parts, expect, *joined)
    if "not found" in view.note:                       # two things may be very close and have merged into one patch. If they can be split, recognise again
        known = lambda v: len(v.on) + len(v.rings) + (v.peg is not None)
        apart = _pieces(scene, parts, APART_MM)
        if len(apart[2]) > len(joined[2]):
            again = _look(scene, parts, expect, *apart)
            if not again.note:
                return again
            view = again if known(again) > known(view) else view          # not everything recognised either way: still use the one that sees more; e.g. a wrong ring order must be known in order to redo it
        cut = _cut(scene, parts)                    # really touching with no gap: cut at the narrowest place
        if len(cut[2]) > len(apart[2]):
            again = _look(scene, parts, expect, *cut)
            if not again.note:
                return again
            view = again if known(again) > known(view) else view
    return view


def _pieces(scene: Scene, parts: Parts, join: float) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """The white patches of the photo; closer than join mm counts as one. Returns (labels including a surrounding rim, labels of the white only, the patches whose size is like a part)."""
    cam, mask = scene.cam, scene.masks["white"]
    scale = 1 / cam.mm_per_px(*cam.to_table([[cam.size[0] / 2, cam.size[1] / 2]])[0])        # pixels per mm
    k = 2 * int(round(join * scale / 2)) + 1
    n, near = cv2.connectedComponents(cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))))
    labels = near * mask
    area = np.bincount(labels.ravel(), minlength=n) / scale**2
    small, large = 0.45 * np.pi / 4 * min(r.outer**2 - r.hole**2 for r in parts.rings.values()), 3.5 * np.pi / 4 * parts.base**2
    return near, labels, [i for i in sorted(range(1, n), key=lambda i: -area[i]) if small < area[i] < large][:6]


def _cut(scene: Scene, parts: Parts) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Like _pieces, but cut apart things that touch: fill the holes, shave inwards ring by ring until it breaks into pieces, and give each pixel to the nearest piece. Round things touching always have a narrow section between them."""
    cam, mask = scene.cam, scene.masks["white"]
    scale = 1 / cam.mm_per_px(*cam.to_table([[cam.size[0] / 2, cam.size[1] / 2]])[0])
    full = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(full, cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, cv2.FILLED)
    n, whole, stats, _ = cv2.connectedComponentsWithStats(full)
    small, seeds, count = np.pi / 4 * min(r.outer for r in parts.rings.values())**2 * scale**2, np.zeros(mask.shape, np.int32), 0
    for i in range(1, n):
        if stats[i, 4] < 0.4 * small:
            continue
        one, bits, m = (whole == i).astype(np.uint8), None, 2
        for deep in range(2, int(min(r.outer for r in parts.rings.values()) / 2 * scale) - 2) if stats[i, 4] > 1.5 * small else ():
            m, bits, size, _ = cv2.connectedComponentsWithStats(cv2.erode(one, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * deep + 1, 2 * deep + 1))))
            if np.count_nonzero(size[1:, 4] > 12) != 1:
                break
        if m < 3 or bits is None:                   # cannot be cut: it is one piece
            bits, m, size = one, 2, np.array([[0] * 5, [0, 0, 0, 0, 99]])
        for k in range(1, m):
            if size[k, 4] > 12:
                count += 1
                seeds[bits == k] = count
    if not count:
        return seeds, seeds, []
    _, which = cv2.distanceTransformWithLabels((seeds == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    owner = np.zeros(which.max() + 1, np.int32)
    owner[which[seeds > 0]] = seeds[seeds > 0]
    k = 2 * int(round(APART_MM * scale / 2)) + 1
    near = owner[which] * (cv2.dilate(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0)
    labels, area = near * mask, np.bincount((near * mask).ravel(), minlength=count + 1) / scale**2
    least, most = 0.45 * np.pi / 4 * min(r.outer**2 - r.hole**2 for r in parts.rings.values()), 3.5 * np.pi / 4 * parts.base**2
    return near, labels, [i for i in sorted(range(1, count + 1), key=lambda i: -area[i]) if least < area[i] < most][:6]


def _look(scene: Scene, parts: Parts, expect, near, labels, blobs) -> PartsView:
    """near, labels, blobs: see _pieces."""
    cam = scene.cam
    ours = cv2.dilate(near.astype(np.float32), np.ones((9, 9), np.uint8)).astype(np.int32)          # side faces reach a little farther from the white face; they belong to the same stack
    solid = not_mat(scene.image) & scene.visible
    # what the post may look like: which rings are on it, and whether one rests on top of the post without having slid down
    states = [(tuple(p), None) for k in range(len(parts.rings) + 1) for p in permutations(parts.order, k)]
    states += [(on, r) for on, _ in states for r in parts.order if r not in on]
    shapes = {("peg", s): (parts.solids(*s), False) for s in states}
    shapes.update({("ring", r): (parts.loose(r), True) for r in parts.order})
    shade = in_shade(scene.image)
    fits = {(i, key): _fit(cam, labels == i, solid * (ours == i), *shape, scene.visible, shade) for i in blobs for key, shape in shapes.items()}

    # try each white patch as each thing and keep the highest total. Only the excess over WEAK counts, so two barely passable explanations cannot beat one very certain one
    # unrecognised white patches cost nothing: there may be other things on the table
    best, chosen = -np.inf, {}
    for peg in [None, *blobs]:
        for on, stuck in states if peg is not None else [((), None)]:
            loose, others = [r for r in parts.order if r not in on and r != stuck], [i for i in blobs if i != peg] + [None] * len(parts.order)
            for where in set(permutations(others, len(loose))):
                pairs = [(i, ("ring", r)) for i, r in zip(where, loose) if i is not None] + ([(peg, ("peg", (on, stuck)))] if peg is not None else [])
                if any(fits[p][2] < MIN_MATCH for p in pairs):
                    continue
                total = sum(fits[p][3] - WEAK for p in pairs) - LOST * (len(loose) - sum(i is not None for i in where) + 2 * (peg is None))
                total += 2 * LOST * (peg is not None and stuck is None and on == expect)
                total -= TIE * (peg is not None and on != parts.order[:len(on)])           # with the stack right below the lens both stackings have nearly the same outline; when close, trust the right one
                if total > best + 1e-9:
                    best, chosen = total, dict(pairs)
    view, trouble = PartsView(None, (), {}), []
    for i, (kind, what) in chosen.items():
        x, y, score, _, share = fits[i, (kind, what)]
        if share < 0.9:
            trouble.append(f"{'the post' if kind == 'peg' else parts.names[what]} is partly hidden by the arm")
            continue
        if kind == "ring" and hole_depth(scene, parts.rings[what], (x, y)) < HOLE:
            trouble.append(f"no hole seen in the middle of the {parts.names[what]}; it may be lying on its side")
            continue
        view.seen.append(((kind, what), (x, y), round(score, 3)))
        if kind == "ring":
            view.rings[what] = np.asarray(cam.to_robot((x, y)), float)
            continue
        view.peg, view.on, stuck = np.asarray(cam.to_robot((x, y)), float), what[0], what[1]
        if stuck:
            trouble.append(f"the {parts.names[stuck]} is resting on top of the post and has not slid down")
        if view.on != parts.order[:len(view.on)]:
            trouble.append("the rings on the post are in the wrong order; please take them off and put them back")
    if not trouble:
        lost = [] if view.peg is not None else ["the post"]
        lost += [parts.names[r] for r in parts.order if r not in view.on and r not in view.rings]
        trouble = ["not found: " + ", ".join(lost)] if lost else []
    view.note = "; ".join(trouble)
    return view


def merged(a: PartsView, b: PartsView, parts: Parts) -> PartsView | None:
    """One photo is taken with the arm aside to the left and one to the right, and each may have something hidden: put them together. If the two disagree (positions far apart, or one says on the post and the other on the table), do not merge: return None."""
    if a.peg is not None and b.peg is not None and (np.hypot(*(a.peg - b.peg)) > 6 or a.on != b.on):
        return None
    if any(np.hypot(*(a.rings[n] - b.rings[n])) > 6 for n in a.rings if n in b.rings) or any("not found" not in v.note and "hidden" not in v.note for v in (a, b) if v.note):
        return None
    one = a if a.peg is not None else b
    rings = {**b.rings, **a.rings}
    if one.peg is None or set(one.on) & set(rings):
        return None
    lost = [parts.names[n] for n in parts.order if n not in one.on and n not in rings]
    kinds = {s[0] for s in a.seen}
    return PartsView(one.peg, one.on, rings, "not found: " + ", ".join(lost) if lost else "", [*a.seen, *(s for s in b.seen if s[0] not in kinds)])


def on_edge(scene: Scene, ring: Ring, others=()) -> tuple[np.ndarray, np.ndarray] | None:
    """Find a flat ring standing on its edge like a coin: a rectangle seen from above. Returns (centre, axis direction), or None. others are positions of other things; anything very close to them is ignored."""
    cam, solid, r = scene.cam, not_mat(scene.image) & scene.visible, ring.outer / 2
    n, labels, stats, _ = cv2.connectedComponentsWithStats(solid.astype(np.uint8))
    size, found = ring.outer * ring.height * cam.mm_per_px(*cam.to_table([[cam.size[0] / 2, cam.size[1] / 2]])[0]) ** -2, []
    round_ = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    for i in range(1, n):
        if not 0.6 * size < stats[i, 4] < 2.2 * size:
            continue
        x0, y0, w, h = stats[i, 0] - 12, stats[i, 1] - 12, stats[i, 2] + 24, stats[i, 3] + 24
        real = labels[max(0, y0):y0 + h, max(0, x0):x0 + w] == i
        corner = np.array([max(0, x0), max(0, y0)])
        box = cv2.boxPoints(cv2.minAreaRect(np.argwhere(labels == i)[:, ::-1].astype(np.float32)))
        sides = sorted(((box[1] - box[0]), (box[2] - box[1])), key=np.linalg.norm)
        a, b = cam.to_table(np.array([box.mean(0), box.mean(0) + sides[0] / max(np.linalg.norm(sides[0]), 1e-6) * 20]), r)
        if min((np.hypot(*(cam.to_robot(a) - p)) for p in others), default=99) < 25:
            continue

        def alike(p):
            t, side = np.array([np.cos(p[2]), np.sin(p[2])]), np.array([-np.sin(p[2]), np.cos(p[2])])
            rim = np.vstack([np.c_[p[:2] + s * ring.height / 2 * t + np.outer(r * np.cos(round_), side), r + r * np.sin(round_)] for s in (-1, 1)])
            want = np.zeros(real.shape, np.uint8)
            cv2.fillConvexPoly(want, np.round(cv2.convexHull((cam.project(rim) - corner).astype(np.float32)) * 16).astype(np.int32), 1, shift=4)
            return np.count_nonzero(want & real) / max(1, np.count_nonzero(want | real))

        start = np.array([*a, np.arctan2(b[1] - a[1], b[0] - a[0])])
        best = minimize(lambda p: -alike(p), start, method="Nelder-Mead", options={"initial_simplex": [start, start + [4, 0, 0], start + [0, 4, 0], start + [0, 0, 0.3]], "xatol": 0.05, "fatol": 1e-4, "maxiter": 120})
        found.append((-best.fun, best.x))
    if not found or max(f[0] for f in found) < EDGE:
        return None
    x, y, a = max(found, key=lambda f: f[0])[1]
    centre, ahead = (np.asarray(cam.to_robot(p), float) for p in ((x, y), (x + np.cos(a), y + np.sin(a))))
    return centre, (ahead - centre) / np.hypot(*(ahead - centre))


def annotate(scene: Scene, view: PartsView, parts: Parts) -> np.ndarray:
    """Draw the recognised outlines, for a person to check."""
    img = scene.image.copy()
    for (kind, what), (x, y), score in view.seen:
        colour = (0, 220, 255) if kind == "peg" else (255, 0, 255)
        for low, high, z0, z1, _ in parts.solids(*what) if kind == "peg" else parts.loose(what):
            rim = [np.c_[_CIRCLE * d + [x, y], np.full(48, z)] for d, z in ((low, z0), (high, z1))]
            cv2.polylines(img, [np.round(cv2.convexHull(scene.cam.project(np.vstack(rim)).astype(np.float32))).astype(np.int32)], True, colour, 1, cv2.LINE_AA)
        u, v = (int(c) for c in scene.cam.project([[x, y, 0]])[0])
        text = "+".join(["peg", *what[0]]) + (f" ({what[1]} stuck)" if what[1] else "") if kind == "peg" else what
        cv2.putText(img, f"{text} ({x:.0f},{y:.0f}) {score:.2f}", (u + 34, v - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
    return img
