"""Anything on the table: cut it out of the photo and measure which part of the table it covers and roughly how tall it
is. No need to know beforehand what it is, how big, or what colour.

The overhead camera gives only one photo and objects have height: their top faces lean outwards, so the outline alone
cannot tell "large and flat" from "small and tall".
One more look with the wrist camera from another angle: whatever explains both pictures is the real size and height.
Only things as green as the mat, and transparent things, cannot be recognised.

Shapes are always treated as straight-sided columns (top-view outline x height). A ball, a cone or a bottle lying down
is none of these, but for gripping it is enough to know where it is narrow and how tall it is.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

SMALLEST = 60.0         # anything smaller than this many mm² is taken for a thread or a reflection
JOIN = 5                # patches closer than this many pixels are one object: a green label or glare on a bottle cuts it apart
NEAR_PX = 40.0          # if the point given by the model is within this many pixels of a patch, it means that patch
HEIGHTS = np.arange(4.0, 84.0, 4.0)         # try these heights in mm first, then search finely around the best one
SLIDES = np.arange(-6.0, 7.0, 3.0)          # the two cameras disagree by a few millimetres about the same place; solve for that too
FALLBACK = 25.0         # assume this height when the wrist camera cannot see clearly
GOOD = 0.62             # the measured height counts only if the two pictures agree this well


@dataclass
class Thing:
    """One object. All positions are robot coordinates in mm."""
    mask: np.ndarray                        # which pixels of the overhead photo it is
    pixel: tuple[float, float]              # its centre in the photo
    low: np.ndarray                         # the area it covers if its outline is taken to lie on the table (convex polygon)
    high_from: tuple = field(default=())    # (camera, outline pixels), needed to convert for another height
    height: float = FALLBACK
    sure: float = 0.0                       # how reliable the height is, 0 means not measured

    def foot(self, height: float | None = None) -> np.ndarray:
        """The area it really occupies on the table if it is this tall (convex polygon, robot coordinates).

        The outline of a straight-sided object in the photo is what its bottom and top faces sweep together. Take the outline once as lying on the table and once as being at the height of the top face; where the two overlap is the object itself."""
        cam, edge = self.high_from
        top = hull_of(cam.to_robot(p) for p in cam.to_table(edge, self.height if height is None else height))
        area, both = cv2.intersectConvexConvex(self.low.astype(np.float32), top.astype(np.float32))
        return both[:, 0].astype(float) if both is not None and area > 0.2 * cv2.contourArea(self.low.astype(np.float32)) else self.low

    @property
    def xy(self) -> np.ndarray:
        return centre_of(self.foot())


def hull_of(points) -> np.ndarray:
    return cv2.convexHull(np.array(list(points), np.float32))[:, 0].astype(float)


def centre_of(polygon) -> np.ndarray:
    """Area centre of a polygon."""
    m = cv2.moments(np.asarray(polygon, np.float32).reshape(-1, 1, 2))
    return np.array([m["m10"], m["m01"]]) / m["m00"] if m["m00"] > 1e-6 else np.asarray(polygon, float).mean(0)


def _thing(cam, mask) -> Thing:
    edge = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0].astype(float)
    edge = cv2.convexHull(edge.astype(np.float32))[:, 0].astype(float)
    ys, xs = np.nonzero(mask)
    return Thing(mask, (float(xs.mean()), float(ys.mean())), hull_of(cam.to_robot(p) for p in cam.to_table(edge, 0.0)), (cam, edge))


def cut(thing: Thing, box, spare: float = 5.0) -> tuple[Thing, Thing | None]:
    """When several objects join into one patch, cut out the one the model means using its box (x0, y0, x1, y1 pixels). Returns (inside the box, the rest).
    If the box is about the size of the patch there is nothing to cut, and it returns (thing, None)."""
    x0, y0, x1, y1 = box
    ys, xs = np.nonzero(thing.mask)
    inside = (xs > x0 - spare) & (xs < x1 + spare) & (ys > y0 - spare) & (ys < y1 + spare)
    if inside.mean() > 0.88 or inside.sum() < 0.35 * (x1 - x0) * (y1 - y0) or inside.sum() < 30:         # it was one object to begin with; or there is little inside the box and the box cannot be trusted
        return thing, None
    parts = [np.zeros_like(thing.mask) for _ in range(2)]
    parts[0][ys[inside], xs[inside]], parts[1][ys[~inside], xs[~inside]] = 1, 1
    return tuple(_thing(thing.high_from[0], m) for m in parts)


def split(scene, least: float = SMALLEST) -> list[Thing]:
    """The separate objects in the overhead photo, biggest first. Objects that touch count as one."""
    cam, solid = scene.cam, ((scene.unlike > 1.0) & (scene.visible > 0)).astype(np.uint8)
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (JOIN, JOIN)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(solid)
    mm, out = cam.mm_per_px(*cam.to_table([[cam.size[0] / 2, cam.size[1] / 2]])[0]), []
    for i in sorted(range(1, n), key=lambda i: -stats[i, 4]):
        if stats[i, 4] * mm**2 < least:
            continue
        out.append(_thing(cam, (labels == i).astype(np.uint8)))
    return out


def pointed(things: list[Thing], pixel, near: float = NEAR_PX) -> Thing | None:
    """Which object the model means. Pointing at its edge or slightly off still counts; far from all of them means it pointed at nothing."""
    best = None
    for t in things:
        away = max(0.0, -cv2.pointPolygonTest(t.high_from[1].astype(np.float32), (float(pixel[0]), float(pixel[1])), True))
        if away < near and (best is None or away < best[0]):
            best = away, t
    return best and best[1]


# ---- wrist camera: look from another angle to measure the height ----
def unlike_mat(image) -> np.ndarray:
    """Which pixels of the wrist picture are not mat. Objects are close and large, so "the surroundings" cannot serve as the mat; the pixels of the whole picture that look most like mat are the reference."""
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32) - np.array([0, 128, 128], np.float32)
    light = np.maximum(lab[..., 0], 12)
    red, yellow = lab[..., 1] / light, lab[..., 2] / light
    green = (red < -0.09) & (light > 30)
    if green.mean() < 0.05:                                         # hardly any mat in the picture: cannot tell
        return np.zeros(image.shape[:2], np.uint8)
    r0, y0, l0 = np.median(red[green]), np.median(yellow[green]), np.median(light[green])
    odd = np.maximum.reduce([(red - r0) / 0.08, (r0 - red) / 0.16, np.abs(yellow - y0) / 0.09, (0.40 - light / l0) / 0.1])
    solid = (odd > 1.0).astype(np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))


def measure(thing: Thing, cam, image, pose, desk: float, cover, small: int = 4) -> float:
    """Measure how tall thing is from the wrist picture, correcting its position a little on the way. pose is the hand's (position, orientation) when the picture was taken, desk is the table height, cover is what the fingers hide (pixel polygons).

    Draw "a column this tall, standing here" into the wrist picture, compare with what is really seen and pick the most alike. Returns how well they agree (0-1) and writes it into thing."""
    at, turned = pose
    solid = unlike_mat(image)
    h, w = solid.shape
    seen = np.ones((h, w), np.uint8)
    for polygon in cover:
        cv2.fillPoly(seen, [np.round(polygon).astype(np.int32)], 0)
    size = (w // small, h // small)
    seen, solid = (cv2.resize(m, size, interpolation=cv2.INTER_NEAREST) > 0 for m in (seen, solid))
    n, labels = cv2.connectedComponents((solid & seen).astype(np.uint8))

    def shape(height, shift):
        foot = thing.foot(height) + shift
        body = np.vstack([np.c_[foot, np.full(len(foot), desk + z)] for z in (0.0, height)])
        q = (body - at) @ turned                                    # in the hand frame
        if ((q - cam.at) @ cam.turn.T)[:, 2].min() < 20:            # part of it is behind the camera
            return None
        canvas = np.zeros((size[1], size[0]), np.uint8)
        cv2.fillConvexPoly(canvas, np.round(cv2.convexHull((cam.project(q) / small).astype(np.float32))[:, 0] * 8).astype(np.int32), 1, shift=3)
        return canvas > 0

    def score(height, shift):
        drawn = shape(height, np.asarray(shift, float))
        if drawn is None or (drawn & seen).sum() < 0.35 * max(drawn.sum(), 1) or drawn.sum() < 40:
            return 0.0
        hit = labels[drawn & seen]
        mine = np.isin(labels, np.unique(hit[hit > 0])) if (hit > 0).any() else np.zeros_like(seen)       # compare only with the patches it touches; other things nearby do not count
        both = float((drawn & mine).sum())
        return both / max(float(((drawn | mine) & seen).sum()), 1.0)

    best = max((score(z, (a, b)), z, a, b) for z in HEIGHTS for a in SLIDES for b in SLIDES)
    for step, slide in ((2.0, 1.5), (1.0, 0.8)):
        _, z0, a0, b0 = best
        best = max((score(z, (a, b)), z, a, b) for z in (z0 - step, z0, z0 + step) if z >= 3 for a in (a0 - slide, a0, a0 + slide) for b in (b0 - slide, b0, b0 + slide))
    thing.sure = best[0]
    if best[0] >= GOOD:
        thing.height = float(best[1])
    return best[0]
