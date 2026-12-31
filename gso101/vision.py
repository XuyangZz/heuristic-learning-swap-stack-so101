"""Locate objects of known shape precisely in the overhead picture.

Two steps: cut the things out of the mat, then fit each object's true size onto the outline to get position and
heading. If the fit is poor (low overlap) it says "not found" instead of guessing. The point Gemini gives is only
used to pick which blob is meant.

When an object's colour is "any", colour is ignored: anything that is not the mat counts, recognised by size and shape.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy.optimize import minimize

from .table import TableCamera


@dataclass
class Found:
    name: str
    xy_mm: tuple[float, float]      # table coordinates of the middle of the bottom face
    yaw_deg: float
    score: float                    # overlap of the outlines, 0-1
    pixel: tuple[float, float]      # centre in the picture

    def to_dict(self):
        return asdict(self)


def _smooth_lab(bgr):
    """Lightness, red-green and yellow-blue of each pixel (0 = no colour for the last two), and the same for the mat around it."""
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (3, 3), 0), cv2.COLOR_BGR2LAB)
    h, w = lab.shape[:2]
    small = cv2.resize(lab, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
    mat = np.dstack([cv2.resize(cv2.medianBlur(small[..., k], 61), (w, h), interpolation=cv2.INTER_LINEAR) for k in range(3)])
    zero = np.array([0, 128, 128], np.float32)
    return lab.astype(np.float32) - zero, mat.astype(np.float32) - zero


def _unlike_mat(lab, mat):
    """How unlike the mat each pixel is, whatever the object's colour. Above 1 it is not the mat.

    In shadow the mat gets darker but keeps the ratio of colour to lightness, so that ratio is compared: white, grey
    and black things stay near 0 and red, yellow and blue ones are far off. Under strong glare the mat itself turns
    grey and the ratio cannot tell, so lightness is used: only things much lighter than their surroundings count.
    Measured on real photos: top and shaded side of a white cube 0, mat -0.15, shadow -0.21, mat in the worst glare
    -0.05. For very dark things the ratio is pure noise, so lightness is used too: on the real desk a shadow is still
    at least 60 % as light as the mat, a black thing only about 20 %.
    """
    red, yellow = (lab[..., k] / np.maximum(lab[..., 0], 12) - mat[..., k] / np.maximum(mat[..., 0], 12) for k in (1, 2))
    dark = (0.45 - lab[..., 0] / np.maximum(mat[..., 0], 1)) / 0.1
    return np.maximum.reduce([red / 0.07, -red / 0.16, np.abs(yellow) / 0.08, (lab[..., 0] - mat[..., 0]) / 38, dark])


MIDDLE = (0.45, 0.9)                        # where between object and surroundings a cut must fall, as a fraction
CUTS = (1.0, 1.25, 1.6, 2.0, 2.4, 2.7, 2.85, 3.0, 3.15, 3.3, 4.0, 5.0, 6.5, 8.5, 11.0)       # from barely unlike the mat to very unlike; a white plate sits near 2.8, so cuts are dense there


def _clean(mask) -> np.ndarray:
    k = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


TINT = 0.2                  # a white thing may be tinted up to this share of its lightness, see pale in colour_masks


def colour_masks(bgr) -> dict[str, np.ndarray]:
    """Separate the red and white regions.

    Glare on the mat has almost no colour, so white means "much lighter than the mat around it", not a fixed threshold.
    pale also takes white things that come out tinted: over a green mat the camera's automatic white balance turns white
    pink wherever the light is dim (redness 18 of a box lightness of 205, recorded 2026-12-30); a red thing has far more.
    """
    lab, mat = _smooth_lab(bgr)
    light, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    lighter = light > mat[..., 0] + 38
    white = lighter & (np.abs(a) < 16) & (np.abs(b) < 20)
    pale = lighter & (np.abs(a) < np.maximum(16, TINT * light)) & (np.abs(b) < np.maximum(20, TINT * light))
    red = (a > 25) & (a > b - 5)
    return {"red": _clean(_pure(_clean(red), a / np.maximum(light, 1))), "white": _clean(white), "pale": _clean(pale)}


def _pure(mask, purity, share: float = 0.6):
    """In each blob keep only the saturated part. A white plate reflects pink into the shadow next to a red cube, and
    counting it would spoil the outline.

    That is what happened on the real photos after a placement: match scores of only 0.83-0.87, above 0.93 once the
    pink was removed. What counts is purity, not lightness: the cube's shaded side is dark but just as red, keep it.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = np.zeros_like(mask)
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < 30:                       # stray specks
            continue
        at = np.s_[y:y + h, x:x + w]
        blob, value = labels[at] == i, purity[at]
        out[at][blob & (value > share * np.percentile(value[blob], 80))] = 1
    return out


def outline_points(shape: dict) -> np.ndarray:
    """Outline points of an object in its own frame, origin at the middle of the bottom face. top_only: the sides are
    too dark to see, only the top shows."""
    if shape["type"] == "box":
        l, w, h = shape["size_mm"]
        return np.array([[sx * l / 2, sy * w / 2, z] for sx in (-1, 1) for sy in (-1, 1) for z in ((h,) if shape.get("top_only") else (0, h))], float)
    if shape["type"] == "cylinder":
        a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        ring = np.c_[np.cos(a), np.sin(a)] / 2
        sizes = ((shape.get("bottom_mm", shape["diameter_mm"]), 0.0), (shape["diameter_mm"], shape["height_mm"]))
        return np.vstack([np.c_[ring * d, np.full(48, z)] for d, z in sizes])
    raise ValueError(f"unknown shape {shape['type']}")


def _silhouette(cam: TableCamera, pts, x, y, yaw):
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    world = np.c_[pts[:, 0] * c - pts[:, 1] * s + x, pts[:, 0] * s + pts[:, 1] * c + y, pts[:, 2]]
    return cv2.convexHull(cam.project(world).astype(np.float32)).reshape(-1, 2)


def _fill(size, corners) -> np.ndarray:
    canvas = np.zeros(size, np.uint8)
    cv2.fillConvexPoly(canvas, np.round(np.asarray(corners) * 16).astype(np.int32), 1, lineType=cv2.LINE_8, shift=4)
    return canvas


def _side_faces(cam: TableCamera, shape: dict, x, y, yaw) -> list[np.ndarray]:
    """Where the corners of the side faces of a box that face the camera fall in the picture."""
    l, w, h = shape["size_mm"]
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    eye, out = cam.centre, []
    ring = np.array([[l, w], [-l, w], [-l, -w], [l, -w]]) / 2 @ np.array([[c, s], [-s, c]]) + [x, y]
    for p, q in zip(ring, np.roll(ring, -1, axis=0)):
        if (eye[:2] - (p + q) / 2) @ np.array([q[1] - p[1], p[0] - q[0]]) > 0:           # the outward side faces the camera
            out.append(cam.project(np.array([[*p, 0], [*q, 0], [*q, h], [*p, h]], float)))
    return out


def _fit(cam: TableCamera, blob, shape: dict, visible, dim_sides: bool = False, quick: bool = False):
    """Adjust position and heading until the projected outline matches the blob; only unoccluded pixels are compared.
    Returns (x, y, yaw, overlap, visible share).

    dim_sides: a box's side faces may be too dim to separate, so the top must be there and as many sides as fit.
    quick: just a rough look at how alike it is (returns the overlap); used to pick candidates worth a closer look.
    """
    pts = outline_points(shape)
    ys, xs = np.nonzero(blob)
    x0, y0, x1, y1 = xs.min() - 12, ys.min() - 12, xs.max() + 13, ys.max() + 13
    h, w = blob.shape
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    zoom = 3 if max(x1 - x0, y1 - y0) < 140 and not quick else 1
    crop = cv2.resize(blob[y0:y1, x0:x1].astype(np.float32), None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LINEAR) > 0.5
    seen = cv2.resize(visible[y0:y1, x0:x1], (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    crop &= seen
    area = float(crop.sum())

    def draw(p, points=pts):
        return _fill(crop.shape, (_silhouette(cam, points, *p) - [x0, y0] + 0.5) * zoom - 0.5)

    def share_of(canvas):
        canvas = canvas * seen
        inter = float(np.count_nonzero(canvas[crop]))
        return inter / (area + float(canvas.sum()) - inter)

    def overlap(p):
        if not dim_sides:
            return share_of(draw(p))
        top = draw(p, pts[pts[:, 2] > 0])
        sides = [_fill(crop.shape, (f - [x0, y0] + 0.5) * zoom - 0.5) for f in _side_faces(cam, shape, *p)]
        return max(share_of(np.maximum.reduce([top, *(f for k, f in enumerate(sides) if pick >> k & 1)])) for pick in range(1 << len(sides)))

    middle = cam.to_table([[xs.mean(), ys.mean()]], pts[:, 2].mean())[0]            # halfway up what is drawn: for a top face alone that is its own height, over a centimetre aside near the edge of the picture
    yaws = [0.0] if shape["type"] == "cylinder" else [0.0, 22.5, 45.0, 67.5] + (
        [] if shape["size_mm"][0] == shape["size_mm"][1] else [90.0, 112.5, 135.0, 157.5])
    start = max(yaws, key=lambda a: overlap((*middle, a)))
    if quick:
        return overlap((*middle, start))
    simplex = np.array([[*middle, start], [middle[0] + 3, middle[1], start], [middle[0], middle[1] + 3, start], [*middle, start + 9]])
    best = minimize(lambda p: -overlap(p), simplex[0], method="Nelder-Mead",
                    options={"initial_simplex": simplex, "xatol": 0.05, "fatol": 1e-4, "maxiter": 120})
    x, y, yaw = best.x
    whole = draw(best.x)
    share = float((whole * seen).sum()) / max(1.0, float(whole.sum()))
    turn = 90.0 if shape["type"] == "box" and shape["size_mm"][0] == shape["size_mm"][1] else 180.0
    return float(x), float(y), float((yaw + turn / 2) % turn - turn / 2) if shape["type"] == "box" else 0.0, float(-best.fun), share


def _cut_off(cam: TableCamera, shape: dict, x, y, yaw, margin: float = 2.0) -> bool:
    """Whether part of the thing lies outside the picture. What is out there cannot be compared, so its position would be a guess."""
    u, v = _silhouette(cam, outline_points(shape), x, y, yaw).T
    return bool(u.min() < margin or v.min() < margin or u.max() > cam.size[0] - 1 - margin or v.max() > cam.size[1] - 1 - margin)


def _scaled(shape: dict, k: float) -> dict:
    return {n: ([v * k for v in x] if n == "size_mm" else x * k if n.endswith("_mm") else x) for n, x in shape.items()}


BESIDE_BASE = 90.0          # mm to the left and right of the middle of the base: what is nearer may be the base itself, its clamp or cables
FROM_X = 70.0               # mm: usually only the desk in front of this line is looked at; with workspace.far_mm also what lies beside the base


class Scene:
    """What can be used in one picture. The arm and everything outside the workspace are masked first."""

    def __init__(self, bgr, cam: TableCamera, rig: dict, shadow: bool = True):
        if (bgr.shape[1], bgr.shape[0]) != cam.size:
            raise ValueError(f"picture is {bgr.shape[1]}x{bgr.shape[0]} but the calibration used {cam.size[0]}x{cam.size[1]}, calibrate again")
        self.image, self.cam = bgr, cam
        self.notes: list[str] = []           # why something was not found, for a person to read
        self.masks = colour_masks(bgr)
        self.unlike = _unlike_mat(*_smooth_lab(bgr))
        ws = rig["workspace"]
        far = float(ws.get("far_mm") or 0.0)
        r = max(ws["radius_mm"][1], far) + 120         # a bit beyond reach: things out of reach are still recognised, to say so clearly
        keep = np.zeros(bgr.shape[:2], np.uint8)
        y0, y1 = min(ws["y_mm"][0], -far) - 100, max(ws["y_mm"][1], far) + 100
        area = np.array([[FROM_X, y0], [r + 39, y0], [r + 39, y1], [FROM_X, y1]], float)
        cv2.fillPoly(keep, [self._outline(area)], 1)
        if far > ws["radius_mm"][1]:                 # reaching far, the arm turns right round to the sides: the desk beside the base counts too
            for a, b in ((BESIDE_BASE, y1), (y0, -BESIDE_BASE)):
                cv2.fillPoly(keep, [self._outline(np.array([[-60, a], [80, a], [80, b], [-60, b]], float))], 1)
        if shadow:
            cv2.fillPoly(keep, [self._outline(np.array(rig["arm_shadow_mm"], float))], 0)
        self.visible = keep
        for name in self.masks:
            self.masks[name] = self.masks[name] & keep

    def _outline(self, xy):
        """Project a polygon on the table into the picture, each edge in pieces so lens distortion cannot bend it."""
        ring = np.vstack([a + (b - a) * np.linspace(0, 1, 12, endpoint=False)[:, None] for a, b in zip(xy, np.roll(xy, -1, 0))])
        return np.round(self.cam.project(np.c_[ring, np.zeros(len(ring))])).astype(np.int32)

    def _pieces(self, colour: str, smallest: float, most) -> list[np.ndarray]:
        """Candidate blobs of plausible size. smallest is an area (px); most(u, v) says for a place in the picture how large
        an area and how large an extent it may have there.

        With colour "any" the picture is cut at many levels from faint to strong and every blob of plausible size
        counts: blurred edges, glare or a thing merged with the plate it stands on, some level will cut it out alone.
        Cutting too low takes the halo at the edge and makes the outline too big, so only cuts halfway between the
        thing and its surroundings count. Nearly identical blobs are kept once.
        """
        left = top = 0
        if colour != "any":
            window, masks = np.s_[:, :], [(None, self.masks[colour])]
        else:
            ys, xs = np.nonzero(self.visible)
            left, top = xs.min(), ys.min()
            window = np.s_[top:ys.max() + 1, left:xs.max() + 1]
            seen, unlike = self.visible[window], self.unlike[window]
            masks = ((cut, _clean(unlike > cut) & seen) for cut in CUTS)
        out = []
        for cut, mask in masks:
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            for i in range(1, n):
                x, y, w, h, area = stats[i]
                if area <= smallest or colour == "any" and area < 0.4 * w * h:
                    continue
                largest, longest = most(left + x + w / 2, top + y + h / 2)
                if area >= largest or colour == "any" and max(w, h) > longest:
                    continue
                at = np.s_[y:y + h, x:x + w]
                piece = labels[at] == i
                if cut is not None and not self._cut_in_the_middle(cut, unlike, seen, labels == i, (x, y, w, h)):
                    continue
                if any(abs(size - area) < 0.03 * area and np.count_nonzero(old[window][at] & piece) > 0.97 * area for old, size in out):
                    continue
                blob = np.zeros(self.visible.shape, bool)
                blob[window][at] = piece
                out.append((blob, area))
        return [blob for blob, _ in out]

    @staticmethod
    def _cut_in_the_middle(cut, unlike, seen, piece, box) -> bool:
        """Is this cut halfway between the thing and its surroundings? The surroundings are the ring 4 to 9 pixels out."""
        x, y, w, h = box
        near = np.s_[max(0, y - 10):y + h + 10, max(0, x - 10):x + w + 10]
        piece, value = piece[near], unlike[near]
        grown = [cv2.dilate(piece.astype(np.uint8), np.ones((k, k), np.uint8)) for k in (9, 19)]
        ring = (grown[1] > grown[0]) & (seen[near] > 0)
        inner, outer = np.percentile(value[piece], 80), np.median(value[ring]) if ring.sum() > 30 else 0.0
        return MIDDLE[0] < (cut - outer) / max(inner - outer, 1e-6) < MIDDLE[1]

    def find(self, name: str, spec: dict, near_px=None, max_px: float = 45.0) -> Found | None:
        """Find the object called name. With near_px only the blob nearest to it counts.

        With colour "any" every thing on the table may be it, judged by size and shape only. With no near_px and
        several look-alikes it says it cannot tell, rather than picking one.
        """
        shape, any_colour = spec["shape"], spec["colour"] == "any"
        dim_sides = any_colour and shape["type"] == "box"
        pts = outline_points(shape)
        centre = self.cam.to_table([[self.cam.size[0] / 2, self.cam.size[1] / 2]])[0]
        expect = cv2.contourArea(_silhouette(self.cam, pts, *centre, 0.0))

        def most(u, v):
            """Towards the edge of the picture the camera sees its sides too: the 29 mm cube is 76 px long there instead of 56."""
            there = _silhouette(self.cam, pts, *self.cam.to_table([[u, v]])[0], 0.0)
            return 2.2 * cv2.contourArea(there), 1.35 * np.linalg.norm(np.ptp(there, axis=0))

        blobs = []
        for blob in self._pieces(spec["colour"], 0.45 * spec.get("min_visible", 0.9) * expect, most):
            ys, xs = np.nonzero(blob)
            if near_px is not None and np.hypot(xs - near_px[0], ys - near_px[1]).min() > max_px:
                continue
            if spec.get("fill"):                 # when something sits in the plate, complete the outline from its outer contour
                contour = max(cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
                filled = np.zeros(blob.shape, np.uint8)
                cv2.fillConvexPoly(filled, cv2.convexHull(contour), 1)
                blob = filled > 0
            blobs.append((blob, xs.mean(), ys.mean()))
        if any_colour:                           # one thing gives several blobs: look roughly first, then closely at only the two most alike at each spot
            ranked = sorted(((_fit(self.cam, b[0], shape, self.visible, dim_sides, quick=True), k) for k, b in enumerate(blobs)), reverse=True)
            keep = []
            for rough, k in ranked:
                same = sum(np.hypot(blobs[k][1] - blobs[j][1], blobs[k][2] - blobs[j][2]) < 20 for j in keep)
                if rough > 0.55 and same < 2:
                    keep.append(k)
            blobs = [blobs[k] for k in keep[:8]]
        candidates = [(*_fit(self.cam, b[0], shape, self.visible, dim_sides), b[0]) for b in blobs]
        if any_colour and candidates:                               # edges blur by a ring, so within 5 % (over a millimetre) still counts as the right size
            best = max(candidates, key=lambda c: c[3])
            if 0.75 < best[3] < 0.93:
                candidates += [(*_fit(self.cam, best[5], _scaled(shape, k), self.visible, dim_sides), best[5]) for k in (0.95, 1.05)]
        if not candidates:
            self.notes.append(f"{name}: nothing of the right size on the table" if any_colour else f"{name}: no blob of the right colour and size")
            return None
        x, y, yaw, score, share, blob = max(candidates, key=lambda c: c[3])
        if any_colour and near_px is None:
            good = [c for c in candidates if c[3] >= spec.get("min_score", 0.88)]
            if any(np.hypot(c[0] - x, c[1] - y) > max(shape.get("size_mm", [shape.get("diameter_mm", 0)])) / 2 for c in good):
                self.notes.append(f"{name}: more than one thing looks like it, cannot tell which")
                return None
        if score < spec.get("min_score", 0.88):
            k = max((0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.05, 1.1, 1.15, 1.2, 1.3), key=lambda k: _fit(self.cam, blob, _scaled(shape, k), self.visible, dim_sides)[3])
            better = _fit(self.cam, blob, _scaled(shape, k), self.visible, dim_sides)[3]
            self.notes.append(f"{name}: the outline only matches {score:.2f}" + (
                f", at {k:.2f} times the configured size it matches {better:.2f}; measure the real object" if better > score + 0.05 else ", it may be partly hidden or not this object"))
            return None
        if spec.get("min_visible", 0.9) >= 0.9 and _cut_off(self.cam, shape, x, y, yaw):              # whoever is content with a part of it gets it
            self.notes.append(f"{name}: partly outside the picture, move it towards the middle")
            return None
        if share < spec.get("min_visible", 0.9):
            self.notes.append(f"{name}: {1 - share:.0%} hidden, move it a little")
            return None
        u, v = self.cam.project([[x, y, pts[:, 2].max() / 2]])[0]
        return Found(name, (x, y), yaw, round(score, 3), (float(u), float(v)))

    def annotate(self, found: list[Found], specs: dict, text: float = 0.55):
        """Draw the recognition result on the picture for a person to check."""
        img = self.image.copy()
        for f in found:
            hull = _silhouette(self.cam, outline_points(specs[f.name]["shape"]), *f.xy_mm, f.yaw_deg)
            cv2.polylines(img, [np.round(hull).astype(np.int32)], True, (0, 220, 255), 2, cv2.LINE_AA)
            u, v = (int(round(c)) for c in f.pixel)
            cv2.drawMarker(img, (u, v), (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(img, f"{f.name} ({f.xy_mm[0]:.0f},{f.xy_mm[1]:.0f}) {f.score:.2f}", (u + 14, v - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, text, (255, 0, 255), 2, cv2.LINE_AA)
        return img


def newly_on(before: Scene, after: Scene, support: dict, thing: dict) -> tuple[tuple[float, float] | None, str]:
    """With a photo before and one after placing: is there now a thing on the plate (support)? Returns (position, note),
    position None if not.

    Only looks at what changed, so colour does not matter: a white cube on a white plate cannot be told apart in one
    photo, but its shadow, sides and top differ from before. Both are taken at the ready pose, so the arm's shadow is
    the same. The plate may have been nudged and the exposure may drift a little, so both are aligned first.
    """
    was, spot = before.find("support", support), after.find("support", support)
    if was is None or spot is None or before.image.shape != after.image.shape:
        return None, "the plate was not clearly visible in both photos"
    rim = _silhouette(after.cam, outline_points(support["shape"]), *spot.xy_mm, 0.0)
    moved = rim.mean(0) - _silhouette(before.cam, outline_points(support["shape"]), *was.xy_mm, 0.0).mean(0)
    if np.hypot(*moved) > 25:
        return None, "the plate moved too far to compare"
    h, w = after.visible.shape
    shift = lambda im: cv2.warpAffine(im, np.float32([[1, 0, moved[0]], [0, 1, moved[1]]]), (w, h), flags=cv2.INTER_LINEAR)
    middle = rim.mean(0)
    on = (_fill((h, w), middle + (rim - middle) * 0.9) & after.visible & shift(before.visible)) > 0
    if on.sum() < 500:
        return None, "most of the plate is hidden"
    old, new = (cv2.GaussianBlur(im, (3, 3), 0).astype(np.float32) for im in (shift(before.image), after.image))
    old = np.minimum(old * (np.median(new[on], axis=0) / np.maximum(np.median(old[on], axis=0), 1)), 255)       # overexposed areas are 255 in both
    change = new - old
    size, level = np.abs(change).max(axis=2), np.median(np.abs(change[on]).max(axis=1))
    least = level + max(8.0, 5 * 1.48 * np.median(np.abs(size[on] - level)))
    mask = cv2.morphologyEx(_clean((size > least) & on), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None, "nothing new in the plate"
    blob = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    points = outline_points(thing["shape"])
    expect = cv2.contourArea(_silhouette(after.cam, points, *spot.xy_mm, 0.0))
    times = cv2.contourArea(cv2.convexHull(np.argwhere(blob)[:, ::-1].astype(np.int32))) / expect
    if not 0.5 < times < 3.0:
        return None, f"what changed in the plate has the wrong size, {times:.1f} times that of the object"
    bright = _clean(blob & (change.max(axis=2) > -least / 2))                  # shadows and unlit sides darken all three colours; dropping them gives a better position
    fits = [_fit(after.cam, b > 0, thing["shape"], after.visible, thing["shape"]["type"] == "box") for b in (blob, bright) if np.count_nonzero(b) > 0.4 * expect]
    x, y, _, score, _ = max(fits, key=lambda f: f[3], default=(0, 0, 0, 0, 0))
    if score < 0.75:
        ys, xs = np.nonzero(blob)
        x, y = after.cam.to_table([[xs.mean(), ys.mean()]], points[:, 2].max() / 2)[0]
    return (float(x), float(y)), f"the changed area is {times:.1f} times its size"
