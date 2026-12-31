"""Checks before a motion is sent. The whole path is checked point by point first; only if everything passes does it move."""
from __future__ import annotations

import numpy as np

from .kinematics import FIXED_FACE_X, PAN_AXIS_X, TIP_Z, Kinematics

BESIDE = 30.0           # mm beyond radius_mm[0]: with workspace.far_mm a fingertip may work beside the base if it stays this far out. In the model the hand is then at least 3 cm from the base


class SafetyError(RuntimeError):
    """The path leaves the safe area, refused."""


class Surface:
    """Table height in the arm frame: z = c0 + cx*x + cy*y (mm).

    Small joint zero errors make the same table come out at different heights in different places, so a plane is used
    instead of a constant.

    The plane is measured near the arm. far, measured with the hand leaning out (tools/calibrate.py far), adds
    (a + b sin(bearing)) mm for every 100 mm beyond FROM: stretched out, the arm hangs lower than it reads. Without it
    nothing is added.
    """

    FROM, TO = 260.0, 430.0          # mm from the pan axis; farther than TO it stays what it is there

    def __init__(self, coef=(0.0, 0.0, 0.0), far=None):
        self.coef = tuple(float(c) for c in coef)
        self.far = None if far is None else tuple(float(c) for c in far)

    @classmethod
    def beyond(cls, x, y):
        """(how many times 100 mm beyond FROM, sine of the bearing)."""
        dx, y = np.asarray(x, float) - PAN_AXIS_X, np.asarray(y, float)
        r = np.hypot(dx, y)
        return (np.clip(r, cls.FROM, cls.TO) - cls.FROM) / 100.0, y / np.maximum(r, 1e-6)

    def z(self, x, y):
        c0, cx, cy = self.coef
        plane = c0 + cx * np.asarray(x, float) + cy * np.asarray(y, float)
        if self.far is None:
            return plane
        w, side = self.beyond(x, y)
        return plane + w * (self.far[0] + self.far[1] * side)

    @classmethod
    def fit(cls, points_mm) -> "Surface":
        p = np.asarray(points_mm, float)
        if len(p) < 4:
            raise ValueError("at least 4 touch points are needed")
        a = np.c_[np.ones(len(p)), p[:, :2]]
        return cls(np.linalg.lstsq(a, p[:, 2], rcond=None)[0])


class Envelope:
    def __init__(self, kin: Kinematics, rig: dict, surface: Surface):
        self.kin, self.surface = kin, surface
        self.ws = rig["workspace"]
        self.max_step = 6.0     # any joint differs by at most this much between neighbouring path points, so the check is dense enough
        self.far = max(float(self.ws.get("far_mm") or 0.0), self.ws["radius_mm"][1])     # how far out with the hand leaning

    def heights(self, q, gap_mm: float = 30.0) -> tuple[np.ndarray, float]:
        """Position of the fixed finger tip, and the height above the table of the lower of the two tips."""
        p, r = self.kin.pose(q)
        tips = [p + r @ np.array(v) for v in ((FIXED_FACE_X - 1.0, 0, TIP_Z), (FIXED_FACE_X + gap_mm, 0, TIP_Z))]
        return tips[0], min(float(t[2] - self.surface.z(t[0], t[1])) for t in tips)

    def check(self, path_deg, gap_mm: float = 30.0, tip_min_mm: float | None = None, moving: bool = False) -> None:
        """Raises SafetyError if the path is not safe. moving: the path starts where the arm is now and is about to be followed; if a fingertip is there a few mm too near the base, it may leave."""
        path = np.atleast_2d(np.asarray(path_deg, float))
        if path.shape[1] != 5 or not np.all(np.isfinite(path)):
            raise SafetyError("a path must be finite numbers of shape (n, 5)")
        if len(path) > 1 and np.abs(np.diff(path, axis=0)).max() > self.max_step + 1e-6:
            raise SafetyError("path points too sparse to check reliably")
        lo, hi = self.kin.limits[:, 0] - 1e-6, self.kin.limits[:, 1] + 1e-6
        if np.any(path[0] < lo - 3.5) or np.any(path[0] > hi + 3.5):
            raise SafetyError("the present pose is already outside the joint range")
        lo, hi = np.minimum(lo, path[0]), np.maximum(hi, path[0])     # starting slightly out of range it may go back, but not further
        if np.any(path < lo) or np.any(path > hi):
            raise SafetyError("outside the joint range")
        floor = self.ws["tip_min_mm"] if tip_min_mm is None else tip_min_mm
        start = self.heights(path[0], gap_mm)[1]
        if start < floor:                 # the start is already low (the folded pose, say): only upwards allowed, and the end must be above the floor
            if self.heights(path[-1], gap_mm)[1] < floor - 0.3:
                raise SafetyError(f"the fingertip is only {start:.1f} mm above the table and this path does not lift it")
            floor = start
        r_lo, r_hi = self.ws["radius_mm"][0], self.far
        first = self.heights(path[0], gap_mm)[0]
        clear, now = r_lo + BESIDE, float(np.hypot(first[0] - PAN_AXIS_X, first[1]))
        if moving and clear - 8.0 < now < clear:      # closing on something beside the base can leave a fingertip a hair too near: from there it may leave, but not get nearer
            clear = now - 0.5
        for q in path:
            tip, height = self.heights(q, gap_mm)
            radius = float(np.hypot(tip[0] - PAN_AXIS_X, tip[1]))
            if height < floor - 0.3:
                raise SafetyError(f"the fingertip would be only {height:.1f} mm above the table, below the minimum {floor:.1f} mm")
            if height > self.ws["tip_max_mm"]:
                raise SafetyError(f"fingertip height {height:.0f} mm above the maximum")
            if not r_lo - 25 <= radius <= r_hi + 25:      # the bounds are for the grasp point, the fingertip gets 25 mm of margin
                raise SafetyError(f"fingertip {radius:.0f} mm from the pan axis, outside the workspace")
            if self.far > self.ws["radius_mm"][1] and radius >= clear:       # reaching far: to the sides too, clear of the base
                if tip[0] < -25 or abs(tip[1]) > self.far + 25:
                    raise SafetyError(f"fingertip at ({tip[0]:.0f}, {tip[1]:.0f}), outside the workspace")
            elif tip[0] < self.ws["x_min_mm"] - 25 or not self.ws["y_mm"][0] - 25 <= tip[1] <= self.ws["y_mm"][1] + 25:
                raise SafetyError(f"fingertip at ({tip[0]:.0f}, {tip[1]:.0f}), outside the workspace")

    def allows_target(self, x: float, y: float) -> bool:
        """Whether the grasp point may go here."""
        r = float(np.hypot(x - PAN_AXIS_X, y))
        near = (self.ws["radius_mm"][0] <= r <= self.ws["radius_mm"][1] and x >= self.ws["x_min_mm"]
                and self.ws["y_mm"][0] <= y <= self.ws["y_mm"][1])
        leaning = self.far > self.ws["radius_mm"][1] and self.ws["radius_mm"][0] + BESIDE + 5.0 <= r <= self.far and x >= 0.0
        return near or leaning


def densify(path_deg, step_deg: float = 2.0) -> np.ndarray:
    """Interpolate between path points so neighbours are close enough to check one by one."""
    path = np.atleast_2d(np.asarray(path_deg, float))
    out = [path[:1]]
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(np.abs(b - a).max() / step_deg)))
        out.append(a + (b - a) * (np.arange(1, n + 1)[:, None] / n))
    return np.vstack(out)
