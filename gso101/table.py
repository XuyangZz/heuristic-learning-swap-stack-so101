"""Mapping between the overhead camera and the table.

Table coordinates: x and y match the arm base frame, z is measured up from the table, the table is 0.
Calibration uses an A4 ChArUco board photographed flat on the table, see camera_cal.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .kinematics import PAN_AXIS_X

# A4 landscape (297 x 210 mm), bottom edge towards the robot base.
PAGE_MM = (297.0, 210.0)
SQUARES = (10, 7)
SQUARE_MM, MARKER_MM = 27.0, 20.0
BOARD_LEFT_MM = (PAGE_MM[0] - SQUARES[0] * SQUARE_MM) / 2
BOARD_TOP_MM = 6.0
BASE_FRONT_X_MM = 64.6              # x of the base front edge in the base frame, measured from the model

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
BOARD = cv2.aruco.CharucoBoard(SQUARES, SQUARE_MM, MARKER_MM, DICT)
_R_BASE_BOARD = np.array([[0.0, -1, 0], [-1, 0, 0], [0, 0, -1]])     # board x to the right, y down (towards the base), z into the table


class CalibrationError(ValueError):
    pass


def detect_board(image):
    """Return (points on the board in mm (n,3), pixels (n,2)); None if there are too few."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    params = cv2.aruco.DetectorParameters()
    params.minMarkerPerimeterRate = 0.01
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.perspectiveRemovePixelPerCell = 8         # with the default 4 only 26 of 35 markers were read in real photos; 8 reads them all
    around = cv2.aruco.CharucoParameters()
    around.minMarkers = 1                            # accept a corner with one recognised marker next to it (default is two)
    det = cv2.aruco.CharucoDetector(BOARD, around, params)
    corners, ids, _, _ = det.detectBoard(gray)
    if ids is None or len(ids) < 8:
        return None
    obj, img = BOARD.matchImagePoints(corners, ids)
    return obj.reshape(-1, 3).astype(np.float64), img.reshape(-1, 2).astype(np.float64)


# The far correction, measured by tools/calibrate.py far: a smooth quadratic over the desk, in arm coordinates scaled so
# that the desk in reach spans about -1 to 1. Beyond what was measured it stays at its value on the edge: it never extrapolates.
MIDDLE_MM, HALF_MM = np.array([250.0, 0.0]), np.array([190.0, 330.0])


def smooth(xy) -> np.ndarray:
    """The terms of the far correction at points xy (n, 2): 1, u, v, u^2, uv, v^2."""
    u, v = np.clip((np.atleast_2d(np.asarray(xy, float)) - MIDDLE_MM) / HALF_MM, -1.0, 1.0).T
    return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], 1)


class TableCamera:
    def __init__(self, k, dist, r, t, size, correction=None, meta=None, warp=None, reach=None):
        self.K, self.dist = np.asarray(k, float), np.asarray(dist, float).ravel()
        self.R, self.t, self.size = np.asarray(r, float), np.asarray(t, float).ravel(), tuple(int(s) for s in size)
        self.correction = np.array([[1.0, 0, 0], [0, 1, 0]]) if correction is None else np.asarray(correction, float)
        self.meta = meta or {}
        self.warp = None if warp is None else np.asarray(warp, float)          # (6, 2) mm, see smooth(); None: not measured
        self.reach = None if reach is None else np.asarray(reach, float)       # (3, 3), see _more: how much farther out and farther left the joints must read for the leaning hand to be where the photo puts a thing; None: not measured

    @property
    def centre(self):
        return -self.R.T @ self.t

    def project(self, pts_mm):
        rvec, _ = cv2.Rodrigues(self.R)
        out, _ = cv2.projectPoints(np.asarray(pts_mm, float).reshape(-1, 1, 3), rvec, self.t, self.K, self.dist)
        return out.reshape(-1, 2)

    def to_table(self, uv, height_mm=0.0):
        """Pixels onto the horizontal plane height_mm above the table, returns (n, 2)."""
        n = cv2.undistortPointsIter(np.asarray(uv, float).reshape(-1, 1, 2), self.K, self.dist, None, None, (3, 30, 1e-8)).reshape(-1, 2)
        rays = np.c_[n, np.ones(len(n))] @ self.R
        c = self.centre
        return c[:2] + rays[:, :2] * ((height_mm - c[2]) / rays[:, 2])[:, None]

    def mm_per_px(self, x, y):
        a = self.to_table(self.project([[x, y, 0]]) + [[1.0, 0.0]])
        return float(np.linalg.norm(a[0] - [x, y]))

    def to_robot(self, xy, warped=True, reaching=True):
        """Turn a table position seen by the camera into the arm's own coordinates (after the put-down-and-look correction). One point, or (n, 2). warped and reaching: with the two far corrections."""
        xy = np.asarray(xy, float)
        p = (self.correction[:, :2] @ xy if xy.ndim == 1 else xy @ self.correction[:, :2].T) + self.correction[:, 2]
        p = p if self.warp is None or not warped else p + (smooth(p) @ self.warp).reshape(p.shape)
        if self.reach is None or not reaching:
            return p
        x, y = (np.atleast_2d(p) - [PAN_AXIS_X, 0.0]).T
        r = np.maximum(np.hypot(x, y), 1.0)
        far, left = self._more(r, np.arctan2(y, x))
        return p + (np.stack([x * far - y * left, y * far + x * left], 1) / r[:, None]).reshape(p.shape)

    def _more(self, r, bearing, come=None):
        """(farther out, farther left) in mm, at distance r from the pan axis (mm) and this bearing (rad). reach: [from where on, over how many mm it comes in, unused], then for each of the
        two [straight ahead at 350 mm, more per 45 degrees to the left, more per 50 mm farther out]. Beyond what was measured it stays as at the edge."""
        (start, over, _), *more = self.reach
        terms = np.stack([np.ones_like(r), np.clip(np.degrees(bearing), -60.0, 60.0) / 45.0, (np.clip(r, start, 430.0) - 350.0) / 50.0])
        return (np.clip((r - start) / over, 0.0, 1.0) if come is None else come) * (np.array(more) @ terms)

    def still_short(self, xy, lean: float) -> np.ndarray:
        """What a hand leaning lean degrees lacks at xy (arm coordinates) on top of to_robot, mm. There the correction begins where the upright hand's reach ends, but a hand that leans nearer than that
        is short as well: by half at 15 degrees, by all of it from 30 on. The first of seven misses on the real arm (2027-01-01) was there, 277 mm out, leaning 15 degrees."""
        if self.reach is None or not lean:
            return np.zeros(2)
        x, y = np.asarray(xy, float) - [PAN_AXIS_X, 0.0]
        r, bearing = max(float(np.hypot(x, y)), 1.0), np.arctan2(y, x)
        far, left = min(abs(lean) / 30.0, 1.0) * (self._more(r, bearing, 1.0) - self._more(r, bearing))
        return np.array([x * far - y * left, y * far + x * left]) / r

    def turn_deg(self, xy) -> float:
        """How far a direction in the photo, at the table position xy, is turned in the arm's coordinates (counterclockwise)."""
        a = self.correction[:, 0] if self.warp is None else self.to_robot(np.add(xy, (5.0, 0.0)), reaching=False) - self.to_robot(np.add(xy, (-5.0, 0.0)), reaching=False)          # reach moves a thing as a whole
        return float(np.degrees(np.arctan2(a[1], a[0])))

    def from_robot(self, xy):
        p = q = np.asarray(xy, float)
        if self.reach is not None:
            x, y = p - [PAN_AXIS_X, 0.0]
            r, bearing = np.hypot(x, y), np.arctan2(y, x)
            low, high = r - 40.0, r + 40.0
            for _ in range(20):                         # where it comes in it changes too quickly to go back step by step
                middle = (low + high) / 2
                far, left = self._more(middle, bearing)
                low, high = (middle, high) if np.hypot(middle + far, left) < r else (low, middle)
            bearing -= np.arctan2(left, middle + far)
            p = q = np.array([PAN_AXIS_X + middle * np.cos(bearing), middle * np.sin(bearing)])
        if self.warp is not None:
            for _ in range(8):                          # the correction is small and smooth, so this settles at once
                q = p - (smooth(q) @ self.warp)[0]
        return np.linalg.solve(self.correction[:, :2], q - self.correction[:, 2])

    def fit_correction(self, seen_xy, robot_xy) -> dict:
        """Fit the correction from pairs of "seen position" and "where the arm actually put it"; returns the leave-one-out error."""
        a, b = np.asarray(seen_xy, float), np.asarray(robot_xy, float)
        if len(a) < 6 or len(a) != len(b):
            raise CalibrationError("need at least 6 point pairs")

        def fit(p, q):
            return np.linalg.lstsq(np.c_[p, np.ones(len(p))], q, rcond=None)[0].T

        left_out = []
        for i in range(len(a)):
            keep = np.arange(len(a)) != i
            m = fit(a[keep], b[keep])
            left_out.append(np.linalg.norm(m @ np.r_[a[i], 1.0] - b[i]))
        before = np.linalg.norm(a - b, axis=1)
        self.correction, self.warp, self.reach = fit(a, b), None, None          # a new near calibration: what was measured farther out no longer belongs to it
        stats = {"points": len(a), "before_mean_mm": round(float(before.mean()), 2), "before_max_mm": round(float(before.max()), 2),
                 "after_mean_mm": round(float(np.mean(left_out)), 2), "after_max_mm": round(float(np.max(left_out)), 2)}
        self.meta["correction"] = stats
        return stats

    def to_dict(self):
        return {"K": self.K.tolist(), "dist": self.dist.tolist(), "R": self.R.tolist(), "t": self.t.tolist(),
                "size": list(self.size), "correction": self.correction.tolist(), "meta": self.meta,
                **{k: v.tolist() for k, v in (("warp", self.warp), ("reach", self.reach)) if v is not None}}


class Table:
    """Everything one calibration yields: camera, joint zero corrections, table height surface.

    wrist is the wrist camera's mounting used for looking at things on the desk, {"at_mm", "turn"}, overriding
    cameras.wrist.hand_eye for that. hand_eye is still used for looking at a ring held in the hand:
    in the air the hand really leans a degree or two that the joint readings miss, harmless when looking at the
    fingers but a few millimetres off on a desk 15 cm away. Measure it with tools/check_wrist.py; empty means not
    measured."""

    def __init__(self, camera: TableCamera, zero_deg=(0, 0, 0, 0, 0), surface=(0.0, 0.0, 0.0), report=None, wrist=None, far_surface=None):
        self.camera, self.zero = camera, [float(v) for v in zero_deg]
        self.surface, self.report, self.wrist = [float(v) for v in surface], report or {}, wrist or {}
        self.far_surface = None if far_surface is None else [float(v) for v in far_surface]          # see safety.Surface

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"camera": self.camera.to_dict(), "zero_deg": self.zero, "surface": self.surface, "report": self.report, "wrist": self.wrist,
                **({} if self.far_surface is None else {"far_surface": self.far_surface})}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        c = d["camera"]
        cam = TableCamera(c["K"], c["dist"], c["R"], c["t"], c["size"], c["correction"], c["meta"], c.get("warp"), c.get("reach"))
        return cls(cam, d["zero_deg"], d["surface"], d["report"], d.get("wrist"), d.get("far_surface"))
