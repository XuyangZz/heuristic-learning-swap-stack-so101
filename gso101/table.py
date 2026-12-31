"""Mapping between the overhead camera and the table.

Table coordinates: x and y match the arm base frame, z is measured up from the table, the table is 0.
Calibration uses an A4 ChArUco board photographed flat on the table, see camera_cal.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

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


class TableCamera:
    def __init__(self, k, dist, r, t, size, correction=None, meta=None):
        self.K, self.dist = np.asarray(k, float), np.asarray(dist, float).ravel()
        self.R, self.t, self.size = np.asarray(r, float), np.asarray(t, float).ravel(), tuple(int(s) for s in size)
        self.correction = np.array([[1.0, 0, 0], [0, 1, 0]]) if correction is None else np.asarray(correction, float)
        self.meta = meta or {}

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

    def to_robot(self, xy):
        """Turn a table position seen by the camera into the arm's own coordinates (after the put-down-and-look correction)."""
        return self.correction[:, :2] @ np.asarray(xy, float) + self.correction[:, 2]

    def from_robot(self, xy):
        return np.linalg.solve(self.correction[:, :2], np.asarray(xy, float) - self.correction[:, 2])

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
        self.correction = fit(a, b)
        stats = {"points": len(a), "before_mean_mm": round(float(before.mean()), 2), "before_max_mm": round(float(before.max()), 2),
                 "after_mean_mm": round(float(np.mean(left_out)), 2), "after_max_mm": round(float(np.max(left_out)), 2)}
        self.meta["correction"] = stats
        return stats

    def to_dict(self):
        return {"K": self.K.tolist(), "dist": self.dist.tolist(), "R": self.R.tolist(), "t": self.t.tolist(),
                "size": list(self.size), "correction": self.correction.tolist(), "meta": self.meta}


class Table:
    """Everything one calibration yields: camera, joint zero corrections, table height surface.

    wrist is the wrist camera's mounting used for looking at things on the desk, {"at_mm", "turn"}, overriding
    cameras.wrist.hand_eye for that. hand_eye is still used for looking at a ring held in the hand:
    in the air the hand really leans a degree or two that the joint readings miss, harmless when looking at the
    fingers but a few millimetres off on a desk 15 cm away. Measure it with tools/check_wrist.py; empty means not
    measured."""

    def __init__(self, camera: TableCamera, zero_deg=(0, 0, 0, 0, 0), surface=(0.0, 0.0, 0.0), report=None, wrist=None):
        self.camera, self.zero = camera, [float(v) for v in zero_deg]
        self.surface, self.report, self.wrist = [float(v) for v in surface], report or {}, wrist or {}

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"camera": self.camera.to_dict(), "zero_deg": self.zero, "surface": self.surface, "report": self.report, "wrist": self.wrist}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        c = d["camera"]
        cam = TableCamera(c["K"], c["dist"], c["R"], c["t"], c["size"], c["correction"], c["meta"])
        return cls(cam, d["zero_deg"], d["surface"], d["report"], d.get("wrist"))
