"""Camera calibration: the ChArUco sheet lies flat on the desk in three places, one photo each, and the lens and
the camera pose are solved at once.

The desk is flat, so a sheet lying on it is flat. Hand-held photos do not work: in 59 real shots the paper bent by
4 to 19 mm and the error would not go down. For the sheet straight ahead you measure its distance to the base, which
ties the picture to the arm's coordinates; the other two only fix the lens, so anywhere will do as long as they lie flat.
"""
from __future__ import annotations

from datetime import datetime

import cv2
import numpy as np
from scipy.optimize import least_squares

from .table import BASE_FRONT_X_MM, BOARD_LEFT_MM, BOARD_TOP_MM, PAGE_MM, _R_BASE_BOARD, CalibrationError, TableCamera

# the four corners of the page: top left, top right, bottom right, bottom left (board coordinates, mm).
# The text is on the bottom edge.
PAGE = np.array([[0, 0], [PAGE_MM[0], 0], PAGE_MM, [0, PAGE_MM[1]]], float) - [BOARD_LEFT_MM, BOARD_TOP_MM]
MIDDLE = PAGE.mean(0)
# rough position of the page centre on the desk (arm coordinates, mm)
PLACES = {"front": (BASE_FRONT_X_MM + 125 + PAGE_MM[1] / 2, 0.0), "left": (282.0, 240.0), "right": (215.0, -270.0)}
NAMES = {"front": "front", "left": "left", "right": "right"}
MIN_CORNERS = 36                    # 54 corners in total; fewer means part of the board is missing
GOOD_PX, USABLE_PX = 0.6, 1.5       # 1 px is about 0.8 mm. Below the first it passes; a retake between the two is accepted with a note
_NOISE_PX = 0.15
# used for what the settings leave out: the camera 300 mm in front of the base and 560 mm up, the arm at the bottom of the picture
DEFAULT_ROUGH = {"above_mm": (300.0, 0.0, 560.0), "turn_deg": 0.0}


class SheetProblem(CalibrationError):
    """The result is wrong. place is the most suspicious sheet."""
    def __init__(self, place, message, error_px=np.inf):
        super().__init__(message)
        self.place, self.error_px = place, error_px


def rough_camera(rig) -> TableCamera:
    """The rough camera from the config. Inaccurate; only used to draw the hint boxes and to start the solver."""
    c = rig["cameras"]["top"]
    return make_camera({**DEFAULT_ROUGH, **(c.get("rough") or {})}, (c["width"], c["height"]))


def make_camera(rough, size) -> TableCamera:
    """rough: where the camera is (above_mm: forward, left and height in arm coordinates; turn_deg: 0 with the arm at the
    bottom of the picture) and, if known, the lens (focal_px, aspect, centre_px, distortion). Without focal_px, solve()
    takes the focal length from the height given and the size of the calibration sheet in the picture."""
    w, h = size
    a, (cx, cy) = np.radians(rough.get("turn_deg", 0.0)), rough.get("centre_px", (w / 2, h / 2))
    f, above = rough.get("focal_px", 0.6 * w), np.asarray(rough["above_mm"], float)
    r = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ _R_BASE_BOARD
    k = np.array([[f, 0, cx], [0, f * rough.get("aspect", 1.0), cy], [0, 0, 1.0]])
    meta = {} if "focal_px" in rough else {"focal_from_height_mm": float(above[2])}
    return TableCamera(k, [*rough.get("distortion", (0.0, 0.0)), 0, 0], r, -r @ above, size, meta=meta)


def _with_focal(camera: TableCamera, f: float) -> TableCamera:
    k = camera.K.copy()
    k[1, 1], k[0, 0] = f * k[1, 1] / k[0, 0], f
    return TableCamera(k, camera.dist, camera.R, camera.t, camera.size, meta=camera.meta)


def with_focal_from_sheet(rough: TableCamera, found) -> TableCamera:
    """A flat sheet cannot tell a long lens from a camera mounted higher. So where the focal length is not given, take the
    height the user measured: focal = height x pixels per mm on the sheet."""
    height = rough.meta.get("focal_from_height_mm")
    if height is None:
        return rough
    middle, right, down = on_image(found, [MIDDLE, MIDDLE + [20, 0], MIDDLE + [0, 20]])
    return _with_focal(rough, height * np.sqrt(abs(np.linalg.det([right - middle, down - middle]))) / 20)


# ---- looking at the sheet in the picture ----
def on_image(found, pts_mm) -> np.ndarray:
    """Where points in board coordinates fall in the picture. Plane to plane, no lens parameters needed."""
    h, _ = cv2.findHomography(found[0][:, :2], found[1], cv2.RANSAC, 6.0)
    return cv2.perspectiveTransform(np.asarray(pts_mm, float).reshape(-1, 1, 2), h).reshape(-1, 2)


def outline(camera, place) -> np.ndarray:
    """Where the four corners fall in the picture when the sheet lies at this place. A side place that a narrow lens would
    cut off is moved towards the middle."""
    x, y = PLACES[place]
    while True:
        px = camera.project(np.c_[PAGE - MIDDLE, np.zeros(4)] @ _R_BASE_BOARD.T + [x, y, 0])
        if place == "front" or abs(y) < 160 or ((px > 10) & (px < np.subtract(camera.size, 10))).all():
            return px
        y *= 0.97


def facing(found, camera=None) -> float:
    """0 deg when the edge with text points towards the arm, about 180 when turned round. The arm is where the camera says
    it is; without one, at the bottom of the picture."""
    def direction(px):
        top, bottom = px
        return np.degrees(np.arctan2(bottom[0] - top[0], bottom[1] - top[1]))
    angle = direction(on_image(found, [PAGE[:2].mean(0), PAGE[2:].mean(0)]))
    if camera is not None:
        corners = outline(camera, "front")
        angle -= direction([corners[:2].mean(0), corners[2:].mean(0)])
    return float((angle + 180) % 360 - 180)


def _by_corner(found) -> dict:
    return {tuple(np.round(p, 1)): q for p, q in zip(*found)}


def shift(a, b) -> float:
    """How many pixels the sheet moved between two frames: median over the corners, so a few jumping corners do not count.
    A frame that cannot be read counts as moving."""
    if a is None or b is None:
        return np.inf
    first = _by_corner(a)
    moves = [np.linalg.norm(first[k] - q) for k, q in _by_corner(b).items() if k in first]
    return float(np.median(moves)) if len(moves) >= 8 else np.inf


def merge(shots):
    """Several frames of the same place: median of every corner, then drop wrong ones (covered by the gripper, say)."""
    rows = {}
    for s in shots:
        for k, q in _by_corner(s).items():
            rows.setdefault(k, []).append(q)
    keep = sorted(k for k, q in rows.items() if len(q) * 2 >= len(shots))
    pts, px = np.array(keep, float), np.array([np.median(rows[k], axis=0) for k in keep])
    # lens distortion and paper warp are smooth, a cubic polynomial follows them; what it cannot follow was misread
    u, v = ((pts[:, :2] - MIDDLE) / 100).T
    a = np.stack([u**i * v**j for i in range(4) for j in range(4 - i)], 1)
    w = np.linalg.norm(on_image((pts, px), pts[:, :2]) - px, axis=1) < 12
    for _ in range(20):
        r = np.linalg.norm(a @ np.linalg.lstsq(a * w[:, None], px * w[:, None], rcond=None)[0] - px, axis=1)
        w = 1 / (1 + (r / 0.3)**2)
    good = r < 1.0
    return pts[good], px[good]


def lifted(found, front, camera) -> float:
    """How many mm this sheet is above the front sheet: the closer to the camera, the bigger the pattern. The lens is
    only rough, so about 5-10 mm error, enough to tell whether the sheet is being held."""
    def distance(sheet):
        flat = cv2.undistortPoints(sheet[1].reshape(-1, 1, 2), camera.K, camera.dist).reshape(-1, 2)
        middle, right, down = on_image((sheet[0], flat * 1000), [MIDDLE, MIDDLE + [20, 0], MIDDLE + [0, 20]]) / 1000
        return 20 / np.sqrt(abs(np.linalg.det([right - middle, down - middle])))          # from the area, so neither sheet rotation nor non-square pixels matter
    return float(distance(front) - distance(found))


# ---- solve ----
def _fit(sheets, gap_mm: float, rough: TableCamera, centre_spread: float = 30.0):
    """Solve the lens, the camera pose and where the side sheets lie. Returns (camera, names, per-corner errors). centre_spread is how
    far (pixels) the lens centre may move from the rough one."""
    names = ["front", *(n for n in sheets if n != "front")]
    start = np.r_[rough.K[0, 0], rough.K[0, 2], rough.K[1, 2], rough.dist[:2], rough.K[1, 1] / rough.K[0, 0]]
    spread = np.r_[0.04 * start[0], centre_spread, centre_spread, 0.1, 0.08, 0.02]
    fixed = np.array([BASE_FRONT_X_MM + gap_mm + PAGE_MM[1] / 2, 0.0, 0.0])

    def world(found, at):                                  # at: sheet centre x, y (mm) and rotation
        c, s = np.cos(at[2]), np.sin(at[2])
        flat = np.c_[found[0][:, :2] - MIDDLE, np.zeros(len(found[0]))] @ _R_BASE_BOARD.T
        return flat @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [at[0], at[1], 0]

    def camera(x):
        f, cx, cy, k1, k2, tall = start + x[:6] * spread
        return np.array([[f, 0, cx], [0, f * tall, cy], [0, 0, 1.0]]), np.array([k1, k2, 0, 0]), x[6:9], x[9:12] * 100

    def errors(x):
        k, dist, rvec, tvec = camera(x)
        spots = [fixed, *(x[12:].reshape(-1, 3) * [100, 100, 1])]
        return [cv2.projectPoints(world(sheets[n], at), rvec, tvec, k, dist)[0].reshape(-1, 2) - sheets[n][1]
                for n, at in zip(names, spots)]

    # start: fix the camera from the rough lens and the front sheet first, then see roughly where the other two are
    k0, d0 = rough.K, rough.dist
    _, rvec, tvec = cv2.solvePnP(world(sheets["front"], fixed), sheets["front"][1], k0, d0, flags=cv2.SOLVEPNP_ITERATIVE,
                                 rvec=cv2.Rodrigues(rough.R)[0], tvec=rough.t.reshape(3, 1).copy(), useExtrinsicGuess=True)
    first = TableCamera(k0, d0, cv2.Rodrigues(rvec)[0], tvec, rough.size)
    x0 = [np.zeros(6), rvec.ravel(), tvec.ravel() / 100]
    for n in names[1:]:
        (x, y), (u, v) = first.to_table(on_image(sheets[n], [MIDDLE, MIDDLE - [0, 50]]))      # the top of the sheet originally points towards +x
        x0.append([x / 100, y / 100, np.arctan2(v - y, u - x)])
    x = least_squares(lambda x: np.r_[x[:6], np.concatenate(errors(x)).ravel() / _NOISE_PX], np.concatenate(x0),
                      x_scale="jac", loss="soft_l1", f_scale=3.0, max_nfev=100).x
    off = [np.linalg.norm(e, axis=1) for e in errors(x)]
    k, dist, rvec, tvec = camera(x)
    return TableCamera(k, dist, cv2.Rodrigues(rvec)[0], tvec, rough.size), names, off


def solve(sheets, gap_mm: float, rough: TableCamera, centre_spread: float = 30.0) -> TableCamera:
    """sheets: {"front": (board points, pixels), "left": ..., "right": ...}. gap_mm: from the bottom edge of the front
    sheet to the front edge of the base.

    Solved together: the lens (focal length, pixel aspect, centre, two distortion terms), the camera pose, and where
    the other two sheets lie. The pixel aspect must not be dropped: without it the error was 0.6 px, a false "sheet not
    flat". It stands for the sheet, whose print was 1 % longer one way than the other (measured 2026-12-31), not for the camera; to a camera
    looking straight down on sheets that all lie the same way it is the same. With all sheets flat the focal length is hardly observable and comes
    from the starting value (from the measured camera height if the settings give no focal length); it only affects
    things above the desk, and 4 % off means about 0.6 mm on the cube height.
    """
    height = rough.meta.get("focal_from_height_mm")
    if height is not None:
        rough = with_focal_from_sheet(rough, sheets["front"])
        first = _fit(sheets, gap_mm, rough, centre_spread)[0]
        rough = _with_focal(rough, first.K[0, 0] * height / first.centre[2])     # focal length and height go together
    cam, names, off = _fit(sheets, gap_mm, rough, centre_spread)
    each = {n: float(np.sqrt((d**2).mean())) for n, d in zip(names, off)}
    total = float(np.sqrt(np.mean([v**2 for v in each.values()])))
    worst = max(each, key=each.get)
    lean = float(np.degrees(np.arccos(np.clip(-cam.R[2, 2], -1, 1))))
    if not (np.isfinite(total) and np.isfinite(cam.centre).all()) or lean > 15 or not 300 < cam.centre[2] < 1500:
        raise SheetProblem(worst if np.isfinite(total) else "front", "the computed camera position makes no sense")
    cam.meta = {"error_px": round(total, 3), "each_px": {n: round(v, 3) for n, v in each.items()}, "lean_deg": round(lean, 1),
                "height_mm": round(float(cam.centre[2]), 1), "gap_mm": gap_mm, "corners": {n: len(d) for n, d in zip(names, off)}, "time": datetime.now().isoformat(timespec="seconds")}
    if total > GOOD_PX:
        du, dv = sheets[worst][1][off[names.index(worst)].argmax()] - on_image(sheets[worst], [MIDDLE])[0]
        corner = ("right" if du > 0 else "left") + ("bottom" if dv > 0 else "top")
        problem = SheetProblem(worst, f"the {NAMES[worst]} sheet is not flat on the desk; its {corner} corner is off the most", total)
        problem.camera = cam
        raise problem
    return cam
