"""Find the exact position of the base on the desk from the shape of the arm itself, and correct the camera
calibration with it. Run once after tools/guide.py.

  python tools/find_base.py            read the joints, take a photo, solve and save into the calibration file
  python tools/find_base.py --dry-run  solve only, do not save

The sheet is placed by hand, so a few degrees or 1-2 cm off is normal (we were 8 deg off once, because the arm rested
askew and the sheet was lined up with it). This draws the 3D model of the arm at the measured joint angles and matches
its edges to the photo, which shows where the base is. It only reads the joints and looks at the photo; the arm is not
powered and does not move.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2          # noqa: E402
import numpy as np          # noqa: E402

from gso101.config import ARM, ROOT, MissingSetting, load_rig, table_path          # noqa: E402   import this first, it sets MUJOCO_GL
import mujoco          # noqa: E402
from scipy.optimize import minimize          # noqa: E402

from gso101.kinematics import load_model          # noqa: E402
from gso101.table import CalibrationError, Table, TableCamera          # noqa: E402

VIEW_W, VIEW_H = 480, 480
BINS = 8                                    # edges are grouped into 8 direction bins and matched only against similar directions
RANGE = np.array([25.0, 25.0, 10.0])        # how far the base is searched: x, y (mm) and rotation (deg)
ZERO_SPREAD = 4.0       # deg: how far the joint zeros of a LeRobot calibration may be off. The search starts from arm.zero_guess_deg
CLOSE_PX = 1.5
SCENE = f"""
<visual><global offwidth="{VIEW_W}" offheight="{VIEW_H}"/><headlight diffuse="0.45 0.45 0.45" ambient="0.45 0.45 0.45" specular="0 0 0"/></visual>
<worldbody>
  <light pos="0.5 0.4 1.6" dir="-0.2 -0.25 -1" directional="true" diffuse="0.35 0.35 0.35" specular="0 0 0" castshadow="false"/>
  <geom type="box" pos="0.2 0 -0.011" size="1.5 1.5 0.01" rgba="0.19 0.52 0.50 1" contype="0" conaffinity="0"/>
  <camera name="top" pos="0 0 1"/>
</worldbody>"""


def move_base(camera: TableCamera, x, y, turn_deg) -> TableCamera:
    """The base really is at (x, y) in the old coordinates, turned turn_deg counterclockwise. The camera did not move;
    express it again with the true base as origin."""
    a = np.radians(turn_deg)
    z = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return TableCamera(camera.K, camera.dist, camera.R @ z, camera.R @ [x, y, 0.0] + camera.t, camera.size, meta=dict(camera.meta))


class ArmView:
    """Draw the arm as the camera sees it at the given joint angles. Only the area around the arm, so it is fast."""
    def __init__(self, camera: TableCamera, joints_deg, gripper_deg):
        self.camera, self.joints, self.gripper = camera, np.asarray(joints_deg, float), gripper_deg
        self.model = load_model(SCENE)
        self.data = mujoco.MjData(self.model)
        self.adr = [self.model.jnt_qposadr[self.model.joint(n).id] for n in (*ARM, "gripper")]
        self.base, self.table = self.model.body("base").id, None
        self.arm = np.array([self._belongs(b) for b in self.model.geom_bodyid])
        self.colour = mujoco.Renderer(self.model, VIEW_H, VIEW_W)
        self.parts = mujoco.Renderer(self.model, VIEW_H, VIEW_W)           # each part in its own ID colour, ten times faster than the built-in segmentation mode
        self.parts.scene.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = self.parts.scene.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = 1
        self.box = self._around_the_arm()
        self._aim()

    def _belongs(self, body):
        while body and body != self.base:
            body = self.model.body_parentid[body]
        return body == self.base

    def _pose(self, zero=0.0):
        self.data.qpos[self.adr] = np.radians(np.r_[self.joints + zero, self.gripper])
        mujoco.mj_forward(self.model, self.data)

    def _around_the_arm(self):
        """The area the arm covers in the picture, with a margin."""
        self._pose()
        px = self.camera.project(self.data.geom_xpos[self.arm] * 1000)
        w, h = self.camera.size
        x0, y0 = np.clip(px.min(0) - 90, 0, [w, h]).astype(int)
        x1, y1 = np.clip(px.max(0) + 90, 0, [w, h]).astype(int)
        if x1 - x0 < 80 or y1 - y0 < 80:
            raise CalibrationError("the arm is not in the picture")
        return x0, y0, x1, y1

    def _aim(self):
        """Turn the virtual camera to the centre of that area and narrow the view; then map every pixel to the virtual
        picture (with lens distortion)."""
        x0, y0, x1, y1 = self.box
        u, v = np.meshgrid(np.arange(x0, x1, dtype=float), np.arange(y0, y1, dtype=float))
        c = self.camera
        n = cv2.undistortPointsIter(np.stack([u, v], -1).reshape(-1, 1, 2), c.K, c.dist, None, None, (3, 30, 1e-8)).reshape(-1, 2)
        rays = np.c_[n, np.ones(len(n))]
        axis = rays.mean(0) / np.linalg.norm(rays.mean(0))
        spin = np.cross(axis, [0, 0, 1])
        s = np.linalg.norm(spin)
        self.turn = cv2.Rodrigues(spin / max(s, 1e-9) * np.arcsin(s))[0]
        q = rays @ self.turn.T
        q = q[:, :2] / q[:, 2:]
        self.focal = 0.97 * min(VIEW_W / 2 / np.abs(q[:, 0]).max(), VIEW_H / 2 / np.abs(q[:, 1]).max())
        shape = (y1 - y0, x1 - x0)
        self.map = [(q[:, i] * self.focal + size / 2 - 0.5).reshape(shape).astype(np.float32) for i, size in enumerate((VIEW_W, VIEW_H))]

    def draw(self, x, y, turn_deg, zero):
        """Return (which part each pixel belongs to, colour image)."""
        self._pose(zero)
        cam, m = move_base(self.camera, x, y, turn_deg), self.model
        r, i = self.turn @ cam.R, m.camera("top").id
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.stack([r[0], -r[1], -r[2]], axis=1).ravel())
        m.cam_quat[i], m.cam_pos[i] = q, cam.centre / 1000
        m.cam_fovy[i] = 2 * np.degrees(np.arctan(VIEW_H / 2 / self.focal))
        mujoco.mj_camlight(m, self.data)
        self.parts.update_scene(self.data, camera="top")
        if self.table is None:                    # ID colour -> part, 0 is background. The scene does not change, so compute it once
            scene = self.parts.scene
            self.table = np.zeros(256, np.uint8)
            for g in scene.geoms[:scene.ngeom]:
                if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and self.arm[g.objid]:
                    self.table[g.segid + 1] = m.geom_bodyid[g.objid]
        part = self.table[self.parts.render()[..., 0]]
        self.colour.update_scene(self.data, camera="top")
        return cv2.remap(part, *self.map, cv2.INTER_NEAREST), cv2.remap(self.colour.render(), *self.map, cv2.INTER_LINEAR)

    def edges(self, p):
        """Visible edges of the model: pixel positions, direction, and whether they belong to the base."""
        part, image = self.draw(*p[:3], np.asarray(p[3:]))
        g = cv2.cvtColor(cv2.GaussianBlur(image, (0, 0), 0.8), cv2.COLOR_RGB2GRAY)
        on = (cv2.Canny(g, 40, 100) > 0) & (cv2.dilate(part, np.ones((3, 3))) > 0)
        on[-4:] = on[:, :3] = on[:, -3:] = False
        v, u = np.nonzero(on)
        way = np.arctan2(cv2.Sobel(g, cv2.CV_32F, 0, 1), cv2.Sobel(g, cv2.CV_32F, 1, 0))[v, u]
        return u, v, np.round((way % np.pi) / (np.pi / BINS)).astype(int) % BINS, part[v, u] == self.base


def edge_distance(photo):
    """For every pixel of the photo, the distance to the nearest edge, in 8 layers by edge direction."""
    g = cv2.GaussianBlur(photo, (0, 0), 1.0)
    strong, way, on = np.zeros(photo.shape[:2], np.float32), np.zeros(photo.shape[:2], np.float32), np.zeros(photo.shape[:2], bool)
    for ch in cv2.split(g):
        gx, gy = cv2.Sobel(ch, cv2.CV_32F, 1, 0), cv2.Sobel(ch, cv2.CV_32F, 0, 1)
        m = np.hypot(gx, gy)
        better = m > strong
        strong[better], way[better] = m[better], np.arctan2(gy, gx)[better]
        on |= cv2.Canny(ch, 25, 70) > 0
    out = []
    for b in range(BINS):
        off = np.abs((way - b * np.pi / BINS + np.pi / 2) % np.pi - np.pi / 2)
        out.append(cv2.distanceTransform((~(on & (off < np.radians(20)))).astype(np.uint8), cv2.DIST_L2, 5))
    return np.array(out)


_worker = SimpleNamespace()


def _start(camera, joints, gripper, photo, guess):
    cv2.setNumThreads(1)
    _worker.guess = np.asarray(guess, float)
    _worker.view = ArmView(camera, joints, gripper)
    x0, y0, x1, y1 = _worker.view.box
    _worker.far = edge_distance(photo[y0:y1, x0:x1])


def _distances(p, limit):
    u, v, way, base = _worker.view.edges(p)
    d = np.minimum(_worker.far[way, v, u], limit)
    return d[base], d[~base]


def _cost(p, limit, share=0.5):
    """share: weight of the base. Half and half at the end: the visible part of the base is small, but only it tells
    "turned a bit" from "shifted a bit". It starts small, or the few short base edges lock onto the wrong place."""
    base, arm = _distances(p, limit)
    if len(base) < 20 or len(arm) < 50:
        return 9.0
    miss_base, miss_arm = (np.mean(d**2 / (d**2 + limit)) for d in (base, arm))
    return share * miss_base + (1 - share) * miss_arm + 0.0015 * float((((p[3:] - _worker.guess) / ZERO_SPREAD)**2).sum()) + float((np.maximum(np.abs(p[:3]) / RANGE - 1, 0)**2).sum())


def _coarse(p):
    return _cost(p, 20.0, 0.1)


def _improve(job):
    p, limit, share, step, tries = job
    simplex = np.vstack([p, p + np.diag(np.r_[3, 3, 2, np.full(5, 1.5)] * step)])
    r = minimize(_cost, p, (limit, share), method="Nelder-Mead", options={"initial_simplex": simplex, "maxfev": tries, "xatol": 0.03, "fatol": 1e-5})
    return r.fun, r.x


def _finish(p):
    p = _improve((p, 8.0, 0.3, 0.6, 220))[1]
    cost, p = _improve((p, 5.0, 0.5, 0.4, 220))
    base, arm = _distances(p, 8.0)
    return cost, p, (base < CLOSE_PX).mean(), (arm < CLOSE_PX).mean()


def find(photo, camera: TableCamera, joints_deg, gripper_deg, workers=None, tries=1500, guess=(0.0,) * 5) -> dict:
    """Return the base position (x, y, turn) in the old coordinates and how good the match is. Scatter tries points,
    refine the best 24 roughly, then 8 finely."""
    rng, guess = np.random.default_rng(0), np.asarray(guess, float)
    trials = np.c_[rng.uniform(-1, 1, (tries, 3)) * RANGE, guess + rng.normal(0, 2.0, (tries, 5))]
    with get_context("spawn").Pool(workers or min(16, os.cpu_count() or 4), _start, (camera, joints_deg, gripper_deg, photo, guess)) as pool:
        first = np.array(pool.map(_coarse, trials, chunksize=10))
        rough = sorted(pool.map(_improve, [(p, 20.0, 0.1, 1.0, 140) for p in trials[np.argsort(first)[:24]]], chunksize=1), key=lambda r: r[0])
        done = sorted(pool.map(_finish, [p for _, p in rough[:8]], chunksize=1), key=lambda r: r[0])
    good = [r for r in done if r[0] < done[0][0] * 1.06]              # solutions almost as good all count; take their median
    p = np.median([r[1] for r in good], axis=0)
    spread = np.ptp([r[1][:3] for r in good], axis=0) / 2
    return {"at": p[:3], "zero": p[3:], "spread": spread, "agree": len(good), "base_fit": float(done[0][2]), "arm_fit": float(done[0][3])}


def check(found):
    if found["base_fit"] < 0.5 or found["arm_fit"] < 0.4:
        raise CalibrationError(f"model and photo disagree (base {found['base_fit']:.0%}, arm {found['arm_fit']:.0%}). Check that the arm is not covered, and that the 3D model matches your arm")
    if found["spread"][2] > 2.0 or found["spread"][:2].max() > 5.0:
        raise CalibrationError(f"cannot pin down the base position, it may be off by {found['spread'][:2].max():.0f} mm and {found['spread'][2]:.1f} deg")
    if (np.abs(found["at"]) > RANGE).any():
        raise CalibrationError("the base is too far from where the sheet was measured; measure the distance from the sheet to the base again")


def overlay(photo, camera, joints_deg, gripper_deg, found):
    """Draw the model edges on the photo for a person to check."""
    view = ArmView(camera, joints_deg, gripper_deg)
    x0, y0, x1, y1 = view.box
    crop = photo[y0:y1, x0:x1].copy()
    u, v, _, base = view.edges(np.r_[found["at"], found["zero"]])
    crop[v, u] = np.where(base[:, None], (0, 200, 255), (0, 0, 255))
    return cv2.resize(np.hstack([photo[y0:y1, x0:x1], crop]), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    import tools.calibrate as cal
    from gso101.real import HardwareProblem, RealBackend
    rig = load_rig()
    path = table_path(rig, True)
    if not path.exists():
        raise SystemExit("the camera is not calibrated yet, run tools/guide.py first")
    table = Table.load(path)
    if table.report.get("correction"):
        raise SystemExit("the arm is already calibrated, no need to find the base again")
    try:
        arm, frames = RealBackend(rig, allow_motion=False), None
    except (HardwareProblem, MissingSetting) as exc:
        raise SystemExit(str(exc))
    try:
        frames = cal.Frames(rig)
        before = arm.read()
        photo = np.median([(time.sleep(0.05), frames.get())[1] for _ in range(9)], axis=0).astype(np.uint8)
        joints = arm.read()
    finally:
        arm.close()
        if frames:
            frames.close()
    if np.abs(joints - before).max() > 0.3:
        raise SystemExit("the arm is still moving, run again once it has settled")
    g = rig["gripper"]
    pose = joints[:5], g["touch_deg"] + joints[5] / 100 * g["span_deg"]
    print("aligning the shape of the arm...", flush=True)
    found = find(photo, table.camera, *pose, guess=rig["arm"].get("zero_guess_deg", (0.0,) * 5))
    folder = ROOT / rig["files"]["runs"] / f"{datetime.now():%Y%m%d_%H%M%S}_base"
    folder.mkdir(parents=True)
    cv2.imwrite(str(folder / "photo.png"), photo)
    cv2.imwrite(str(folder / "overlay.png"), overlay(photo, table.camera, *pose, found))
    x, y, turn = found["at"]
    print(f"base vs. sheet measurement: {x:+.1f} mm fore-aft, {y:+.1f} mm left-right, {turn:+.1f} deg ({found['agree']} results agree within {found['spread'][:2].max():.1f} mm and {found['spread'][2]:.1f} deg)")
    print(f"model edges on the photo: base {found['base_fit']:.0%}, arm {found['arm_fit']:.0%}. Overlay: {folder / 'overlay.png'}")
    try:
        check(found)
    except CalibrationError as exc:
        raise SystemExit(f"not saved: {exc}")
    if a.dry_run:
        return
    cam = move_base(table.camera, x, y, turn)
    cam.meta["base"] = {"moved_mm": [round(float(x), 1), round(float(y), 1)], "turned_deg": round(float(turn), 2), "time": datetime.now().isoformat(timespec="seconds"),
                        "zero_deg_seen": [round(float(v), 1) for v in found["zero"]]}
    cal.save_camera(rig, cam, found["zero"])          # the joint zero errors seen in the photo are a first guess too; touching the desk measures them precisely later
    print("saved into the calibration file; the old one is kept.")


if __name__ == "__main__":
    main()
