"""Where is the overhead camera? The outline of the arm in its pictures, laid over the arm's 3D model.

The arm is its own calibration board: it stands still in several poses, and its model, drawn at the joint readings, must
cover the same pixels as the arm in the pictures. That fixes, all together, where the camera is, its lens and the zero
errors of the joints. First from nothing, by which part of the pictures the arm covers; then to a fraction of a pixel,
by the edges between arm and mat.

gso101/self_cal.py moves the arm and uses this. Lining up a robot's outline instead of a marker is not our idea, see for
instance EasyHeC++ (Hong et al., IROS 2024, arXiv 2410.09293).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import mujoco
import numpy as np
from scipy.optimize import minimize

from .config import JOINTS
from .kinematics import PAN_AXIS_X, TIP_Z, Kinematics, Unreachable, grasp_point, load_model
from .table import Table, TableCamera
from .vision import _smooth_lab

ANY_ANGLE = np.array([[-180.0, 180.0]] * 5)
TIP = (-8.9, 0.0, TIP_Z)                    # the fingertip that touches the desk, in the gripper frame


# ---- a calibration, complete or only guessed ----
@dataclass
class Guess:
    """Everything that is solved for. The camera is placed in the arm's own frame (z = 0 at the bottom of the base)."""
    R: np.ndarray                           # arm frame to camera frame
    t: np.ndarray                           # mm
    lens: np.ndarray                        # focal length px, pixel height/width, centre x, centre y, two distortion terms
    zero: np.ndarray = field(default_factory=lambda: np.zeros(5))      # deg: lift, elbow, wrist pitch, wrist roll, gripper. See PAN
    desk: float = 0.0                       # height of the desk in the arm frame, mm

    # PAN: the zero error of the base joint is not solved for. Turning it and turning the camera round the same axis look
    # alike; it is taken as 0 and the camera is placed to match, so what the camera sees and where the arm goes agree.

    @property
    def zeros(self) -> np.ndarray:
        """Zero errors of the five arm joints, as Kinematics wants them."""
        return np.r_[0.0, self.zero[:4]]

    def camera(self, size, pan: float = 0.0) -> TableCamera:
        """The same camera in table coordinates (z = 0 on the desk), as everything else in this project uses it. pan: for
        arm coordinates in which the base joint has this zero error."""
        f, tall, cx, cy, k1, k2 = self.lens
        turn, axis = _about_pan(pan)
        return TableCamera([[f, 0, cx], [0, f * tall, cy], [0, 0, 1]], [k1, k2, 0, 0], self.R @ turn.T, self.t + self.R @ (axis - turn.T @ axis + [0.0, 0.0, self.desk]), size)

    @classmethod
    def of(cls, table: Table) -> "Guess":
        """From a saved calibration."""
        cam, desk = table.camera, float(np.dot(table.surface, [1.0, *MIDDLE]))
        inv = np.linalg.inv(cam.correction[:, :2])                            # arm to table coordinates
        u, _, vt = np.linalg.svd(inv)
        m, middle = np.eye(3), np.r_[MIDDLE, 0.0]
        m[:2, :2] = u @ vt                                                    # the correction may also stretch, a camera cannot: right in the middle, then
        shift = np.r_[inv @ (middle[:2] - cam.correction[:, 2]), 0.0] - m @ middle - [0.0, 0.0, desk]
        turn, axis = _about_pan(table.zero[0])
        return cls(cam.R @ m @ turn, cam.R @ (m @ (axis - turn @ axis) + shift) + cam.t,
                   np.r_[cam.K[0, 0], cam.K[1, 1] / cam.K[0, 0], cam.K[0, 2], cam.K[1, 2], cam.dist[:2]], np.r_[table.zero[1:], 0.0], desk)


MIDDLE = (240.0, 0.0)                       # middle of where things are handled, arm coordinates


def _about_pan(zero_deg):
    """(turn, axis): a point p, computed as if the base joint had no zero error, really is at turn (p - axis) + axis when it has this one."""
    a = np.radians(zero_deg)
    return np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]]), np.array([PAN_AXIS_X, 0.0, 0.0])


def looking_down(x, y, height, lean_x=0.0, lean_y=0.0, turn=0.0) -> tuple[np.ndarray, np.ndarray]:
    """A camera above (x, y) looking down, leaning a few degrees. turn 0: the arm is at the bottom of the picture."""
    base = np.array([[0.0, -1, 0], [-1, 0, 0], [0, 0, -1]])
    rx, ry, rz = (cv2.Rodrigues(np.radians(v))[0] for v in ([lean_x, 0.0, 0.0], [0.0, lean_y, 0.0], [0.0, 0.0, turn]))
    r = rz @ ry @ rx @ base
    return r, -r @ np.array([x, y, height], float)


def project(points, lens) -> np.ndarray:
    """Points in the camera frame (mm) to pixels."""
    n = points[..., :2] / np.maximum(points[..., 2:], 1.0)
    r2 = (n**2).sum(-1, keepdims=True)
    return n * (1 + lens[4] * r2 + lens[5] * r2**2) * [lens[0], lens[0] * lens[1]] + [lens[2], lens[3]]


# ---- the arm ----
class ArmShape:
    """The 3D model of the arm: its surface, its outline as the overhead camera sees it, and which joints move which point."""

    def __init__(self, size=(1280, 720)):
        self.size = w, h = size[0] // 2, size[1] // 2                         # drawn at half size: hundreds of points along the outline make up for it, and it is four times faster
        self.model = m = load_model(f'<visual><global offwidth="{w}" offheight="{h}"/></visual><worldbody><camera name="top" pos="0 0 1"/></worldbody>')
        self.data = mujoco.MjData(m)
        self.joints = [m.joint(n).id for n in JOINTS]
        self.adr = [m.jnt_qposadr[j] for j in self.joints]
        self.moves = np.zeros((m.nbody, 6), bool)                             # which joints carry which part; none for the base
        for body in range(m.nbody):
            up = body
            while up:
                for i, j in enumerate(self.joints):
                    self.moves[body, i] |= m.jnt_bodyid[j] == up
                up = m.body_parentid[up]
        self._depth = self._parts = None
        self._spread()

    def close(self):
        for r in (self._depth, self._parts):
            if r is not None:
                r.render()                  # makes its own drawing context the current one; closing frees whatever is in the current one
                r.close()
        self._depth = self._parts = None

    def pose(self, angles_deg):
        self.data.qpos[self.adr] = np.radians(angles_deg)
        mujoco.mj_kinematics(self.model, self.data)

    def _spread(self, count=3500):
        """Points spread evenly over everything that moves, each in the frame of its own part."""
        m, rng = self.model, np.random.default_rng(0)
        corners, owner = [], []
        for g in range(m.ngeom):
            if m.geom_group[g] == 2 and self.moves[m.geom_bodyid[g]].any():
                i = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
                corners.append(v[m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i] + m.mesh_facenum[i]]])
                owner.append(np.full(len(corners[-1]), g))
        corners, owner = np.concatenate(corners), np.concatenate(owner)
        area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        pick = rng.choice(len(area), count, p=area / area.sum())
        a, b = np.sqrt(rng.random(count)), rng.random(count)
        self._local = np.einsum("nk,nkj->nj", np.c_[1 - a, a * (1 - b), a * b], corners[pick])
        self._owner = owner[pick]

    def surface(self, angles_deg) -> np.ndarray:
        """Where those points are (mm, arm frame) at these joint angles."""
        self.pose(angles_deg)
        return (np.einsum("nij,nj->ni", self.data.geom_xmat[self._owner].reshape(-1, 3, 3), self._local) + self.data.geom_xpos[self._owner]) * 1000.0

    def _see(self, angles_deg, R, t, focal):
        """Depth (m) and part (0: none) of every pixel, for a camera without lens distortion."""
        m, d = self.model, self.data
        if self._depth is None:
            w, h = self.size
            self._depth, self._parts = mujoco.Renderer(m, h, w), mujoco.Renderer(m, h, w)
            self._depth.enable_depth_rendering()
            flags = self._parts.scene.flags                                   # each part in its own colour: ten times faster than the built-in segmentation
            flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = 1
        self.pose(angles_deg)
        cam, q = m.camera("top").id, np.zeros(4)
        mujoco.mju_mat2Quat(q, np.stack([R[0], -R[1], -R[2]], axis=1).ravel())
        m.cam_quat[cam], m.cam_pos[cam] = q, -R.T @ t / 1000.0
        m.cam_fovy[cam] = 2 * np.degrees(np.arctan(self.size[1] / 2 / focal))
        mujoco.mj_camlight(m, d)
        self._depth.update_scene(d, camera="top")
        depth = self._depth.render()
        self._parts.update_scene(d, camera="top")
        colour, scene, part = self._parts.render()[..., 0], self._parts.scene, np.zeros(256, int)
        for g in scene.geoms[:scene.ngeom]:
            if g.objtype == mujoco.mjtObj.mjOBJ_GEOM:
                part[g.segid + 1] = m.geom_bodyid[g.objid]
        return depth, part[colour]

    def outline(self, angles_deg, R, t, focal, step=3):
        """Every few pixels along the outline of the moving parts: (position in the camera frame mm, outward direction in
        the picture, part). focal: about that of the real lens."""
        w, h = self.size
        focal = 0.4 * focal                                                   # half size, and a little wider than the real picture, whose lens bends
        depth, part = self._see(angles_deg, R, t, focal)
        mask, out = (part > 0).astype(np.uint8), []
        for c in cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]:
            c = c[:, 0].astype(float)
            if len(c) < 25:
                continue
            along = np.roll(c, -4, 0) - np.roll(c, 4, 0)
            size = np.linalg.norm(along, axis=1)
            i = np.arange(0, len(c), step)
            i = i[size[i] > 4]                                                # not at sharp tips, where the direction means nothing
            p, n = c[i], np.c_[along[i, 1], -along[i, 0]] / size[i, None]
            one, other = (self._filled(mask, p + s * 2 * n) for s in (1, -1))
            n = np.where((one == 1)[:, None], -n, n)                          # outwards
            keep = (one >= 0) & (other >= 0) & (one != other) & (p > 2).all(1) & (p[:, 0] < w - 3) & (p[:, 1] < h - 3)
            p, n = p[keep], n[keep]
            u, v = p.astype(int).T
            keep = self.moves[part[v, u]].any(1)                              # the base does not move, so it says nothing
            out.append(np.c_[p, n, depth[v, u], part[v, u]][keep])
        o = np.vstack(out) if out else np.zeros((0, 6))
        edge = o[:, :2] + 0.5 + 0.5 * o[:, 2:4]                               # the border lies half a pixel outside the last pixel of the arm
        return np.c_[(edge - [w / 2, h / 2]) / focal, np.ones(len(o))] * o[:, 4:5] * 1000.0, o[:, 2:4], o[:, 5].astype(int)

    def faces(self, body, angles_deg, R, t, focal):
        """Every pixel of one part: (position in the camera frame mm, direction its surface faces). focal as in outline."""
        w, h = self.size
        depth, part = self._see(angles_deg, R, t, 0.4 * focal)
        y, x = np.mgrid[0:h, 0:w]
        at = np.dstack([(x + 0.5 - w / 2) / (0.4 * focal), (y + 0.5 - h / 2) / (0.4 * focal), np.ones((h, w))]) * depth[..., None] * 1000.0
        facing = np.cross(np.gradient(at, axis=1), np.gradient(at, axis=0))
        facing = cv2.blur(facing / np.maximum(np.linalg.norm(facing, axis=2, keepdims=True), 1e-12), (3, 3))
        return at[part == body], facing[part == body]

    def _filled(self, mask, p):
        """1 where the arm is, 0 where it is not, -1 outside the picture."""
        x, y = np.round(p).astype(int).T
        ok = (x >= 0) & (y >= 0) & (x < self.size[0]) & (y < self.size[1])
        out = np.full(len(p), -1)
        out[ok] = mask[y[ok], x[ok]]
        return out


# ---- the pictures ----
class Shots:
    """Pictures of the arm in different poses, with the readings at each. What is there in most of them is the desk and
    the things on it; what comes and goes is the arm."""

    def __init__(self, images, joints_deg, grip_deg):
        self.images = list(images)
        self.readings = np.c_[np.asarray(joints_deg, float), np.asarray(grip_deg, float)]       # five joints, gripper angle in the model (deg)
        h, w = self.images[0].shape[:2]
        self.size = (w, h)
        self.empty = np.median(self.images, axis=0).astype(np.uint8)          # the desk without the arm
        mat = _smooth_lab(self.empty)[1]
        other = [_not_mat(_smooth_lab(im)[0], mat) for im in self.images]
        self.things = np.mean(other, axis=0) > 0.7                            # what stands on the desk, and the part of the arm that is always there
        self.clear = cv2.dilate(self.things.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
        self.arm = [o & self.clear for o in other]
        # how green the mat is and the arm is not
        self.green = [cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[..., 1], (0, 0), 1.0).astype(np.float32) for im in self.images]

    def __len__(self):
        return len(self.images)

    def __add__(self, views) -> "Shots":
        """With more pictures: (picture, joint readings, gripper angle) each."""
        if not views:
            return self
        images, joints, grips = zip(*views)
        return Shots(self.images + list(images), np.vstack([self.readings[:, :5], joints]), np.r_[self.readings[:, 5], grips])


def _not_mat(lab, mat) -> np.ndarray:
    """Like vision._unlike_mat, but by colour alone: the arm stands high above the desk and its shadow can be as dark as
    its black servos. The colour of the mat, compared with how light it is, stays the same in shadow."""
    red, yellow = (lab[..., k] / np.maximum(lab[..., 0], 12) - mat[..., k] / np.maximum(mat[..., 0], 12) for k in (1, 2))
    return (red > 0.07) | (red < -0.16) | (np.abs(yellow) > 0.08) | (lab[..., 0] - mat[..., 0] > 38)


# ---- first: from nothing ----
FOCAL = (0.45, 0.95)                        # focal length of a webcam, as a share of the picture's width
AROUND = ((60.0, 520.0), (-220.0, 220.0), (380.0, 900.0), (-12.0, 12.0), (-12.0, 12.0), (-180.0, 180.0))      # where the camera may be, see looking_down


def _overlap(shape: ArmShape, shots: Shots, cell: int, points: int):
    """miss(x, which): of the area covered by the model or by the arm in these pictures, the share that only one of them
    covers, counted in cells of so many pixels. x: see looking_down, then the focal length as a share of the picture's width."""
    w, h = shots.size
    nx, ny = w // cell, h // cell
    cells = lambda mask: cv2.resize(mask.astype(np.float32), (nx, ny), interpolation=cv2.INTER_AREA)
    seen, clear, model = np.stack([cells(a) > 0.3 for a in shots.arm]), cells(shots.clear) > 0.7, {}

    def miss(x, which):
        if x[2] < 150 or not 0.3 < x[6] < 1.6:
            return 1.0
        if which not in model:
            model[which] = np.stack([shape.surface(shots.readings[i])[:points] for i in which]).astype(np.float32), seen[list(which)]
        (surface, real), (r, t) = model[which], looking_down(*x[:6])
        px = surface @ r.T.astype(np.float32) + t.astype(np.float32)
        scale = x[6] * w / np.maximum(px[..., 2], 1.0)
        u, v = ((px[..., k] * scale + size / 2) / cell for k, size in ((0, w), (1, h)))
        ok = (u >= 0) & (v >= 0) & (u < nx) & (v < ny)
        at = np.broadcast_to(np.arange(len(which))[:, None], u.shape)[ok] * (nx * ny) + v[ok].astype(int) * nx + u[ok].astype(int)
        hit = np.zeros(len(which) * nx * ny, bool)
        hit[at] = True
        hit = hit.reshape(real.shape) & clear
        both = (hit & real).sum((1, 2))
        return float(np.mean(1 - both / np.maximum(hit.sum((1, 2)) + real.sum((1, 2)) - both, 1)))

    return miss


def search(shape: ArmShape, shots: Shots, seed=0, tries=12000, keep=4) -> list[tuple[float, Guess]]:
    """Where must the camera be for the model to cover the same part of the pictures as the arm? Tries places all over
    and improves the best. Returns the few best as (share that does not match, guess)."""
    (w, h), rng, n = shots.size, np.random.default_rng(seed), len(shots)
    some, every = tuple(np.unique(np.linspace(0, n - 1, min(n, 5)).astype(int))), tuple(range(n))
    low, high = np.array([*AROUND, FOCAL]).T
    trials = low + (high - low) * rng.random((tries, 7))
    coarse, fine = _overlap(shape, shots, 20, 700), _overlap(shape, shots, 10, 3500)
    cost = np.array([coarse(x, some) for x in trials])
    best = sorted((_downhill(coarse, trials[k], every, (30, 30, 50, 4, 4, 9, 0.08), 150) for k in np.argsort(cost)[:16]), key=lambda b: b[0])
    best, out = sorted((_downhill(fine, x, every, (15, 15, 25, 2, 2, 4, 0.04), 160) for _, x in best[:6]), key=lambda b: b[0]), []
    for cost, x in best[:keep]:
        r, t = looking_down(*x[:6])
        out.append((cost, Guess(r, t, np.array([x[6] * w, 1.0, w / 2, h / 2, 0.0, 0.0]))))
    return out


def _downhill(miss, x, which, step, tries):
    r = minimize(miss, x, (which,), method="Nelder-Mead", options={"initial_simplex": np.vstack([x, x + np.diag(step)]), "maxfev": tries, "xatol": 0.02, "fatol": 1e-4})
    return r.fun, r.x


# ---- then: to a fraction of a pixel ----
# px searched either side of the outline, px beyond which an edge is not believed, repeats, how freely everything but the
# camera's place may move: far from the answer the edges found are often the wrong ones, and must not bend lens and joints
ROUNDS = ((45, 20.0, 7, 0.1), (25, 10.0, 6, 0.3), (14, 5.0, 6, 1.0), (8, 2.5, 6, 1.0), (5, 1.5, 6, 1.0))
FIRST, LAST = ROUNDS[:2], ROUNDS[3:]
POINT_PX = 2.0                              # how far off one outline point is; neighbours are off together, so this is more than the noise
READING_DEG = 0.25                          # how far off a joint reading is in any one pose: play in the gears, parts that bend
TOUCH_MM = 1.2                              # and the height of a light touch
ZERO_DEG, GRIP_DEG = 4.0, 3.0               # how far off the zeros of a LeRobot calibration may be
LENS = (0.18, 0.008, 25.0, 25.0, 0.07, 0.05)               # how far a webcam's lens may be from (focal length as guessed, square pixels, middle of the picture, no distortion); the first as a share
EDGE = 3.0                                  # least change of colour over 2 px that counts as an edge
FITS = 0.4                                  # share of the outline that must lie on edges; the wrist camera, its cable and things in the way hide the rest


def _edges(green, p, n, reach):
    """From p, along n and against it: how many px away does the picture turn from arm to mat most clearly? Returns (px, found)."""
    s = np.arange(-reach - 1.0, reach + 1.01, 0.5)
    at = (p[:, None] + n[:, None] * s[None, :, None]).astype(np.float32)
    v = cv2.remap(green, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    g, s = v[:, :-4] - v[:, 4:], s[2:-2]
    k, row = np.clip(g.argmax(1), 1, len(s) - 2), np.arange(len(p))
    a, b, c = g[row, k - 1], g[row, k], g[row, k + 1]
    bend = a - 2 * b + c
    fine = np.where(bend < -1e-6, 0.5 * (a - c) / np.where(bend < -1e-6, bend, 1.0), 0.0)
    h, w = green.shape
    return s[k] + 0.5 * np.clip(fine, -1, 1), (b > EDGE) & (b >= a) & (b >= c) & (p > 6).all(1) & (p[:, 0] < w - 7) & (p[:, 1] < h - 7)


def _view(shape: ArmShape, shots: Shots, i, g: Guess, wobble, reach):
    """Picture i: how far each point of the outline is from the edge it belongs to, and how that changes with everything
    solved for. Returns (px off, slopes for the 18 shared numbers, slopes for the 5 readings of this pose, points looked for)."""
    X, n, part = shape.outline(shots.readings[i] + np.r_[wobble, 0.0] + np.r_[0.0, g.zero], g.R, g.t, g.lens[0])
    p = project(X, g.lens)
    m = project(X + np.c_[n, np.zeros(len(n))] * X[:, 2:] / 640.0, g.lens) - p
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    w, h = shots.size
    u, v = np.clip(np.round(p).astype(int), 0, [w - 1, h - 1]).T
    keep = shots.clear[v, u] & (p > 6).all(1) & (p[:, 0] < w - 7) & (p[:, 1] < h - 7)
    X, p, m, part = X[keep], p[keep], m[keep], part[keep]
    wanted = len(X)
    if not wanted:
        return np.zeros(0), np.zeros((0, 18)), np.zeros((0, 5)), 0
    e, ok = _edges(shots.green[i], p, m, reach)
    X, p, m, e, part = X[ok], p[ok], m[ok], e[ok], part[ok]
    slope = np.stack([(project(X + d, g.lens) - project(X - d, g.lens)) / 0.2 for d in np.eye(3) * 0.1], 2)           # px per mm in the camera frame
    pull = np.einsum("ni,nij->nj", m, slope)
    shared, own = np.zeros((len(X), 18)), np.zeros((len(X), 5))
    shared[:, 0:3] = np.cross(X, pull) * np.radians(1)
    shared[:, 3:6] = pull
    where = (X - g.t) @ g.R / 1000.0
    for k, j in enumerate(shape.joints):
        moved = np.cross(shape.data.xaxis[j], where - shape.data.xanchor[j]) * 1000.0 * np.radians(1)
        s = np.einsum("ni,ni->n", pull, moved @ g.R.T) * shape.moves[part, k]
        if k:
            shared[:, 5 + k] = s
        if k < 5:
            own[:, k] = s
    for k, d in enumerate((1.0, 1e-3, 1.0, 1.0, 0.01, 0.01)):
        lens = g.lens.copy()
        lens[k] += d
        shared[:, 12 + k] = np.einsum("ni,ni->n", m, project(X, lens) - p) / d
    return e, shared, own, wanted


def _heights(kin: Kinematics, zeros, touches):
    kin.zero = np.asarray(zeros, float)
    return np.array([kin.point(q, TIP)[2] for q in touches])


@dataclass
class Fit:
    guess: Guess
    error_px: float                         # median distance between the outline and the edges it was matched to
    share: float                            # share of the outline that has an edge within 3 px
    touch_mm: list                          # how far each touch is from the common desk height
    wobble: np.ndarray                      # per picture: how far the readings seem to be off (deg)


def refine(shape: ArmShape, shots: Shots, start: Guess, touches=(), prior: Guess | None = None, zero_deg: float = ZERO_DEG, which=None, rounds=ROUNDS, wobble=None) -> Fit:
    """Move the outline of the model onto the edges in the pictures, all pictures together.

    touches: joint readings at which the fingertip met the desk. prior: what the lens and the zeros are thought to be,
    the zeros give or take zero_deg. which: use only these pictures.
    """
    which = range(len(shots)) if which is None else which
    prior = prior or Guess(start.R, start.t, start.lens.copy())
    g = Guess(start.R.copy(), start.t.copy(), start.lens.copy(), start.zero.copy(), start.desk)
    wobble = np.zeros((len(shots), 5)) if wobble is None else wobble.copy()
    touches = np.asarray(touches, float).reshape(-1, 5)
    kin = Kinematics(ANY_ANGLE) if len(touches) else None
    spread = np.r_[np.full(6, 1e4), np.full(4, zero_deg), GRIP_DEG, 1e3, LENS[0] * prior.lens[0], LENS[1:]]
    for reach, soft, times, free in rounds:
        tight = spread * np.r_[np.ones(6), np.full(5, free), 1.0, max(free, 0.5), np.full(5, free)]
        for _ in range(times):
            A = np.diag(1 / tight**2)
            b = -np.r_[np.zeros(6), g.zero - prior.zero, 0.0, g.lens - prior.lens] / tight**2
            hidden = []
            for i in which:
                e, shared, own, _ = _view(shape, shots, i, g, wobble[i], reach)
                if len(e) < 15:
                    continue
                weight = 1 / (1 + (e / soft)**2)**2 / POINT_PX**2
                aa, ab, bb = (shared * weight[:, None]).T @ shared, (shared * weight[:, None]).T @ own, (own * weight[:, None]).T @ own
                bb += np.eye(5) / (READING_DEG * free)**2
                ra, rb = shared.T @ (weight * e), own.T @ (weight * e) - wobble[i] / (READING_DEG * free)**2
                inv = np.linalg.inv(bb)                                       # this pose's own readings are solved for and put aside
                A, b = A + aa - ab @ inv @ ab.T, b + ra - ab @ inv @ rb
                hidden.append((i, inv, ab, rb))
            if len(touches):
                up = _heights(kin, g.zeros, touches)
                rise = np.stack([(_heights(kin, g.zeros + d, touches) - _heights(kin, g.zeros - d, touches)) / 0.4 for d in np.eye(5)[1:] * 0.2], 1)
                rows, e = np.zeros((len(up), 18)), up - g.desk
                rows[:, 6:10], rows[:, 11] = -rise, 1.0
                weight = 1 / (1 + (e / 4.0)**2)**2 / TOUCH_MM**2
                A, b = A + (rows * weight[:, None]).T @ rows, b + rows.T @ (weight * e)
            step = np.linalg.solve(A, b)
            step[:3], step[6:11] = np.clip(step[:3], -6, 6), np.clip(step[6:11], -3, 3)
            for i, inv, ab, rb in hidden:
                wobble[i] = np.clip(wobble[i] + inv @ (rb - ab.T @ step), -1.5, 1.5)
            turn = cv2.Rodrigues(np.radians(step[:3]))[0]
            g = Guess(turn @ g.R, turn @ g.t + step[3:6], g.lens + step[12:], g.zero + step[6:11], g.desk + step[11])
    off, wanted = [], 0
    for i in which:
        e, _, _, n = _view(shape, shots, i, g, wobble[i], 8)
        off.append(np.abs(e))
        wanted += n
    off = np.concatenate(off) if off else np.zeros(0)
    return Fit(g, float(np.median(off)) if len(off) else np.inf, float((off < 3).sum() / max(wanted, 1)),
               [round(float(v), 2) for v in _heights(kin, g.zeros, touches) - g.desk] if len(touches) else [], wobble)


def solve(shape: ArmShape, shots: Shots, **kw) -> Fit:
    """From the pictures alone: search all over, go on with the first find whose outline comes to lie on edges. If none
    does, search again elsewhere. kw: see refine."""
    best = None
    for seed in range(3):
        for _, g in search(shape, shots, seed):
            rough = refine(shape, shots, g, rounds=FIRST, **kw)
            if best is None or rough.share > best.share:
                best = rough
            if rough.share > FITS:
                return refine(shape, shots, rough.guess, rounds=ROUNDS[1:], wobble=rough.wobble, **kw)
    return best


# ---- how far to trust it ----
GRID = tuple((r, b) for r in (150.0, 195.0, 240.0) for b in (-40.0, -20.0, 0.0, 20.0, 40.0))      # mm from the pan axis, bearing in deg


def apart(a: Guess, b: Guess, size) -> np.ndarray:
    """Two calibrations: something lies on the desk, both reach for the pixel it is seen at. How far apart (mm: x, y,
    height) do the fingers end up, at the places of GRID?"""
    ka, kb, local, out = Kinematics(ANY_ANGLE, zero_deg=a.zeros), Kinematics(ANY_ANGLE, zero_deg=b.zeros), grasp_point(30.0), []
    ca, cb = a.camera(size), b.camera(size)
    for r, bearing in GRID:
        xy = np.array([PAN_AXIS_X + r * np.cos(np.radians(bearing)), r * np.sin(np.radians(bearing))])
        there = cb.to_table(ca.project([[*xy, 0.0]]))[0]
        try:
            q = kb.solve((*there, b.desk + 12.0), local, bearing, max_tilt_deg=15.0)
        except Unreachable:
            out.append([99.0, 99.0, 99.0])                                    # not even near
            continue
        tip = ka.point(q, local)
        out.append([*(tip[:2] - xy), tip[2] - a.desk - 12.0])
    return np.array(out)


def halves(shape: ArmShape, shots: Shots, fit: Fit, touches=(), **kw) -> np.ndarray:
    """Solve again from every other picture and from the rest: how far apart the two answers put the fingers (mm, at the
    places of GRID). Half of that is about how far off the full answer is."""
    two = [refine(shape, shots, fit.guess, touches, which=range(k, len(shots), 2), rounds=LAST, wobble=fit.wobble, **kw).guess for k in (0, 1)]
    return np.hypot(*apart(*two, shots.size)[:, :2].T) / 2


def draw(shape: ArmShape, shots: Shots, i: int, fit: Fit) -> np.ndarray:
    """Picture i with the outline of the model on it, for a person to look at."""
    g, out = fit.guess, shots.images[i].copy()
    X, _, _ = shape.outline(shots.readings[i] + np.r_[fit.wobble[i], 0.0] + np.r_[0.0, g.zero], g.R, g.t, g.lens[0], step=1)
    for u, v in np.round(project(X, g.lens)).astype(int):
        cv2.circle(out, (int(u), int(v)), 1, (0, 0, 255), -1, cv2.LINE_AA)
    return out


# ---- where is the hand really? ----
FINGER_MM, END_MM = 30.0, 11.0              # the last stretch of the fixed finger that is looked for, and how much of it counts as its end
FAR_PX = 16                                 # how far from where the joints put it it is looked for
HALO_PX = 2.0                               # the edges of a light thing lie about this much outside it: cameras sharpen
EVEN = 20.0                                 # how much the lightness of the finger may vary (standard deviation) beyond what the directions of its faces explain. In full view 4 to 18; where the wrist camera and its cable covered it 26 and more


def hand_off(shape: ArmShape, image, joints_deg, grip_deg: float, table: Table, halo: float = HALO_PX) -> dict:
    """Where is the tip of the fixed finger by the joints, and where in the picture? Returns {"joints_mm": x, y, z in the arm's own coordinates, "px": where it is seen, "match": 0 to 1,
    "halo": how many px its edges lie outside the model's, None if only one side of it is in view}.

    The outline of the finger's last stretch is drawn where the joints put it and moved until it lies on the edges of the picture. match is the share of its end that then does; 0 if less than half
    of either side does (on the left the other finger covers one, and the wrist camera part of the other) or if something covers the finger. shape: made for a picture twice as
    large, or the finger has too few points. halo: what to go by when one side alone cannot tell. Only the finger, because more of the hand is often covered, from above mostly by the wrist camera,
    which the model does not have: on the real arm the outline of the whole hand came to lie on that in 6 of 12 pictures, and the answer was wrong by up to 10 mm (31 December 2026). far_cal.short
    compares the two."""
    g, joints = Guess.of(table), np.r_[np.asarray(joints_deg, float), grip_deg]
    see = (joints + np.r_[g.zeros, 0.0], g.R, g.t, g.lens[0] * 2 * shape.size[0] / image.shape[1])
    X, n, part = shape.outline(*see, step=1)
    hand = shape.data.body("gripper")
    turn, origin = hand.xmat.reshape(3, 3).copy(), hand.xpos * 1000
    high = lambda points: (((points - g.t) @ g.R - origin) @ turn)[:, 2] - TIP_Z        # mm up the finger from its tip
    tip, up = (project((g.R @ (origin + turn @ (np.array(TIP) + [0.0, 0.0, z])) + g.t)[None], g.lens)[0] for z in (0.0, FINGER_MM))
    along = (tip - up) / max(np.linalg.norm(tip - up), 1e-9)
    across = np.array([-along[1], along[0]])
    p = project(X, g.lens)
    n = project(X + np.c_[n, np.zeros(len(n))] * X[:, 2:] / 640.0, g.lens) - p
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    keep = (part == hand.id) & (high(X) < FINGER_MM) & (p > 20).all(1) & (p < np.array(image.shape[1::-1]) - 20).all(1)
    X, p, n = X[keep], p[keep], n[keep]
    of = np.where(high(X) < END_MM, 0, np.where(n @ across > 0, 1, 2))                  # which part: the end, one side, the other side
    flat, facing = shape.faces(hand.id, *see)
    middle = (high(flat) > 0.15 * FINGER_MM) & (high(flat) < 0.8 * FINGER_MM)
    flat, facing = project(flat[middle], g.lens), facing[middle]
    shape.pose(joints + np.r_[table.zero, 0.0])                                         # in the arm's own coordinates; above, the base joint counts as having no zero error
    found = {"joints_mm": np.round(hand.xpos * 1000 + hand.xmat.reshape(3, 3) @ np.array(TIP), 2).tolist(), "px": np.round(tip, 2).tolist(), "match": 0.0, "halo": None}
    parts = [k for k in range(3) if (of == k).sum() > 2]
    if len(parts) < 2 or parts[0] != 0:
        return found
    light, green = (cv2.GaussianBlur(c, (0, 0), 1.0).astype(np.float32) for c in cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB))[:2])
    soft = cv2.GaussianBlur(green, (0, 0), 2.0)
    slope = [cv2.Sobel(soft, cv2.CV_32F, *d, ksize=3) / 8 for d in ((1, 0), (0, 1))]
    look = lambda picture, at: cv2.remap(picture, *at.astype(np.float32).T[:, None], cv2.INTER_LINEAR)[0]

    def placed(v, points=p):
        """Points of the finger moved by v: px along the finger, px across it, deg turned. The outline is also px grown."""
        a = np.radians(v[2])
        m = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        at = (points - tip) @ m.T + tip + v[0] * along + v[1] * across
        return (at + v[3] * n @ m.T, n @ m.T) if points is p else at

    def clear(v):
        """How clearly the picture turns from hand to mat along it, all its parts and the worst of them."""
        q, out = placed(v)
        fall = np.maximum(-sum(look(s, q) * out[:, k] for k, s in enumerate(slope)), 0.0)
        each = [fall[of == k].mean() for k in parts]
        return float(np.mean(each) + min(each))

    v = max((np.array([a, b, 0.0, halo / 2]) for a in range(-FAR_PX, FAR_PX + 1, 2) for b in range(-9, 10, 2)), key=clear)
    for step in (1.0, 0.5):
        for _ in range(10):
            better = max([v, *(v + np.array([a, b, c, 0.0]) * step for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1))], key=clear)
            if np.allclose(better, v):
                break
            v = better
    for reach in (5, 4, 3, 3, 3, 3):                                                    # then exactly onto the edges
        q, out = placed(v)
        e, ok = _edges(green, q, out, reach)
        arm = q - tip - v[0] * along - v[1] * across
        rows = np.stack([out @ along, out @ across, np.radians(out[:, 1] * arm[:, 0] - out[:, 0] * arm[:, 1]), np.ones(len(q))], 1)
        weight, hold = ok / np.bincount(of, minlength=3)[of] / (1 + (e / 1.2)**2), np.array([1e-5, 1e-5, 0.02, 0.05 if len(parts) > 2 else 5.0])
        v = v + np.clip(np.linalg.solve((rows * weight[:, None]).T @ rows + np.diag(hold), rows.T @ (weight * e) - hold * (v - [0.0, 0.0, 0.0, halo])), -2, 2)
        v[2] = np.clip(v[2], -3, 3)
    q, out = placed(v)
    e, ok = _edges(green, q, out, 5)
    end, *sides = ((ok & (np.abs(e) < 2.0))[of == k].mean() for k in parts)
    # something in front of the finger? Its faces may be light and dark, depending on where the lamp is, but then the directions they face explain it
    lit, by = look(light, placed(v, flat)), np.c_[np.ones(len(flat)), facing]
    even = len(lit) > 30 and (lit - by @ np.linalg.lstsq(by, lit, rcond=1e-3)[0]).std() < EVEN
    return {**found, "px": np.round(tip + v[0] * along + v[1] * across, 2).tolist(), "match": round(float(end), 2) if even and max(sides) >= 0.5 else 0.0, "halo": round(float(v[3]), 2) if len(parts) > 2 else None}


# ---- is a calibration still right? ----
# The outline lies further than this from where it should: something moved. On real photos (the authors' arm, 18 pictures) an
# untouched camera gave 1 to 4 px and one knocked by 10 px gave 8 to 12. A calibration made with the flat sheet is right on
# the desk but not up where the arm is: there 2 to 18 px mean nothing, and two photos of the same scene can give both.
MOVED_PX, MOVED_SHEET_PX = 6.0, 30.0
CLEAR_MATCH = 0.45                          # below this share of the outline on edges, wherever it is put, the photo says nothing


def moved(image, joints_deg, grip_deg: float, table: Table) -> dict:
    """One photo of the arm as it stands. Draws the outline where the calibration says it should be and shifts and turns
    it until it lies on the edges in the photo. Returns {"moved": yes or no, "px": how far it had to go, "mm": the same on
    the desk, "match": share of the outline then on an edge, "before": without moving it, "clear": whether the photo can tell}."""
    h, w = image.shape[:2]
    g, shape = Guess.of(table), ArmShape((w, h))
    try:
        X, n, _ = shape.outline(np.r_[np.asarray(joints_deg, float), grip_deg] + np.r_[g.zeros, 0.0], g.R, g.t, g.lens[0])
    finally:
        shape.close()
    p = project(X, g.lens)
    n = project(X + np.c_[n, np.zeros(len(n))] * X[:, 2:] / 640.0, g.lens) - p
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    keep = (p > 8).all(1) & (p[:, 0] < w - 9) & (p[:, 1] < h - 9)
    p, n = p[keep], n[keep]
    if len(p) < 30:
        return {"moved": False, "px": 0.0, "mm": 0.0, "match": 0.0, "before": 0.0, "clear": False}
    green = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[..., 1].astype(np.float32)
    middle = p.mean(0)

    def match(blur):
        """Share of the outline on an edge between arm and mat, as a function of (right px, down px, turned deg)."""
        soft = cv2.GaussianBlur(green, (0, 0), blur)
        gx, gy = (cv2.Sobel(soft, cv2.CV_32F, *d, ksize=3) / 8 for d in ((1, 0), (0, 1)))

        def share(v):
            a = np.radians(v[2])
            m = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            q, k = np.round((p - middle) @ m.T + middle + v[:2]).astype(int), n @ m.T
            ok = (q >= 0).all(1) & (q[:, 0] < w) & (q[:, 1] < h)
            fall = -(gx[q[ok, 1], q[ok, 0]] * k[ok, 0] + gy[q[ok, 1], q[ok, 0]] * k[ok, 1])
            return float(np.clip(fall * blur / EDGE * 2.0, 0, 1).sum() / len(p))

        return share

    coarse, fine = match(5.0), match(1.5)
    tries = [(x, y, t) for t in np.arange(-9, 9.1, 3.0) for x in range(-160, 161, 8) for y in range(-160, 161, 8)]
    best = max([(0.0, 0.0, 0.0), *tries], key=coarse)
    for step, share in ((4.0, coarse), (2.0, coarse), (1.0, fine), (0.5, fine)):
        for _ in range(12):
            around = [np.add(best, d) for d in np.array([(x, y, t / 4.0) for x in (-1, 0, 1) for y in (-1, 0, 1) for t in (-1, 0, 1)]) * step]
            new = max([best, *around], key=share)
            if np.allclose(new, best):
                break
            best = tuple(new)
    a, corners = np.radians(best[2]), p - middle
    turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    far = float(np.sqrt((((corners @ turn.T - corners) + best[:2])**2).sum(1).mean()))
    here, there = fine((0.0, 0.0, 0.0)), fine(best)
    clear, most = there > CLEAR_MATCH, MOVED_PX if "self" in table.report else MOVED_SHEET_PX
    return {"moved": clear and far > most and here < 0.9 * there, "px": round(far, 1), "mm": round(far * table.camera.mm_per_px(*MIDDLE), 1), "match": round(there, 2), "before": round(here, 2), "clear": clear}
