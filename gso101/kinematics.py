"""Forward and inverse kinematics of the SO-101. Always mm and degrees on the outside.

Gripper frame (the gripper link of the model): x from the fixed finger to the moving one, y across the finger faces,
z towards the wrist.
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from .config import ARM, ROOT

MODEL = ROOT / "sim" / "assets" / "so101.xml"
PAN_AXIS_X = 38.8353        # x of the shoulder pan axis in the base frame
FIXED_FACE_X = -7.9         # x of the inner face of the fixed finger in the gripper frame
TIP_Z = -104.4              # z of the lowest point of the fingertip in the gripper frame
STRAIGHT = -74.0            # true elbow angle with upper arm and forearm in one line
UPPER, FORE = 116.0, 135.0  # length of the upper arm and of the forearm


class Unreachable(ValueError):
    """The target is out of reach, or only reachable with more tilt than allowed."""


def load_model(extra: str = "", base_joint: str = "") -> mujoco.MjModel:
    """Load the arm model; extra is scene XML to add. The model refers to a material of a gripper label, a blank one is
    added here.

    base_joint adds a joint to the base, so the simulator can let the base tip up; without it the base is fixed.
    """
    xml = MODEL.read_text(encoding="utf-8").replace('meshdir="meshes"', f'meshdir="{MODEL.parent / "meshes"}"')
    body = xml[xml.index("<mujoco"):xml.rindex("</mujoco>")]
    head = body.index(">", body.index('<body name="base"')) + 1
    body = body[:head] + base_joint + body[head:]
    blank = '<asset><material name="mat_marker_10" rgba="0.95 0.95 0.95 1"/></asset>'
    return mujoco.MjModel.from_xml_string(f"{body}{blank}{extra}</mujoco>")


def grasp_point(width_mm: float, side_clearance_mm: float = 0.0) -> np.ndarray:
    """Where the middle of a gripped object sits in the gripper frame (at fingertip height).

    After closing, the object is against the fixed finger, so its middle is half a width away from it. While lowering,
    leave side_clearance for the fixed finger.
    """
    return np.array([FIXED_FACE_X + width_mm / 2 + side_clearance_mm, 0.0, TIP_Z])


def across(columns, v) -> np.ndarray:
    """Cross product of every column with v, to the last bit what np.cross gives; that one took a third of the time of working out a posture."""
    x, y, z = columns
    return np.array([y * v[2] - z * v[1], z * v[0] - x * v[2], x * v[1] - y * v[0]])


class Kinematics:
    """One instance per thread: MuJoCo data cannot be shared.

    All joint angles outside are servo readings. zero_deg is the calibrated correction: true angle = reading + zero_deg.
    """

    def __init__(self, limits_deg: np.ndarray, roll_range_deg=(-100.0, 100.0), zero_deg=None):
        self.zero = np.zeros(5) if zero_deg is None else np.asarray(zero_deg, float).copy()
        self.model = load_model()
        self.data = mujoco.MjData(self.model)
        self._adr = [self.model.jnt_qposadr[self.model.joint(n).id] for n in ARM]
        self._grip_adr = self.model.jnt_qposadr[self.model.joint("gripper").id]
        self._body = self.model.body("gripper").id
        self._pads = (self.model.geom("pad_fixed").id, self.model.geom("pad_moving").id)
        own = np.degrees(np.array([self.model.jnt_range[self.model.joint(n).id] for n in ARM]))
        lim = np.asarray(limits_deg, float)
        self.limits = np.stack([np.maximum(own[:, 0], lim[:, 0]), np.minimum(own[:, 1], lim[:, 1])], axis=1)
        self.limits[4] = [max(self.limits[4, 0], roll_range_deg[0]), min(self.limits[4, 1], roll_range_deg[1])]

    def pose(self, q_deg) -> tuple[np.ndarray, np.ndarray]:
        """Origin (mm) and rotation matrix of the gripper frame."""
        self.data.qpos[self._adr] = np.radians(np.asarray(q_deg, float)[:5] + self.zero)
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.xpos[self._body] * 1000.0, self.data.xmat[self._body].reshape(3, 3).copy()

    def _other_elbow(self, q) -> np.ndarray:
        """The other posture that puts the hand in the same place the same way: elbow bent to the other side of the straight arm."""
        bend = STRAIGHT - (q[2] + self.zero[2])
        turn = 2 * np.degrees(np.arctan2(FORE * np.sin(np.radians(bend)), UPPER + FORE * np.cos(np.radians(bend))))
        return np.array([q[0], q[1] - turn, q[2] + 2 * bend, q[3] + turn - 2 * bend, q[4]])

    def point(self, q_deg, local_mm) -> np.ndarray:
        p, r = self.pose(q_deg)
        return p + r @ np.asarray(local_mm, float)

    def tip(self, q_deg) -> np.ndarray:
        """Position of the fixed finger tip, used for the height above the table."""
        return self.point(q_deg, (FIXED_FACE_X - 1.0, 0.0, TIP_Z))

    def tilt_deg(self, q_deg) -> float:
        """Angle between the gripper axis and vertical."""
        return float(np.degrees(np.arccos(np.clip(self.pose(q_deg)[1][2, 2], -1.0, 1.0))))

    def jaw_yaw_deg(self, q_deg) -> float:
        """Direction of the closing axis on the table, counterclockwise from the x axis."""
        r = self.pose(q_deg)[1]
        return float(np.degrees(np.arctan2(r[1, 0], r[0, 0])))

    def finger_gap_mm(self, gripper_model_deg: float) -> float:
        """Distance between the inner faces of the two fingers, at the middle of the pads."""
        self.data.qpos[self._adr] = 0.0
        self.data.qpos[self._grip_adr] = np.radians(gripper_model_deg)
        mujoco.mj_kinematics(self.model, self.data)
        r = self.data.xmat[self._body].reshape(3, 3)
        a, b = (r.T @ (self.data.geom_xpos[g] - self.data.xpos[self._body]) * 1000.0 for g in self._pads)
        self.data.qpos[self._grip_adr] = 0.0
        return float(b[0] - a[0] - 3.0)

    def solve(self, xyz_mm, local_mm, jaw_yaw_deg: float, seed_deg=None, max_tilt_deg: float = 0.0,
              lean_deg: float = 0.0, near: bool = False, toward_deg: float | None = None) -> np.ndarray:
        """Joint angles that bring the point local_mm of the gripper to xyz_mm with closing direction jaw_yaw_deg (180 deg
        equivalent).

        lean_deg tilts the fingertips outwards, 0 is vertical; towards toward_deg, by default straight towards the point. Exact solutions first; if unreachable, the one with the
        least tilt within max_tilt_deg; otherwise an error, never an approximation. near=True searches only around seed,
        for continuous paths.
        """
        xyz, local = np.asarray(xyz_mm, float), np.asarray(local_mm, float)
        yaw = np.radians(jaw_yaw_deg)
        want = np.array([np.cos(yaw), np.sin(yaw)])
        bearing = np.arctan2(xyz[1], xyz[0] - PAN_AXIS_X) if toward_deg is None else np.radians(toward_deg)
        lean = np.radians(lean_deg)
        axis = np.array([-np.sin(lean) * np.cos(bearing), -np.sin(lean) * np.sin(bearing), np.cos(lean)])
        lo, hi = self.limits[:, 0], self.limits[:, 1]
        seeds = [] if seed_deg is None else [np.asarray(seed_deg, float)[:5]]
        if not near:
            seeds += [np.array([-np.degrees(bearing), 15.0, 45.0, 60.0, roll]) for roll in (0.0, 80.0, -80.0)]

        best, best_cost = None, np.inf
        for tilt_weight, tilt_ok in ((0.8, 0.5), (0.03, max_tilt_deg)):
            if tilt_weight < 0.1 and max_tilt_deg <= 0.5:
                break
            for s in seeds:
                q = self._descend(np.clip(s, lo + 1e-3, hi - 1e-3), lo, hi, xyz, local, axis, want, tilt_weight)
                if lean_deg and q[2] + self.zero[2] < STRAIGHT:                 # the elbow bent the wrong way: from there the way back in ends at the elbow's limit. Bend it the other way if that also gets there
                    other = self._descend(np.clip(self._other_elbow(q), lo + 1e-3, hi - 1e-3), lo, hi, xyz, local, axis, want, tilt_weight)
                    if np.linalg.norm(self._measure(other, xyz, local, want)[0]) < 0.5:
                        q = other
                off, up, cross = self._measure(q, xyz, local, want)
                tilt = np.degrees(np.arccos(np.clip(up @ axis, -1, 1)))
                if np.linalg.norm(off) < 0.5 and tilt <= tilt_ok + 0.05 and abs(np.degrees(cross)) < 2.0:
                    cost = abs(q[4]) + 3 * tilt
                    if cost < best_cost - 1e-6:
                        best, best_cost = q, cost
            if best is not None:
                return best
        raise Unreachable(f"cannot reach ({xyz[0]:.0f}, {xyz[1]:.0f}, {xyz[2]:.0f}) mm with closing direction {jaw_yaw_deg:.0f} deg")

    def _measure(self, q, xyz, local, want):
        p, r = self.pose(q)
        jaw = r[:2, 0]
        return p + r @ local - xyz, r[:, 2], jaw[0] * want[1] - jaw[1] * want[0]

    def _descend(self, q, lo, hi, xyz, local, axis, want, tilt_weight):
        """Damped least squares with bounds; MuJoCo gives the Jacobian."""
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        dof = [self.model.joint(n).dofadr[0] for n in ARM]
        deg = np.degrees(1.0)

        def residual(q):
            off, up, cross = self._measure(q, xyz, local, want)
            return np.r_[off, tilt_weight * deg * (up - axis)[:2], 0.8 * deg * cross]

        r, damp = residual(q), 1e-3
        for _ in range(60):
            p, rot = self.pose(q)
            mujoco.mj_comPos(self.model, self.data)
            mujoco.mj_jac(self.model, self.data, jp, jr, (p + rot @ local) / 1000.0, self._body)
            turn = jr[:, dof]                                   # rotation axis per radian
            d_up, d_jaw = across(turn, rot[:, 2]), across(turn, rot[:, 0])
            jac = np.vstack([jp[:, dof] * 1000.0, tilt_weight * deg * d_up[:2],
                             0.8 * deg * (d_jaw[0] * want[1] - d_jaw[1] * want[0])]) / deg
            free = np.ones(5, bool)
            for _ in range(5):                                  # first hold the joints that sit on a limit and want to go further
                step = np.zeros(5)
                j = jac[:, free]
                h = j.T @ j
                step[free] = np.linalg.solve(h + damp * np.diag(np.diag(h) + 1e-6), -j.T @ r)
                stuck = free & (((q <= lo + 1e-9) & (step < 0)) | ((q >= hi - 1e-9) & (step > 0)))
                if not stuck.any():
                    break
                free &= ~stuck
                if not free.any():
                    return q
            new = np.clip(q + np.clip(step, -25, 25), lo, hi)
            rn = residual(new)
            if rn @ rn < r @ r:
                small = np.abs(new - q).max() < 1e-5 or (r @ r - rn @ rn) < 1e-12
                q, r, damp = new, rn, max(damp * 0.2, 1e-9)
                if small or rn @ rn < 1e-10:
                    break
            else:
                damp *= 8.0
                if damp > 1e4:
                    break
        return q


class ArmWeight:
    """The arm's own weight: how many degrees of extra command each joint needs to hold it."""

    def __init__(self, deg_per_nm, camera_kg: float = 0.06):
        self.model, self.scale = load_model(), np.asarray(deg_per_nm, float)
        self.model.body_mass[self.model.body("gripper").id] += camera_kg         # the model has no wrist camera and bracket
        self.data, self._out = mujoco.MjData(self.model), np.zeros(self.model.nv)
        self._adr = [self.model.jnt_qposadr[self.model.joint(n).id] for n in ARM]
        self._dof = [self.model.joint(n).dofadr[0] for n in ARM]

    def __call__(self, q_deg) -> np.ndarray:
        self.data.qpos[self._adr] = np.radians(np.asarray(q_deg, float)[:5])
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_comVel(self.model, self.data)
        mujoco.mj_rne(self.model, self.data, 0, self._out)
        return self._out[self._dof] * self.scale


class Gripper:
    """Conversion between gripper reading (0-100) and finger gap (mm)."""

    def __init__(self, kin: Kinematics, touch_deg: float, span_deg: float):
        self.touch, self.span = float(touch_deg), float(span_deg)
        self._pct = np.linspace(0.0, 60.0, 121)
        self._gap = np.array([kin.finger_gap_mm(self.touch + p / 100 * self.span) for p in self._pct])
        if not np.all(np.diff(self._gap) > 0):
            raise ValueError("the gripper conversion is not monotonic, check gripper.touch_deg and span_deg")

    def gap_mm(self, pct: float) -> float:
        return float(np.interp(pct, self._pct, self._gap))

    def pct(self, gap_mm: float) -> float:
        return float(np.interp(gap_mm, self._gap, self._pct))

    def model_deg(self, pct: float) -> float:
        return self.touch + float(pct) / 100 * self.span
