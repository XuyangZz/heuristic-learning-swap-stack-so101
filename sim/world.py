"""The simulated bench: the same mat colour, overhead camera, cube and plate, with flaws like the real arm's.

- servos with proportional control only and stiff joints: stiffness and friction were measured from real-arm records on 2026-12-24 (StickyJoints)
- offset_deg: calibration zero error, the difference between reading and true angle
- camera position, focal length and lens distortion are the values calibrated on the real setup
"""
from __future__ import annotations

import atexit
import ctypes
import sys
import threading
import time

import cv2
import numpy as np

from gso101.config import ARM, sim_rig  # import gso101 first; it sets MUJOCO_GL
import mujoco                          # noqa: E402
from scipy.optimize import least_squares          # noqa: E402

from gso101.kinematics import PAN_AXIS_X, Kinematics, grasp_point, load_model          # noqa: E402

W, H = 1280, 720
RENDER_W, RENDER_H, RENDER_F = 1600, 900, 760.0
# true pose of our overhead camera, measured 2026-12-23: x, y, height (mm), fore-aft tilt, side tilt, turn (degrees)
REAL_CAM = (299.8, -24.2, 557.0, 0.0, -0.15, -8.2)
BASE_REAR = -22.4       # x of the base's back edge, mm. Pushing down too hard lifts the front about it
STIFF = 12.0            # N·m/rad, about 0.21 N·m/degree. Stiffness of the real arm's servos, from matching the holding force to the modelled weight


class StickyJoints:
    """Joint friction matched to real-arm records: sliding takes one force, starting again from rest a bit more.

    Real-arm slot swap records of 2026-12-24: at the same posture going up and going down, target minus reading differs by twice the friction, giving sliding friction of
    shoulder 2.0, elbow 1.9, wrist pitch 0.6, base pan 0.8, wrist roll 0.5 degrees. The shoulder, after resting, has to be pushed to about 3.3 degrees before it moves up.
    """
    SLIDING = {"shoulder_pan": 0.8, "shoulder_lift": 2.0, "elbow_flex": 1.9, "wrist_flex": 0.6, "wrist_roll": 0.5, "gripper": 0.7}      # degrees; times the servo stiffness gives N·m

    def __init__(self, world, static=(1.15, 1.6), scale=1.0, seed=0):
        """static is how many times larger friction is at rest than sliding, drawn anew at every stop; may also be {joint name: range, "others": range}. scale scales all friction together."""
        rest = static.get("others", (1.15, 1.6)) if isinstance(static, dict) else static
        self.world, self.static = world, [static.get(n, rest) if isinstance(static, dict) else static for n in (*ARM, "gripper")]
        self.rng = np.random.default_rng(seed)
        self.dofs = [(world.model.joint(n).dofadr[0], scale * self.SLIDING[n] * np.radians(world.model.actuator(n).gainprm[0])) for n in (*ARM, "gripper")]
        self.level = [self.rng.uniform(*v) for v in self.static]
        self.still = [True] * len(self.dofs)
        self.fades, self.carried = 0.0, 0.0          # see SimWorld, stiff

    def as_recorded(self, carried: float = 0.29):
        """Joints as in the record of 2026-12-31 (120 s at 50 Hz on the real arm, far out and near): friction does not drop at once when a joint breaks loose, it takes some degrees
        per second. So a slow joint goes on sticking and jumping: shoulder 52 times by 1.0 degrees, elbow 43 by 1.1, base 10 by 0.7, wrist 16 by 1.0; here 25 x 1.1, 32 x 1.4, 6 x 1.4, 13 x 0.6.
        carried: the turning base carries the arm's overturning moment, and its friction is this part of it. The 0.8 degrees measured while swapping slots (0.57 N·m) make it 0.29, which is
        1.4 degrees with the arm stretched out (0.97 N·m), and twice that to get it going: more than glide pushed. The arm of that day does here what it did there: it stood still for a
        second, then lashed out."""
        self.fades, self.carried = 5.0, carried
        self.static = [(1.0 + 0.7 * (r - 1), 1.0 + 1.3 * (r - 1)) for r in (2.2, 1.5, 1.7, 2.4, 2.2, 1.4)]
        for n in ARM:
            self.world.model.dof_damping[self.world.model.joint(n).dofadr[0]] += 0.5

    def step(self):
        model, data = self.world.model, self.world.data
        for i, (dof, sliding) in enumerate(self.dofs):
            speed = abs(data.qvel[dof]) * 57.3
            if self.still[i] and speed > 0.8:
                self.still[i] = False
            elif not self.still[i] and speed < 0.25:                # each time it stops it sticks differently
                self.still[i], self.level[i] = True, self.rng.uniform(*self.static[i])
            if self.fades:
                if i == 0 and self.carried:
                    sliding = max(0.4 * sliding, self.carried * abs(float(data.qfrc_bias[self.dofs[1][0]])))
                model.dof_frictionloss[dof] = sliding * (1.0 + (self.level[i] - 1.0) * np.exp(-speed / self.fades))
            else:
                model.dof_frictionloss[dof] = sliding * (self.level[i] if self.still[i] else 1.0)


def look_down(x, y, height, tilt_x=0.0, tilt_y=0.0, spin=0.0):
    """Extrinsics of the overhead camera (world to camera, OpenCV convention). The top of the picture is in front of the arm. Returns R, t (mm, z from the table)."""
    base = np.array([[0.0, -1, 0], [-1, 0, 0], [0, 0, -1]])
    rx, _ = cv2.Rodrigues(np.radians([tilt_x, 0.0, 0.0]))
    ry, _ = cv2.Rodrigues(np.radians([0.0, tilt_y, 0.0]))
    rz, _ = cv2.Rodrigues(np.radians([0.0, 0.0, spin]))
    r = rz @ ry @ rx @ base
    return r, -r @ np.array([x, y, height], float)


def _rim(top, bottom, height, n=36):
    """The sloping raised rim of the plate, built from a ring of small thin plates."""
    run, rise = (top - bottom) / 2, height - 2.0
    r, lean = (top + bottom) / 4 / 1000, np.arctan2(rise, run)
    half = np.hypot(run, rise) / 2000
    out = []
    for a in np.arange(n) * 2 * np.pi / n:
        out.append(f'<geom type="box" size="{half:.5f} {r * np.tan(np.pi / n) * 1.12:.5f} 0.0008" pos="{r * np.cos(a):.5f} {r * np.sin(a):.5f} {height / 2000 + 0.001:.5f}" '
                   f'quat="{np.cos(a / 2) * np.cos(lean / 2):.5f} {np.sin(a / 2) * np.sin(lean / 2):.5f} {-np.cos(a / 2) * np.sin(lean / 2):.5f} {np.sin(a / 2) * np.cos(lean / 2):.5f}" '
                   'rgba="0.95 0.95 0.95 1" contype="1" conaffinity="7" friction="0.8 0.01 0.001"/>')          # turn into place around the plate centre first, then tilt outwards
    return "".join(out)


# mm, upper arm, forearm, hand: calibrated near with the hand upright such an arm is right there to a millimetre, and its leaning hand comes out 6 to 9 mm short of what the photo shows at 29 to 41 cm, as the
# real arm did on 2026-12-31 (there mostly because its photo was 2 % off; for the program that is the same)
AS_THE_REAL_ONE = (-3.0, -3.0, -6.0)


def fingers(m) -> list[int]:
    """The parts of both fingers that touch things."""
    return [m.geom(n).id for w in ("fixed", "moving") for n in (f"pad_{w}", f"heel_{w}", *(f"tip_{w}_{i}" for i in range(4)))]


# The inner side of a real finger is a stair: flat for 10 mm up from the tip, then 2 mm farther back for another 10 mm, then another 2 mm (measured from the meshes). So only the last 10 mm touch a
# thing with straight sides. mm in the frame of the hand (fixed finger) or of the jaw (moving finger): where the face is, and the middle and half the length of each part along the finger. The round end
# is four narrow pieces, see so101.xml
STAIR = {"fixed": {"face": (-7.9, -9.9, -11.6), "towards": 1.0, "tips": (-102.4, -100.8, -98.55, -95.3), "pad": (-88.35, 4.95), "heel": (-73.9, 9.5)},
         "moving": {"face": (-12.3, -10.3, -8.3), "towards": -1.0, "tips": (-80.0, -78.4, -76.15, -72.9), "pad": (-65.95, 4.95), "heel": (-52.5, 8.5)}}


def true_fingers(m) -> None:
    """Give the fingers that touch things their real outline. The original model has one flat pad on each, 14 mm wide down to the tip, and the one on the moving finger turned by 10 degrees so that both are
    parallel on a 3 cm cube. The real ones are parallel on 1 cm; on the slot box, 5 cm, they stand open by 30 degrees towards the tips and push it away as they close: on the real arm (2027-01-01) it slipped
    out, 41 cm away, where the simulated one held it every time."""
    for which, s in STAIR.items():
        along = 2 if which == "fixed" else 1                                       # the axis of that frame that runs along the finger
        for name, face, (middle, half) in ((f"pad_{which}", s["face"][1], s["pad"]), (f"heel_{which}", s["face"][2], s["heel"]), *((f"tip_{which}_{i}", s["face"][0], (v, None)) for i, v in enumerate(s["tips"]))):
            g = m.geom(name)
            g.pos[0], g.pos[along] = (face - s["towards"] * g.size[0] * 1000) / 1000, middle / 1000
            if half:
                g.size[2] = half / 1000
            if which == "moving":
                g.quat[:] = np.sqrt(0.5), -np.sqrt(0.5), 0.0, 0.0


def lengthen(model, links_mm) -> None:
    """Make upper arm, forearm and hand of this arm model so many mm longer."""
    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    fingers = d.body("wrist").xmat.reshape(3, 3).T @ -d.body("gripper").xmat.reshape(3, 3)[:, 2]
    for name, more in zip(("lower_arm", "wrist", "gripper"), links_mm):
        at = model.body_pos[model.body(name).id]
        at += (fingers if name == "gripper" else at / np.linalg.norm(at)) * more / 1000


def calibrated_near(links_mm) -> tuple[list[float], float]:
    """(joint zeros deg, height of the desk in the arm's coordinates mm) that a calibration near the arm with the hand upright finds if the links are so much longer than the model's."""
    anywhere = np.array([[-180.0, 180.0]] * 5)
    model, real, held = Kinematics(anywhere), Kinematics(anywhere), grasp_point(20.0)
    lengthen(real.model, links_mm)
    poses = [model.solve((PAN_AXIS_X + r, 0.0, z), held, turn, max_tilt_deg=8.0) for r in (150, 185, 220, 250) for z in (5, 50) for turn in (0.0, 90.0)]
    there = [real.point(q, held) for q in poses]

    def off(v):
        model.zero = np.r_[0.0, v[:3], 0.0]
        return np.r_[np.concatenate([(model.point(q, held) - p)[[0, 2]] - [0.0, v[3]] for q, p in zip(poses, there)]), v[:3] / 4.0]
    *zero, desk = least_squares(off, np.zeros(4)).x
    return [0.0, *map(float, zero), 0.0], float(desk)


class SimWorld:
    """Implements the backend interface the executor needs: read / write / tick / now / frame."""

    def __init__(self, cube=(230.0, 60.0, 20.0), plate=(230.0, -90.0), cube_size=29.0, plate_shape=(140.0, 95.0, 14.0), table_z=-2.4,
                 offset_deg=(0.0, 0.0, 0.0, 0.0, 0.0), touch_deg=-46.0, span_deg=130.0, control_hz=50, grip_friction=0.5,
                 cam=REAL_CAM, f=705.3, aspect=1.0101, centre=(679.2, 352.1), dist=(0.158, -0.156, 0.0, 0.0),
                 start_deg=(0.0, -101.0, 93.0, 55.0, 0.0), start_pct=20.0, realtime=False, bodies="", assets="",
                 joint_friction=None, friction_scale=1.0, static=(1.15, 1.6), seed=0, loose_base=0.0, grip_torque=0.0, base_give=0.0, stiff=None, tires_after=0.0, links_mm=(0.0, 0.0, 0.0)):
        """Joints are stiff like the real arm's by default; for friction_scale and static see StickyJoints.

        loose_base: how many newtons the hand pushing down at 235 mm straight ahead needs to lift the front of the base. 0 means bolted down. The real base just stands there, about 2-3 N;
        once lifted the joint readings do not show it, and the hand is a dozen mm higher than read (recorded on the real arm stacking the tall ring, 2026-12-25).

        base_give: how many degrees a base clamped to the desk edge gives way per N·m the arm leans on it, towards the arm. The joint readings do not show it either; stretched out
        the hand hangs lower and farther out than read. 0 means rigid. Not measured on the real arm (its front feet moved less than 0.3 degrees when it was stretched to 43 cm, 2026-12-30).

        grip_torque: most N·m the gripper servo gives, 0 unlimited. A few seconds into holding something the real arm enters overload protection with a fifth of the force left, and a held ring flips in the fingers when bumped (recorded 2026-12-26).
        tires_after: seconds of pushing after which it comes to that; until then, and again whenever the goal goes back towards open, it has its full force (1.5 N·m). About 1.7 on the real arm.
        0 means it is tired from the start: then it cannot even push a cube along that one finger touches high up, which the real one does.
        stiff: joints as recorded on the real arm on 2026-12-31, for everything done with the arm stretched out; the number is the turning base's friction per overturning moment (0.29),
        see StickyJoints.as_recorded.
        links_mm: how much longer than the model upper arm, forearm and hand are (negative: shorter). The joint readings do not show it. See AS_THE_REAL_ONE.
        With joint_friction (N·m) the old simplified joints are used instead: constant friction, half the real stiffness. Only for a few tests; smooth motion (glide) does not work with them.
        """
        self.table_z, self.touch, self.span = table_z, touch_deg, span_deg
        self.offset = np.asarray(offset_deg, float)
        self.K = np.array([[f, 0, centre[0]], [0, f * aspect, centre[1]], [0, 0, 1.0]])
        self.dist = np.asarray(dist, float)
        self.R, self.t = look_down(*cam)
        z = table_z / 1000
        s = cube_size / 2000
        extra = f"""
        <option timestep="0.002" cone="elliptic" impratio="10" noslip_iterations="4"/>
        <asset><texture type="skybox" builtin="gradient" rgb1="0.82 0.87 0.89" rgb2="0.45 0.53 0.56" width="64" height="256"/></asset>
        <visual><global offwidth="{RENDER_W}" offheight="{RENDER_H}"/><quality shadowsize="4096"/>
          <headlight diffuse="0.45 0.45 0.45" ambient="0.45 0.45 0.45" specular="0 0 0"/></visual>
        <worldbody>
          <light pos="0.5 0.4 1.6" dir="-0.2 -0.25 -1" directional="true" diffuse="0.35 0.35 0.35" specular="0 0 0"/>
          <geom name="table" type="box" pos="0.2 0 {z - 0.01}" size="0.8 0.8 0.01" rgba="0.19 0.52 0.50 1" contype="1" conaffinity="7" friction="0.9 0.01 0.001"/>
          <body name="plate" pos="{plate[0] / 1000} {plate[1] / 1000} {z}">
            <geom type="cylinder" size="{plate_shape[1] / 2000} 0.001" pos="0 0 0.001" rgba="0.95 0.95 0.95 1" contype="1" conaffinity="7" friction="0.8 0.01 0.001"/>
            {_rim(*plate_shape)}
          </body>
          <body name="cube" pos="{cube[0] / 1000} {cube[1] / 1000} {z + s}" euler="0 0 {np.radians(cube[2])}">
            <freejoint/>
            <geom name="cube" type="box" size="{s} {s} {s}" rgba="0.93 0.33 0.33 1" density="450" contype="1" conaffinity="7"
                  friction="{grip_friction} 0.02 0.002" solref="0.005 1" solimp="0.95 0.99 0.001"/>
          </body>
          {bodies}
          <camera name="top" pos="0 0 1"/><camera name="wrist" pos="0 0 1"/>
        </worldbody>{assets}"""
        rock = f'<joint name="rock" type="hinge" axis="0 1 0" pos="{BASE_REAR / 1000} 0 {z}" range="-0.2 0" limited="true" damping="0.2" armature="0" frictionloss="0"/>' if loose_base else ""
        give = "".join(f'<joint name="give_{n}" type="hinge" axis="{axis}" pos="0 0 {z}" stiffness="{1 / np.radians(base_give):.2f}" damping="0.6" armature="0" frictionloss="0"/>'
                       for n, axis in (("pitch", "0 1 0"), ("roll", "1 0 0"))) if base_give else ""
        m = self.model = load_model(extra, rock + give)
        lengthen(m, links_mm)
        if give:                                       # it sits in a clamp, not on the table: the front going down must not press on the table
            for g in range(m.ngeom):
                if m.geom_bodyid[g] == m.body("base").id:
                    m.geom_contype[g] = m.geom_conaffinity[g] = 0
        d = self.data = mujoco.MjData(m)
        for n in (*ARM, "gripper"):                    # servos are proportional only
            a, kp = m.actuator(n), STIFF if joint_friction is None and n in ARM else 6.6
            a.gainprm[0], a.biasprm[1], a.biasprm[2] = kp, -kp, -0.05
            m.dof_frictionloss[m.joint(n).dofadr[0]] = joint_friction or 0.0
        self.tires, self._tired, self._tires_after, self._pushed, self._grip_goal = tires_after > 0, grip_torque, tires_after, 0.0, -np.inf
        self._fresh = float(m.actuator("gripper").forcerange[1])
        if grip_torque and not self.tires:
            self._grip_force(grip_torque)
        self.joints = StickyJoints(self, static, friction_scale, seed) if joint_friction is None else None
        if stiff is not None:
            self.joints.as_recorded(stiff)
        m.body_mass[m.body("gripper").id] += 0.06      # wrist camera and mount
        true_fingers(m)
        for g in fingers(m):                           # 1.5 in the original model, too sticky: even a crooked cube stays held. Printed parts are really about 0.3-0.6
            m.geom_friction[g] = [grip_friction, 0.02, 0.002]
        self._aim("top", (-self.R.T @ self.t) / 1000 + [0, 0, z], self.R)
        self._adr = [m.jnt_qposadr[m.joint(n).id] for n in (*ARM, "gripper")]
        self._act = [m.actuator(n).id for n in (*ARM, "gripper")]
        m.actuator_ctrllimited[:] = 0
        d.qpos[self._adr] = np.radians(np.r_[np.asarray(start_deg) + self.offset, self._to_model(start_pct)])
        if loose_base:                                 # the modelled weight holds the base down too much; add a fixed torque so that it lifts at exactly loose_base newtons
            rock, rest = m.joint("rock").dofadr[0], d.qpos[self._adr].copy()
            d.qpos[self._adr[:5]] = np.radians([0.0, 11.4, 1.5, 81.0, 0.0])
            mujoco.mj_forward(m, d)
            d.qfrc_applied[rock] = loose_base * (235.0 - BASE_REAR) / 1000 + d.qfrc_bias[rock]
            d.qpos[self._adr] = rest
        d.ctrl[self._act] = d.qpos[self._adr]
        self._sub = int(round(1 / control_hz / m.opt.timestep))
        self._local, self._renderers = threading.local(), []      # a rendering context may only be used in the thread that created it
        self._lock = threading.RLock()
        self._map = {"top": self._undistort_map(self.K, self.dist)}
        self._wrist = sim_rig()["cameras"]["wrist"]["hand_eye"]      # mounted as on the real arm
        self.realtime = realtime
        self.boards = []           # calibration sheets overlaid on the picture: (grey image, mm per pixel, R, t)
        self.noise = np.random.default_rng(0)
        atexit.register(self.close)          # rendering contexts must be freed before the interpreter exits
        mujoco.mj_forward(m, d)
        for _ in range(100):
            mujoco.mj_step(m, d)

    def _to_model(self, pct):
        return self.touch + pct / 100 * self.span

    # ---- executor backend interface ----
    def read(self):
        with self._lock:
            q = np.degrees(self.data.qpos[self._adr])
        arm = np.round((q[:5] - self.offset) / 0.0879) * 0.0879          # encoder resolution
        return np.r_[arm, np.clip((q[5] - self.touch) / self.span * 100, 0, 100)]

    def _grip_force(self, most: float) -> None:
        a = self.model.actuator("gripper")
        a.forcelimited[0], a.forcerange[:] = 1, (-most, most)

    def _tire(self, seconds: float) -> None:
        """The gripper servo's protection: pushing at its limit for long it cuts its own force; the goal going back towards open, if only a hair, gives it back (motion.Executor.regrip)."""
        i, goal = self.model.actuator("gripper").id, float(self.data.ctrl[self.model.actuator("gripper").id])
        if goal > self._grip_goal + 1e-3:
            self._pushed = 0.0
            self._grip_force(self._fresh)
        self._grip_goal = goal
        self._pushed = self._pushed + seconds if self._pushed > self._tires_after or abs(self.data.actuator_force[i]) > 0.8 * self._fresh else 0.0
        if self._pushed > self._tires_after:
            self._grip_force(self._tired)

    def write(self, goal):
        self.data.ctrl[self._act] = np.radians(np.r_[np.asarray(goal[:5]) + self.offset, self._to_model(goal[5])])

    def tick(self):
        with self._lock:
            for i in range(self._sub):
                if self.joints and i % 2 == 0:
                    self.joints.step()
                mujoco.mj_step(self.model, self.data)
            if self._tires_after:
                self._tire(self._sub * self.model.opt.timestep)
        if self.realtime:
            time.sleep(self._sub * self.model.opt.timestep)

    def now(self):
        return float(self.data.time)

    def _aim(self, name, at, turn):
        """Put a camera at world coordinates at (metres); turn is the world-to-camera rotation (OpenCV convention)."""
        c, q = self.model.camera(name).id, np.zeros(4)
        mujoco.mju_mat2Quat(q, np.stack([turn[0], -turn[1], -turn[2]], axis=1).ravel())
        self.model.cam_pos[c], self.model.cam_quat[c] = at, q
        self.model.cam_fovy[c] = 2 * np.degrees(np.arctan(RENDER_H / 2 / RENDER_F))

    def hang(self, K, dist, R, t):
        """Hang the overhead camera elsewhere; what these are, see gso101/table.py."""
        self.K, self.dist, self.R, self.t = (np.asarray(v, float) for v in (K, dist, R, t))
        self._aim("top", (-self.R.T @ self.t + [0, 0, self.table_z]) / 1000, self.R)
        self._map["top"] = self._undistort_map(self.K, self.dist)

    def _follow_hand(self):
        """The wrist camera follows the gripper."""
        hand, w = self.data.body("gripper"), self._wrist
        r = hand.xmat.reshape(3, 3)
        self._aim("wrist", hand.xpos + r @ np.array(w["at_mm"]) / 1000, cv2.Rodrigues(np.array(w["turn"], float))[0] @ r.T)
        mujoco.mj_camlight(self.model, self.data)
        if "wrist" not in self._map:
            (cx, cy), f = w["centre_px"], w["focal_px"]
            dist = np.array([w["distortion"], w.get("distortion2", 0.0), 0, 0])
            self._map["wrist"] = self._undistort_map(np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]), dist)

    def _wrist_pose(self):
        """The wrist camera's extrinsics now, like self.R and self.t for the overhead one (mm, z from the table)."""
        hand, w = self.data.body("gripper"), self._wrist
        r = hand.xmat.reshape(3, 3)
        turn = cv2.Rodrigues(np.array(w["turn"], float))[0] @ r.T
        at = hand.xpos * 1000 + r @ np.array(w["at_mm"], float) - [0, 0, self.table_z]
        return turn, -turn @ at

    def frame(self, name="top"):
        """Returns (BGR image, time). name is top (overhead) or wrist."""
        if name not in ("top", "wrist"):
            raise KeyError(name)
        r = getattr(self._local, "renderer", None)
        if r is None:
            r = self._local.renderer = mujoco.Renderer(self.model, RENDER_H, RENDER_W)
            self._renderers.append((threading.get_ident(), r))
        with self._lock:
            if name == "wrist":
                self._follow_hand()
            r.update_scene(self.data, camera=name)
            stamp = self.now()
            pose = (self.R, self.t) if name == "top" else self._wrist_pose()
        img = r.render()[:, :, ::-1].copy()
        if self.boards:
            r.enable_depth_rendering()
            r.update_scene(self.data, camera=name)
            depth = r.render() * 1000.0
            r.disable_depth_rendering()
            for board in self.boards:
                img = self._paste(img, depth, pose, *board)
        out = cv2.remap(img, *self._map[name], cv2.INTER_LINEAR)
        out = np.clip(out + self.noise.normal(0, 2.0, out.shape), 0, 255).astype(np.uint8)
        return out, stamp

    def close(self):
        while self._renderers:
            thread, r = self._renderers.pop()
            if sys.platform == "darwin" and thread != threading.get_ident():
                ctypes.pythonapi.Py_IncRef(ctypes.py_object(r))         # macOS crashes if a context is freed from another thread:
                continue                                                # never free it, the process ending does
            gl = r._gl_context
            try:
                r.close()
            except Exception:           # the display connection may already be closed as the interpreter exits
                pass
            if gl is not None:
                gl._context = None
        self._local = threading.local()

    # ---- simulation only ----
    def _undistort_map(self, K, dist):
        u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        p = cv2.undistortPointsIter(np.stack([u, v], -1).reshape(-1, 1, 2), K, dist, None, None, (3, 30, 1e-8)).reshape(H, W, 2)
        return ((p[..., 0] * RENDER_F + RENDER_W / 2 - 0.5).astype(np.float32),
                (p[..., 1] * RENDER_F + RENDER_H / 2 - 0.5).astype(np.float32))

    def _paste(self, img, depth, pose, tex, mm_per_px, r_bw, t_bw):
        """Paste a flat image into the picture at a given pose. r_bw, t_bw: board to world coordinates (z from the table). Parts hidden by the arm are not drawn."""
        u, v = np.meshgrid(np.arange(RENDER_W), np.arange(RENDER_H))
        rays = np.stack([(u + 0.5 - RENDER_W / 2) / RENDER_F, (v + 0.5 - RENDER_H / 2) / RENDER_F, np.ones_like(u, float)], -1)
        r = pose[0] @ r_bw
        t = pose[0] @ t_bw + pose[1]
        n = r[:, 2]
        scale = (n @ t) / np.where(np.abs(rays @ n) < 1e-9, 1e-9, rays @ n)
        local = (rays * scale[..., None] - t) @ r
        x, y = local[..., 0] / mm_per_px - 0.5, local[..., 1] / mm_per_px - 0.5
        inside = (scale > 0) & (x > 0) & (y > 0) & (x < tex.shape[1] - 1) & (y < tex.shape[0] - 1) & (scale < depth + 4.0)
        blur = cv2.GaussianBlur(tex, (0, 0), max(0.01, 0.35 * float(np.median(scale[inside])) / RENDER_F / mm_per_px)) if inside.any() else tex
        val = cv2.remap(blur, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)
        img[inside] = (val[inside, None] * 0.9).astype(np.uint8)
        return img

    def rocked(self) -> float:
        """How many degrees the front of the base has lifted."""
        return -float(np.degrees(self.data.qpos[self.model.jnt_qposadr[self.model.joint("rock").id]]))

    def body_xy_yaw(self, name="cube"):
        """An object's true pose (x, y, z of its bottom above the table, yaw), for tests and scoring only."""
        b = self.data.body(name)
        r = b.xmat.reshape(3, 3)
        half = self.model.geom(name).size[2] * 1000 if name == "cube" else 0.0
        return (b.xpos[0] * 1000, b.xpos[1] * 1000, b.xpos[2] * 1000 - half - self.table_z,
                float(np.degrees(np.arctan2(r[1, 0], r[0, 0]))))

    def set_cube(self, x, y, yaw_deg):
        j = self.model.body("cube").jntadr[0]
        a = self.model.jnt_qposadr[j]
        half = self.model.geom("cube").size[2]
        self.data.qpos[a:a + 7] = [x / 1000, y / 1000, self.table_z / 1000 + half + 0.0005,
                                   np.cos(np.radians(yaw_deg) / 2), 0, 0, np.sin(np.radians(yaw_deg) / 2)]
        self.data.qvel[self.model.jnt_dofadr[j]:self.model.jnt_dofadr[j] + 6] = 0
        mujoco.mj_forward(self.model, self.data)

    def set_plate(self, x, y):
        self.model.body("plate").pos[:2] = [x / 1000, y / 1000]
        mujoco.mj_forward(self.model, self.data)
