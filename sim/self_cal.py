"""The arm calibrates the overhead camera by itself, over and over: every time another camera, another lens, another place,
other joint errors. Then somebody knocks the camera and it has to find it again.

  python -m sim.self_cal 10                 ten rigs, with real motion (about a minute each)
  python -m sim.self_cal 40 --still         without motion: the arm is put into each pose, only the computing is tried
"""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import get_context

import cv2
import numpy as np

from gso101 import self_cal
from gso101.config import NOMINAL_CALIBRATION, joint_limits, sim_rig  # import gso101 first; it sets MUJOCO_GL
import mujoco                          # noqa: E402

from gso101.kinematics import PAN_AXIS_X, Kinematics, Unreachable, grasp_point
from gso101.motion import Executor
from gso101.outline import ANY_ANGLE, GRID, TIP, Shots, moved
from gso101.safety import SafetyError
from gso101.skills import SkillError
from gso101.table import Table
from sim.world import SimWorld, look_down

# the wrist camera and its holder on the gripper (mm): in the pictures, but not in the arm model the program goes by
HOLDER = (([(-6, 20, -30), (12, 20, -30), (12, 60, -20), (-6, 60, -20), (-6, 20, -5), (12, 60, 5)], (225, 228, 230)),
          ([(-10, 58, -35), (28, 58, -35), (28, 80, -35), (-10, 80, -35), (-10, 58, 0), (28, 80, 0)], (35, 35, 38)),
          ([(-7, 80, -32), (25, 80, -32), (25, 80, -3), (-7, 80, -3)], (238, 240, 242)))


def limits(rig):
    return joint_limits(NOMINAL_CALIBRATION, rig["arm"]["plan_margin_deg"])


def rig_world(seed: int, **kw) -> tuple[SimWorld, np.ndarray]:
    """Somebody else's rig: webcam and lens of any usual kind, mounted roughly as the README says, the arm at any side of
    the picture. Returns (world, zero errors of the joints)."""
    rng, kin, rest = np.random.default_rng(seed), Kinematics(ANY_ANGLE), sim_rig()["arm"]["rest_deg"]
    while True:
        f = 1280 * rng.uniform(0.50, 0.80)
        height = np.clip(1.02 * f, 480, 760) * rng.uniform(0.92, 1.08)         # so that most of the reach is in the picture
        cam = (300 + rng.uniform(-50, 50), rng.uniform(-60, 60), height, *rng.uniform(-8, 8, 2), rng.choice([0, 90, -90, 180]) + rng.uniform(-15, 15))
        kin.zero = zero = np.r_[rng.normal(0, 1.5), np.clip(rng.normal(0, 2.5, 4), -5, 5)]
        if kin.point(rest, TIP)[2] > 5 and in_view(*look_down(*cam), f):       # folded, the fingertip is above the desk; and the camera sees where things are handled
            break
    a, b = rng.uniform(0, 2 * np.pi, 2)
    world = SimWorld(cube=(240 + 60 * np.cos(a), 110 + 40 * np.sin(a), np.degrees(b)), plate=(235, -120), table_z=rng.uniform(-4, 1), offset_deg=zero, cam=cam, f=f, aspect=rng.uniform(0.992, 1.012),
                     centre=(640 + rng.uniform(-40, 40), 360 + rng.uniform(-30, 30)), dist=(rng.uniform(-0.12, 0.16), rng.uniform(-0.12, 0.06), 0, 0), seed=seed, **kw)
    with_holder(world)
    return world, zero


def with_holder(world: SimWorld) -> None:
    """Put the wrist camera and its holder into the overhead pictures. Seen from above they can cover the fingers, as on the real arm."""
    frame = world.frame

    def covered(name="top"):
        image, stamp = frame(name)
        if name == "top":
            hand = world.data.body("gripper")
            for points, colour in HOLDER:
                at = hand.xpos * 1000 + np.array(points, float) @ hand.xmat.reshape(3, 3).T - [0, 0, world.table_z]
                px = cv2.projectPoints(at, cv2.Rodrigues(world.R)[0], world.t, world.K, world.dist)[0].reshape(-1, 2)
                cv2.fillConvexPoly(image, cv2.convexHull(px.astype(np.float32)).astype(np.int32), colour)
        return image, stamp

    world.frame = covered


def in_view(R, t, f: float) -> bool:
    """Whether a camera sees the places the arm works at."""
    at = np.array([(PAN_AXIS_X + r * np.cos(np.radians(b)), r * np.sin(np.radians(b)), 0.0) for r, b in GRID]) @ R.T + t
    px = at[:, :2] / at[:, 2:] * f
    return bool((np.abs(px[:, 0]) < 600).all() and (np.abs(px[:, 1]) < 330).all())


def stand(world: SimWorld, zero, play: float = 0.35, seed: int = 0) -> Shots:
    """Pictures of the folded arm and of every pose, without moving there. play: a joint reading is off by up to this many
    degrees each time, as gears and links give a little."""
    rig, rng = sim_rig(), np.random.default_rng(seed)
    kin = Kinematics(limits(rig), rig["arm"]["roll_range_deg"])
    local, images = grasp_point(self_cal.OPEN_MM), []
    joints, grips = [np.array(rig["arm"]["rest_deg"], float)], [world._to_model(rig["arm"]["rest_gripper_pct"])]
    for radius, bearing, height, lean, turn in self_cal.POSES:
        b = np.radians(bearing)
        joints.append(kin.solve((PAN_AXIS_X + radius * np.cos(b), radius * np.sin(b), height), local, bearing + turn, seed_deg=(-bearing, -20, 40, 50, turn), lean_deg=lean, max_tilt_deg=6.0))
        grips.append(-20.0)
    for q, grip in zip(joints, grips):
        world.data.qpos[world._adr] = np.radians(np.r_[q + zero + rng.uniform(-play, play, 5), grip + rng.uniform(-2, 2)])
        mujoco.mj_forward(world.model, world.data)
        images.append(world.frame()[0])
    return Shots(images, np.round(np.array(joints) / 0.0879) * 0.0879, grips)


def touched(world: SimWorld, zero, spots, seed: int = 0) -> list:
    """Joint readings with the fingertip on the desk at these spots, about as exact as the real touches."""
    rng, kin = np.random.default_rng(seed), Kinematics(ANY_ANGLE, zero_deg=zero)
    return [kin.solve((PAN_AXIS_X + r * np.cos(np.radians(b)), r * np.sin(np.radians(b)), world.table_z + rng.normal(0, 0.6)), TIP, b, max_tilt_deg=10.0) + rng.normal(0, 0.15, 5) for r, b in spots]


def landing(world: SimWorld, zero, table: Table) -> np.ndarray:
    """Something lies on the desk, the calibration sends the fingers to where it is seen. How far off do they really end
    up? One row (mm sideways, mm in height) for each place of outline.GRID."""
    kin, mine, out = Kinematics(ANY_ANGLE, zero_deg=zero), Kinematics(ANY_ANGLE, zero_deg=table.zero), []
    local = grasp_point(30.0)
    for r, bearing in GRID:
        xy = np.array([PAN_AXIS_X + r * np.cos(np.radians(bearing)), r * np.sin(np.radians(bearing))])
        px = cv2.projectPoints(np.array([[*xy, 0.0]]), cv2.Rodrigues(world.R)[0], world.t, world.K, world.dist)[0].reshape(-1, 2)
        there = table.camera.to_robot(table.camera.to_table(px)[0])
        desk = float(np.dot(table.surface, [1.0, *there]))
        try:
            q = mine.solve((*there, desk + 12.0), local, bearing, max_tilt_deg=15.0)
        except Unreachable:
            out.append((99.0, 99.0))
            continue
        tip = kin.point(q, local)
        out.append((np.hypot(*(tip[:2] - xy)), tip[2] - world.table_z - 12.0))
    return np.array(out)


def knock(world: SimWorld, dx, dy, dz=0.0, turn=0.0) -> None:
    """Somebody bumps the overhead camera: moved by so many mm, turned by so many degrees about its own axis."""
    centre = -world.R.T @ world.t + [dx, dy, dz]
    world.R = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(turn)]))[0] @ world.R
    world.t = -world.R @ centre
    world._aim("top", centre / 1000 + [0, 0, world.table_z / 1000], world.R)
    mujoco.mj_forward(world.model, world.data)


def one(seed: int, still: bool) -> dict:
    """One rig: calibrate everything, knock the camera, find it again."""
    began, rng = time.time(), np.random.default_rng(10_000 + seed)
    world, zero = rig_world(seed, loose_base=0.0 if still else 2.7)
    quiet = lambda *_: None
    rig = sim_rig()
    out = {"seed": seed, "all": None, "camera": None, "why": "", "seconds": 0.0}
    try:
        if still:
            shots = stand(world, zero, seed=seed)
            first = self_cal.work_out(shots, [], None, quiet)
            full = self_cal.work_out(shots, touched(world, zero, self_cal.free_spots(shots, first.fit.guess), seed), None, quiet, first.fit) if not first.problem else first
        else:
            arm = Executor(world, rig, joint_limits(NOMINAL_CALIBRATION, rig["arm"]["drive_margin_deg"]))
            full = self_cal.calibrate(arm, rig, limits(rig), None, quiet)
        out.update(all=landing(world, zero, full.table), why=full.problem, seconds=world.now())
        if not full.problem:
            before = world.R.copy(), world.t.copy()
            while True:                         # it still sees where the arm works, else nobody could go on
                world.R, world.t = before
                knock(world, *rng.uniform(-60, 60, 2), rng.uniform(-20, 20), rng.uniform(-8, 8))
                if in_view(world.R, world.t, world.K[0, 0]):
                    break
            if not still:                       # does one photo of the folded arm tell?
                m = arm.state()["measured"]
                out["noticed"] = moved(world.frame()[0], m[:5], world._to_model(m[5]), full.table)["moved"]
            again = self_cal.work_out(stand(world, zero, seed=seed + 1), [], full.table, quiet) if still else self_cal.calibrate(arm, rig, limits(rig), full.table, quiet)
            out.update(camera=landing(world, zero, again.table), why=again.problem)
    except (SkillError, SafetyError) as exc:
        out["why"] = str(exc)
    world.close()
    out["wall"] = time.time() - began
    return out


def _one(job) -> dict:
    return one(*job)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("rigs", type=int, nargs="?", default=10)
    p.add_argument("--first", type=int, default=0, help="number of the first rig")
    p.add_argument("--still", action="store_true", help="put the arm into each pose instead of moving it there")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 4))
    a = p.parse_args()
    show = lambda e: "-" if e is None else f"{e[:, 0].mean():.1f} ({e[:, 0].max():.1f}), height {np.abs(e[:, 1]).max():.1f}"
    rows = []
    with get_context("spawn").Pool(a.workers, maxtasksperchild=3) as pool:            # a process keeps the drawing memory of every world it made
        for r in pool.imap_unordered(_one, [(s, a.still) for s in range(a.first, a.first + a.rigs)]):
            rows.append(r)
            noticed = "" if "noticed" not in r else ", knock noticed" if r["noticed"] else ", KNOCK NOT NOTICED"
            print(f"rig {r['seed']}: fingers off by {show(r['all'])} mm; after a knock {show(r['camera'])} mm{noticed}{'; ' + r['why'] if r['why'] else ''} [{r['wall']:.0f} s]", flush=True)
    for key, name in (("all", "everything"), ("camera", "camera only, after a knock")):
        e = [r[key] for r in rows if r[key] is not None and not r["why"]]
        if e:
            print(f"{name}: {len(e)} of {len(rows)} rigs; fingers off by {np.mean([x[:, 0].mean() for x in e]):.1f} mm on average, worst rig {max(x[:, 0].mean() for x in e):.1f}, worst place {max(x[:, 0].max() for x in e):.1f}; height at most {max(np.abs(x[:, 1]).max() for x in e):.1f}")


if __name__ == "__main__":
    main()
