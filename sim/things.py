"""Random small objects on the simulated bench: unseen shapes, sizes, colours and weights, sometimes with a plate. Used to try "pick up any object and put it where told".

  python -m sim.things                 run 24 times: how many succeeded, and why the rest failed
  python -m sim.things 200 --jobs 12   run more
"""
from __future__ import annotations

import argparse
import collections
import json
import time
from multiprocessing import get_context

import cv2
import mujoco
import numpy as np

from gso101.anything import Mover, gap_between
from gso101.config import NOMINAL_CALIBRATION, ROOT, joint_limits, sim_rig, load_yaml
from gso101.kinematics import PAN_AXIS_X, Unreachable
from gso101.motion import Executor, MotionFault
from gso101.safety import SafetyError
from gso101.skills import Robot, SkillError
from gso101.table import Table
from gso101.things import centre_of, cut, hull_of, pointed
from sim.rehearse import ZERO_ERROR
from sim.rings import RingWorld
from sim.world import SimWorld

LIKE_REAL = dict(loose_base=2.7, grip_friction=0.35, grip_torque=0.35, static={"elbow_flex": (1.6, 2.2)})      # as on the real arm: base not fixed, slippery pads, grip weakening after a while, stiff elbow
KINDS = ("box", "cylinder", "prism", "lying", "bottle", "ell")
PLATE = (140.0, 95.0, 14.0)
NEAR = 20.0             # success needs the placing error below this many mm
MOVED, TIPPED = 10.0, 20.0


class Shape:
    """A random object: what it looks like (MuJoCo geoms), its footprint from above, height and weight."""

    def __init__(self, rng, name: str, kind: str | None = None):
        self.name, self.kind = name, kind or str(rng.choice(KINDS))
        u = rng.uniform
        while True:
            self.parts, self.assets = [], ""
            k = self.kind
            if k == "box":
                w, l, h = u(15, 45), u(15, 65), u(10, 58)
                self._box(w, l, 0, h)
            elif k == "cylinder":
                d, h = u(16, 46), u(12, 58)
                self._tube(d, 0, h)
            elif k == "prism":
                n, d, h = int(rng.integers(3, 9)), u(20, 48), u(12, 56)
                self._prism(n, d, h)
            elif k == "lying":                          # a lying rod: glue stick, lipstick
                d, l = u(14, 30), u(45, 85)
                self.parts.append((f'type="cylinder" size="{d / 2000:.5f} {l / 2000:.5f}" pos="0 0 {d / 2000:.5f}" euler="1.5707963 0 0"', [(x, y) for x in (-d / 2, d / 2) for y in (-l / 2, l / 2)], d))
            elif k == "bottle":                         # pill bottle: body plus cap
                d, h, c = u(22, 46), u(22, 42), u(8, 16)
                self._tube(d, 0, h)
                self._tube(d * u(0.6, 1.05), h, h + c)
            else:                                       # L shape
                a, b, t, h = u(30, 60), u(30, 60), u(12, 22), u(10, 45)
                self._box(a, t, 0, h, 0, (t - b) / 2)
                self._box(t, b, 0, h, (t - a) / 2, 0)
            self.outline = hull_of(p for part in self.parts for p in part[1])
            self.height = max(part[2] for part in self.parts)
            slim = min(np.ptp(self.outline @ [np.cos(t), np.sin(t)]) for t in np.linspace(0, np.pi, 36, endpoint=False))
            if 13 <= slim <= 50 and self.height <= 60 and self.height < 2.6 * slim:         # can be gripped, and stands stably by itself
                break
        self.mass = float(np.exp(u(np.log(8), np.log(100))))
        while True:                                     # any colour, as long as it is not like the green of the mat
            hsv = np.uint8([[[rng.integers(0, 180), rng.integers(0, 256), rng.integers(60, 256)]]])
            b, g, r = (cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0] / 255.0).tolist()
            if not (60 <= hsv[0, 0, 0] <= 105 and hsv[0, 0, 1] > 60) and max(b, g, r) > 0.3:
                break
        self.colour, self.friction = (r, g, b), float(u(0.25, 0.5))

    def _box(self, w, l, z0, z1, x=0.0, y=0.0):
        self.parts.append((f'type="box" size="{w / 2000:.5f} {l / 2000:.5f} {(z1 - z0) / 2000:.5f}" pos="{x / 1000:.5f} {y / 1000:.5f} {(z0 + z1) / 2000:.5f}"',
                           [(x + s * w / 2, y + t * l / 2) for s in (-1, 1) for t in (-1, 1)], z1))

    def _tube(self, d, z0, z1):
        a = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        self.parts.append((f'type="cylinder" size="{d / 2000:.5f} {(z1 - z0) / 2000:.5f}" pos="0 0 {(z0 + z1) / 2000:.5f}"', np.c_[np.cos(a), np.sin(a)] * d / 2, z1))

    def _prism(self, n, d, h):
        a = np.arange(n) * 2 * np.pi / n
        p = np.c_[np.cos(a), np.sin(a)] * d / 2
        self.assets += f'<mesh name="{self.name}" vertex="' + " ".join(f"{x / 1000:.5f} {y / 1000:.5f} {z / 1000:.5f}" for x, y in p for z in (0, h)) + '"/>'
        self.parts.append((f'type="mesh" mesh="{self.name}"', p, h))

    def body(self, xy, yaw: float, table_z: float) -> str:
        look = f'rgba="{self.colour[0]:.2f} {self.colour[1]:.2f} {self.colour[2]:.2f} 1" contype="1" conaffinity="7" condim="{6 if self.kind == 'lying' else 4}" friction="{self.friction:.2f} 0.003 {0.0008 if self.kind == 'lying' else 0.0001}" solref="0.004 1" solimp="0.95 0.99 0.001"'
        geoms = "".join(f'<geom {g} mass="{self.mass / 1000 / len(self.parts):.5f}" {look}/>' for g, _, _ in self.parts)
        return f'<body name="{self.name}" pos="{xy[0] / 1000:.5f} {xy[1] / 1000:.5f} {(table_z + 0.3) / 1000:.5f}" euler="0 0 {np.radians(yaw):.5f}"><freejoint/>{geoms}</body>'

    def at(self, xy, yaw: float) -> np.ndarray:
        """Its footprint from above when placed at xy turned yaw degrees."""
        t = np.radians(yaw)
        return self.outline @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) + xy


class ThingWorld(SimWorld):
    _short_pads = RingWorld._short_pads

    def __init__(self, shapes, spots, plate=None, desk=0.45, table_z=-2.4, **kw):
        """spots are (x, y, heading) of each object. plate is the plate centre; without one it goes out of reach. desk is the friction between objects and mat."""
        self.shapes = shapes
        super().__init__(cube=(560, -250, 0), plate=plate or (560, 250), plate_shape=PLATE, table_z=table_z,
                         bodies="".join(s.body(p[:2], p[2], table_z) for s, p in zip(shapes, spots)), assets="<asset>" + "".join(s.assets for s in shapes) + "</asset>", **kw)
        m = self.model
        m.opt.impratio, m.opt.noslip_iterations = 200, 20               # see sim/slots.py: with default settings friction "creeps"
        m.geom("table").friction[:] = [desk, 0.003, 0.0001]
        self._short_pads()

    def where(self, name: str) -> tuple[np.ndarray, float]:
        """(centre position on the table in mm, degrees crooked)."""
        b, s = self.data.body(name), next(s for s in self.shapes if s.name == name)
        r = b.xmat.reshape(3, 3)
        if s.kind == "lying":                           # rolling does not count as crooked, only one end lifting does
            return b.xipos[:2] * 1000, float(np.degrees(np.arcsin(np.clip(abs(r[2, 1]), 0, 1))))
        return b.xpos[:2] * 1000 + r[:2, :2] @ centre_of(s.outline), float(np.degrees(np.arccos(np.clip(r[2, 2], -1, 1))))


def _place(rng, footprint, taken, hidden, near=(145, 262), wide=44.0, gap=14.0, tries=400):
    """Find a spot for one object: in reach, not touching others, not under the folded arm. footprint(xy) returns the area it covers."""
    for _ in range(tries):
        r, b = rng.uniform(*near), np.radians(rng.uniform(-wide, wide))
        xy = np.array([PAN_AXIS_X + r * np.cos(b), r * np.sin(b)])
        shape = footprint(xy)
        if min([gap_between(shape, o) for o in taken] + [99.0]) >= gap and all(cv2.pointPolygonTest(hidden, (float(x), float(y)), True) < -12 for x, y in shape):
            return xy
    return None


def scene(seed: int, count: int | None = None):
    """A random table: returns (world, robot, shapes, plate, job). job is {name, how, at}, at in table coordinates."""
    rng, rig = np.random.default_rng(seed), sim_rig()
    hidden = np.array(rig["arm_shadow_mm"], np.float32)
    while True:
        shapes = [Shape(rng, f"thing{i}") for i in range(count or int(rng.integers(3, 5)))]
        taken, spots, plate = [], [], None
        if rng.random() < 0.4:
            circle = lambda xy: np.array([xy + PLATE[0] / 2 * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)])
            plate = _place(rng, circle, taken, hidden, near=(205, 240), wide=34)
            if plate is None:
                continue
            taken.append(circle(plate))
        for s in shapes:
            yaw = float(rng.uniform(0, 360))
            xy = _place(rng, lambda p: s.at(p, yaw), taken, hidden)
            if xy is None:
                break
            taken.append(s.at(xy, yaw))
            spots.append((*xy, yaw))
        if len(spots) < len(shapes):
            continue
        who, how, at = shapes[0], "table", None
        free = taken[:len(taken) - len(shapes)] + taken[len(taken) - len(shapes) + 1:]          # the object to be taken leaves, so its spot is free
        if plate is not None and rng.random() < 0.7:
            how, at = "into", plate + rng.uniform(-8, 8, 2)
        else:
            at = _place(rng, lambda p: who.at(p, spots[0][2]), free, hidden, gap=16.0)
        if at is None:
            continue
        break
    offset = np.array(ZERO_ERROR) + rng.normal(0, 0.15, 5)
    world = ThingWorld(shapes, spots, plate=None if plate is None else tuple(plate), desk=float(rng.uniform(0.35, 0.7)), offset_deg=offset, seed=seed, **LIKE_REAL)
    arm = Executor(world, rig, joint_limits(NOMINAL_CALIBRATION, rig["arm"]["drive_margin_deg"]))
    table = Table.load(ROOT / "tests" / "data" / "sim_table.json")
    way = rng.uniform(0, 2 * np.pi)
    table.camera.correction[:, 2] += 1.5 * np.array([np.cos(way), np.sin(way)])                # photo and hand never line up that accurately anyway
    return world, Robot(arm, rig, joint_limits(NOMINAL_CALIBRATION, rig["arm"]["plan_margin_deg"]), table), shapes, plate, {"name": who.name, "how": how, "at": at}


def once(seed: int) -> dict:
    """Run one table once. The pointing step uses a stand-in that knows the answer, as accurate as the model (a dozen pixels off on what to take, four or five on where to put)."""
    rng = np.random.default_rng(seed + 5_000_000)
    world, robot, shapes, plate, job = scene(seed)
    out, said = {"seed": seed, "how": job["how"], "kind": shapes[0].kind, "size": [round(float(v)) for v in (*np.ptp(shapes[0].outline, 0), shapes[0].height)], "grams": round(shapes[0].mass), "ok": False, "why": ""}, []
    before = {s.name: world.where(s.name)[0] for s in shapes}
    hand, start = Mover(robot, load_yaml("config/tasks/anything.yaml"), said.append), world.now()
    try:
        robot.start()
        goal, stood = None, None
        for again in range(3):
            photo, things = hand.survey(both=True)
            if goal is None:                                        # where to put it: point once on the picture, four or five pixels off
                goal = np.asarray(robot.cam.to_robot(robot.cam.to_table(photo.cam.project([[*job["at"], 0.0]]) + rng.normal(0, 4, (1, 2)), 0.0)[0]))
            here, _ = world.where(job["name"])
            pixel = photo.cam.project([[*here, shapes[0].height]])[0] + rng.normal(0, 8, 2)
            thing = pointed(things, pixel)
            if thing is None:
                raise SkillError("unseen", "nothing where it pointed")
            body = world.data.body(job["name"]).xmat.reshape(3, 3)          # like the model, the stand-in gives a box too
            foot = shapes[0].at(here, float(np.degrees(np.arctan2(body[1, 0], body[0, 0])))) if shapes[0].kind != "lying" else here + (shapes[0].outline @ np.array([[body[1, 1], -body[0, 1]], [body[0, 1], body[1, 1]]]))
            seen = photo.cam.project(np.vstack([np.c_[foot, np.full(len(foot), z)] for z in (0.0, shapes[0].height)]))
            thing, rest = cut(thing, (*(seen.min(0) + rng.normal(0, 3, 2)), *(seen.max(0) + rng.normal(0, 3, 2))))
            hand.things = things = [t for t in things if not (t.mask & thing.mask).any()] + [thing] + ([rest] if rest is not None else [])
            if stood is not None:                                   # look again after putting down: fine if close, move once more if far off
                thing.height = stood
                if np.hypot(*(thing.xy - goal)) < 12 or job["how"] != "table":
                    break
                said.append(f"  placed {np.hypot(*(thing.xy - goal)):.0f} mm off; moving it once more")
            try:
                hand.take(thing, "it")
            except SkillError as exc:
                if again == 2 or exc.code in ("too_wide", "out_of_reach"):
                    raise
                said.append(f"  did not pick it up: {exc}; taking another photo and retrying")
                continue
            others = [t.foot() for t in things if t is not thing]
            spot = goal if job["how"] != "table" else hand.free_spot(thing.foot(), goal, others)
            if spot is None:
                raise SkillError("no_room", "the spot to put it on is right next to something else")
            hand.put(spot, job["how"])
            stood = thing.height
        hand.aside()
        robot.arm.idle(0.5)
    except (SkillError, SafetyError, Unreachable, MotionFault) as exc:
        out["why"] = f"{type(exc).__name__}: {exc}"
    here, tilt = world.where(job["name"])
    moved = {s.name: float(np.hypot(*(world.where(s.name)[0] - before[s.name]))) for s in shapes[1:]}
    lean = {s.name: world.where(s.name)[1] for s in shapes[1:]}
    out.update(off_mm=round(float(np.hypot(*(here - job["at"]))), 1), tilt=round(tilt), seconds=round(world.now() - start), bumped=[n for n in moved if moved[n] > MOVED or lean[n] > TIPPED], log=hand.log, said=said)
    if not out["why"]:
        out["why"] = "" if out["off_mm"] <= NEAR and not out["bumped"] and tilt < TIPPED else "bumped something else" if out["bumped"] else "fell over" if tilt >= TIPPED else "placed off target"
    out["ok"] = not out["why"]
    world.close()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("times", type=int, nargs="?", default=24)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--save", default="")
    a = p.parse_args()
    start, rows = time.time(), []
    with get_context("fork").Pool(a.jobs, maxtasksperchild=3) as pool:
        for r in pool.imap_unordered(once, range(a.seed, a.seed + a.times)):
            rows.append(r)
    good = sum(r["ok"] for r in rows)
    print(f"{len(rows)} runs, {good} succeeded ({100 * good / len(rows):.0f}%), {np.median([r['seconds'] for r in rows]):.0f} s each, median placing error {np.median([r['off_mm'] for r in rows if r['ok']] or [0]):.1f} mm, took {time.time() - start:.0f} s")
    for key in ("kind", "how"):
        print("  " + ", ".join(f"{k} {sum(r['ok'] for r in rows if r[key] == k)}/{sum(r[key] == k for r in rows)}" for k in sorted({r[key] for r in rows})))
    print("  failures: " + str(dict(collections.Counter(r["why"][:40] for r in rows if not r["ok"]))))
    for r in sorted((r for r in rows if not r["ok"]), key=lambda r: r["seed"])[:20]:
        print("   ", r["seed"], r["kind"], r["size"], f"{r['grams']} g", r["how"], r["why"], f"off {r['off_mm']} tilt {r['tilt']}", "bumped " + str(r["bumped"]) if r["bumped"] else "", "|", " / ".join(s.strip() for s in r["said"])[:200])
    if a.save:
        with open(a.save, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
