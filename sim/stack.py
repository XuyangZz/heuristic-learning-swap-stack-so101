"""Stacks the rings over and over in simulation and counts the success rate. Sizes come from config/tasks/ring_stack.yaml.

  python -m sim.stack                  24 random layouts, putting both rings on each time
  python -m sim.stack --drift 0 3 5    compare what happens when positions are off by a few mm (base bumped after calibration)
"""
from __future__ import annotations

import argparse
import copy
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

from gso101.config import NOMINAL_CALIBRATION, ROOT, joint_limits, sim_rig, load_yaml
from gso101.kinematics import PAN_AXIS_X, Unreachable
from gso101.motion import Executor, MotionFault
from gso101.rings import Parts, PartsView
from gso101.safety import SafetyError
from gso101.skills import Robot, SkillError
from gso101.stack import Stacker
from gso101.table import Table
from sim.rehearse import ZERO_ERROR
from sim.rings import RingWorld

GAP = 65.0              # centres of two things at least this far apart, mm


def layout(rng, hand: Stacker, side: int = 0) -> dict[str, np.ndarray]:
    """Lay the three things out at random. Redraw spots that are out of reach, hidden by the folded arm or too close. side 1 keeps the post to the left of straight ahead, -1 to the right."""
    hidden = np.array(hand.robot.rig["arm_shadow_mm"], np.float32)
    while True:
        spots = {}
        for name, (near, far) in (("peg", (145, 230)), ("flat", (130, 260)), ("tall", (130, 245))):
            r, b = rng.uniform(near, far), np.radians(rng.uniform(-48, 48))
            b = side * abs(b) if side and name == "peg" else b
            spots[name] = np.array([PAN_AXIS_X + r * np.cos(b), r * np.sin(b)])
        p = list(spots.values())
        if min(np.hypot(*(p[i] - p[j])) for i in range(3) for j in range(i)) < GAP or any(cv2.pointPolygonTest(hidden, (float(x), float(y)), True) > -30 for x, y in p):
            continue
        if any(hand._in_the_way(PartsView(spots["peg"] + d, (), {n: spots[n] + d for n in hand.parts.order})) for d in ([0, 0], [-5, 0], [0, 5], [0, -5])):       # keep a few mm of margin
            continue
        try:
            for i, name in enumerate(hand.parts.order):
                hand.plan(PartsView(spots["peg"], hand.parts.order[:i], {n: spots[n] for n in hand.parts.order[i:]}), name)
        except SkillError:
            continue
        return spots


def scatter(world, hand: Stacker, rng=None) -> dict:
    """Lay out at random again. Move the arm aside first so that nothing appears under the fingers. Returns the positions (robot coordinates)."""
    hand.view = None
    hand.aside()
    spots = layout(rng or np.random.default_rng(), hand)
    world.lay(**{n: tuple(hand.robot.cam.from_robot(p)) for n, p in spots.items()})
    return spots


def bench(task, parts=None, drift=0.0, seed=0, world_type=RingWorld, far_mm=0.0, **kw):
    """Returns (world, robot) with all three things placed far away first. The arm has zero errors and uses a calibration result computed beforehand.

    drift is how many mm everything shifted after calibration (random direction, with a little rotation). far_mm: how far out the hand may lean, see workspace.far_mm.
    """
    rig = sim_rig()
    rig["workspace"]["far_mm"] = far_mm
    away = dict(peg=(560.0, 0.0), rings={"flat": (560.0, 80.0), "tall": (560.0, -80.0)})
    world = world_type(parts=parts or Parts.from_task(task), offset_deg=ZERO_ERROR, seed=seed, **{**away, **kw})
    arm = Executor(world, rig, joint_limits(NOMINAL_CALIBRATION, rig["arm"]["drive_margin_deg"]))
    table = Table.load(ROOT / "tests" / "data" / "sim_table.json")
    if drift:
        rng = np.random.default_rng(seed + 10_000)
        way, turn, c = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(-0.2, 0.2) * drift), table.camera.correction
        spin, about = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]), np.array([220.0, 0.0])
        c[:, 2] = spin @ (c[:, 2] - about) + about + drift * np.array([np.cos(way), np.sin(way)])
        c[:, :2] = spin @ c[:, :2]
    return world, Robot(arm, rig, joint_limits(NOMINAL_CALIBRATION, rig["arm"]["plan_margin_deg"]), table)


def trial(seed, drift=0.0, task=None, real=None, say=lambda *_: None) -> dict:
    """Random layout; put both rings on. Friction and weight were never measured and are drawn at random. real are the true sizes of the objects, to try what happens when the config was measured wrong."""
    rng = np.random.default_rng(seed)
    task = copy.deepcopy(task or load_yaml("config/tasks/ring_stack.yaml"))
    world, robot = bench(task, real, drift, seed, friction=rng.uniform(0.2, 0.4), desk=rng.uniform(0.3, 0.6), density=rng.uniform(450, 800), grip_friction=rng.uniform(0.35, 0.6))
    hand = Stacker(robot, task, say)
    spots = layout(rng, hand)
    world.lay(**{n: tuple(cam) for n, cam in ((n, robot.cam.from_robot(p)) for n, p in spots.items())})
    r = {"seed": seed, "spots": {n: np.round(p).tolist() for n, p in spots.items()}, "tries": [], "why": "", "log": []}
    try:
        robot.start()
        for name in hand.parts.order:
            scene, view = hand.look()
            if view is None or view.note:
                raise SkillError("unclear", "; ".join([*scene.notes, view.note if view else ""]))
            done = hand.stack(view, name)
            r["tries"].append(done["tries"])
            r["log"] += done["log"]
        _, view = hand.look()
        r["seen"] = list(view.on)
    except (SkillError, SafetyError, Unreachable, MotionFault) as exc:
        r["why"] = f"{type(exc).__name__}: {exc}"
    r.update(on=world.stacked(), ok=world.stacked() == list(hand.parts.order), claimed=len(r["tries"]), seconds=round(world.now()), held=robot.holding is not None)
    world.close()
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=int, default=24)
    p.add_argument("--drift", type=float, nargs="*", default=[2.0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) * 3 // 4))
    a = p.parse_args()
    start, results = time.time(), []
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = {pool.submit(trial, a.seed + i, d): d for d in a.drift for i in range(a.runs)}
        for f in as_completed(jobs):
            results.append((jobs[f], f.result()))
    for d in a.drift:
        r = sorted((x for k, x in results if k == d), key=lambda x: x["seed"])
        ok, tries = [x for x in r if x["ok"]], [t for x in r for t in x["tries"]]
        wrong = [x for x in r if x["claimed"] > len(x["on"])]
        print(f"positions off by {d} mm: both rings on {len(ok)}/{len(r)} | on at the first try {sum(t == 1 for t in tries)}/{len(tries)} | {np.median([x['seconds'] for x in ok] or [0]):.0f} s each, slowest {max([x['seconds'] for x in ok] or [0])} s | false successes {len(wrong)}")
        for x in r:
            if not x["ok"]:
                print(f"    layout {x['seed']} {x['spots']}: {x['why'] or 'no error; the photo saw ' + str(x.get('seen'))}; actually on {x['on']}{', one still held' if x['held'] else ''} {x['log']}")
    print(f"took {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
