"""Things put anywhere the arm reaches and the camera sees them whole, with the hand allowed to lean out (workspace.far_mm):
one normal run of task 2 or 3 per layout, and how many succeed.

  python -m sim.anywhere slot_swap                    24 layouts: the slot box anywhere, turned by any angle
  python -m sim.anywhere ring_stack --runs 12         the post and both rings anywhere
  python -m sim.anywhere slot_swap --photo-off 2.5    with the photo 2.5 mm off; calibrating the far part leaves 1 to 3
  python -m sim.anywhere slot_swap --arm real         with an arm like the real one: right near, but leaning far out 6 to 9 mm short. Its far part is calibrated first, as on site
                                                      (--arm real-unseen: as calibrated until 2026-12-31, without looking where the hand is)
"""
from __future__ import annotations

import argparse
import copy
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

from gso101 import far_cal, reach
from gso101.config import NOMINAL_CALIBRATION, joint_limits, load_yaml
from gso101.rings import PartsView
from gso101.skills import Robot
from gso101.slots import SIDES, Slots, at, other, polar
from gso101.stack import Stacker
from gso101.stack_task import LocalStackBrain, StackRunner
from gso101.swap_task import LocalSwapBrain, SwapRunner
from sim import stack, swap
from sim.world import AS_THE_REAL_ONE, calibrated_near

FAR = 420.0             # workspace.far_mm
STEPS = 14              # as run.py
APART = 70.0            # middles of two things of task 3 at least this far from each other, mm


def anywhere(rng, robot, near: float = reach.NEAREST, far: float = FAR - 10.0) -> np.ndarray:
    """A random place within the arm's reach, evenly over the area, 90 degrees to both sides (arm coordinates)."""
    return np.array(at(np.sqrt(rng.uniform(near**2, far**2)), rng.uniform(-reach.SIDES, reach.SIDES)))


def free(robot, xy, half: float, high: float) -> bool:
    """Whether a thing this big may stand there: seen whole, not hidden by the folded arm, not where the hand rises."""
    hidden = cv2.pointPolygonTest(np.array(robot.rig["arm_shadow_mm"], np.float32), (float(xy[0]), float(xy[1])), True)
    ahead = xy[0] < reach.FOLDED[0] + half and abs(xy[1]) < reach.FOLDED[1] + half
    return reach.seen_whole(robot.cam, xy, half, high) and hidden < -half - 4.0 and not ahead


def box_anywhere(rng, robot, geo: Slots) -> tuple[float, float, float, str]:
    """(x, y, heading, which slot the bar is in)."""
    half = float(np.hypot(*geo.box[:2])) / 2
    while not free(robot, xy := anywhere(rng, robot), half, geo.box[2] + geo.proud):
        pass
    return float(xy[0]), float(xy[1]), float(polar(xy)[1] + rng.uniform(-90, 90)), str(rng.choice(SIDES))


def parts_anywhere(rng, robot, hand: Stacker) -> dict[str, np.ndarray]:
    """Where the post and both rings stand."""
    parts = hand.parts
    while True:
        spots = {n: anywhere(rng, robot) for n in ("peg", *parts.order)}
        p = list(spots.values())
        if min(np.hypot(*(p[i] - p[j])) for i in range(3) for j in range(i)) < APART:
            continue
        if not all(free(robot, q, 20.0, parts.top if n == "peg" else 40.0) for n, q in spots.items()):
            continue
        if any(hand._in_the_way(PartsView(spots["peg"] + d, (), {n: spots[n] + d for n in parts.order})) for d in ([0, 0], [-6, 0], [0, 6], [0, -6])):
            continue
        return spots


def photo_off(robot, rng, mm: float) -> None:
    """Shift where the photo puts everything, in a random direction."""
    way = rng.uniform(0, 2 * np.pi)
    robot.table.camera.correction[:, 2] += mm * np.array([np.cos(way), np.sin(way)])


ARMS = {"exact": {}, "real": {"links_mm": AS_THE_REAL_ONE}, "real-unseen": {"links_mm": AS_THE_REAL_ONE}}


def calibrated(robot, arm: str):
    """The robot after calibrating as on site: near the arm with the hand upright, then far out (without the cube, which corrects little)."""
    if arm == "exact":
        return robot
    table, quiet = robot.table, lambda *_: None
    zero, desk = calibrated_near(ARMS[arm]["links_mm"])
    table.zero, table.surface[0] = [a + b for a, b in zip(table.zero, zero)], table.surface[0] + desk
    again = lambda: Robot(robot.arm, robot.rig, joint_limits(NOMINAL_CALIBRATION, robot.rig["arm"]["plan_margin_deg"]), table)
    robot = again()
    robot.start()
    if arm == "real":
        far_cal.use_hands(table, far_cal.collect_hands(robot, say=quiet))
    table.far_surface = far_cal.fit_height(far_cal.collect_touches(robot, say=quiet))[0]
    robot.rest()
    return again()


def _finish(run, world, said: list, ok, **more) -> dict:
    start, was = world.now(), time.time()
    try:
        status = run.run(STEPS)
    except Exception as exc:                    # counts as a failure, with its reason
        status = f"{type(exc).__name__}: {exc}"
    done = bool(ok())
    out = {"ok": done and status == "done", "claimed": status == "done", "really": done, "status": status, "seconds": round(world.now() - start), "computing": round(time.time() - was, 1), "log": [s.strip() for s in said], **more}
    world.close()
    return out


def swap_trial(seed: int, off_mm: float = 0.0, place=None, task: dict | None = None, arm: str = "exact") -> dict:
    """The box at place (x, y, heading, slot), or anywhere; swapped once the way run.py does it."""
    rng = np.random.default_rng(seed)
    task = copy.deepcopy(task or load_yaml("config/tasks/slot_swap.yaml"))
    task["wrist_sides"] = [1, -1]               # whoever lets the hand lean out has checked the cable
    world, robot = swap.bench(task, seed=seed, far_mm=FAR, box_g=rng.uniform(20, 50), desk=rng.uniform(0.25, 0.6), **ARMS[arm], **({} if arm == "exact" else {"box": (620.0, 0.0, 0.0)}))
    robot = calibrated(robot, arm)
    x, y, yaw, bar = place or box_anywhere(rng, robot, Slots.from_task(task))
    world.set_box(x, y, yaw, bar)
    photo_off(robot, rng, off_mm)
    said, (r, b) = [], polar((x, y))
    run = SwapRunner(robot, LocalSwapBrain(), task, say=said.append)
    return _finish(run, world, said, lambda: world.seated_in() == other(bar), seed=seed, r=round(r), b=round(b), what=f"box {r / 10:.0f} cm out, bearing {b:+.0f}, turned {(yaw - b + 90) % 180 - 90:+.0f}, bar {bar}") | {"moves": run.drags}


def stack_trial(seed: int, off_mm: float = 0.0, places=None, task: dict | None = None, arm: str = "exact") -> dict:
    """The post and both rings at places {"peg", "flat", "tall": (x, y)}, or anywhere; stacked once the way run.py does it."""
    rng = np.random.default_rng(seed)
    task = copy.deepcopy(task or load_yaml("config/tasks/ring_stack.yaml"))
    world, robot = stack.bench(task, drift=off_mm, seed=seed, far_mm=FAR, friction=rng.uniform(0.2, 0.4), desk=rng.uniform(0.3, 0.6), density=rng.uniform(450, 800), grip_friction=rng.uniform(0.35, 0.6), **ARMS[arm])
    robot = calibrated(robot, arm)
    hand = Stacker(robot, task)
    spots = {n: np.asarray(p, float) for n, p in places.items()} if places else parts_anywhere(rng, robot, hand)
    world.lay(**{n: tuple(robot.cam.from_robot(p)) for n, p in spots.items()})
    said, far = [], {n: polar(p) for n, p in spots.items()}
    run = StackRunner(robot, LocalStackBrain(), task, say=said.append)
    most = max(far.values())
    return _finish(run, world, said, lambda: world.stacked() == list(hand.parts.order), seed=seed, r=round(most[0]), b=round(max((v[1] for v in far.values()), key=abs)),
                   what=", ".join(f"{'post' if n == 'peg' else n + ' ring'} {r / 10:.0f} cm at {b:+.0f}" for n, (r, b) in far.items())) | {"moves": run.fetches}


TRIALS = {"slot_swap": swap_trial, "ring_stack": stack_trial}


def _job(a) -> dict:
    return TRIALS[a[0]](*a[1:3], arm=a[3])


def share(rows: list, key: str, edges) -> str:
    """Successes per stretch of key, such as "15-25: 3/3"."""
    groups = [(lo, hi, [x["ok"] for x in rows if lo <= abs(x[key]) < hi]) for lo, hi in zip(edges[:-1], edges[1:])]
    return ", ".join(f"{lo}-{hi}: {sum(g)}/{len(g)}" for lo, hi, g in groups if g)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=list(TRIALS))
    p.add_argument("--runs", type=int, default=24)
    p.add_argument("--photo-off", type=float, default=None, help="how many mm the photo is off (default: 1.5 for slot_swap, 1 for ring_stack)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    p.add_argument("--arm", choices=list(ARMS), default="exact")
    a = p.parse_args()
    off = a.photo_off if a.photo_off is not None else {"slot_swap": 1.5, "ring_stack": 1.0}[a.task]
    start, rows = time.time(), []
    with ProcessPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(_job, (a.task, a.seed + i, off, a.arm)) for i in range(a.runs)]):
            rows.append(f.result())
            print(f"\r{len(rows)} of {a.runs}, {sum(x['ok'] for x in rows)} done", end="", flush=True)
    good, bad = [x for x in rows if x["ok"]], sorted((x for x in rows if not x["ok"]), key=lambda x: x["seed"])
    print(f"\r{a.task}, things anywhere, photo {off} mm off{'' if a.arm == 'exact' else ', arm ' + a.arm}: {len(good)}/{len(rows)} done | false successes {sum(x['claimed'] and not x['really'] for x in rows)}"
          f" | {np.median([x['seconds'] for x in good] or [0]):.0f} s each, slowest {max([x['seconds'] for x in good] or [0])} s | brought nearer first in {sum(x['moves'] > 0 for x in rows)}")
    print("  by the farthest thing, mm from the turning axis: " + share(rows, "r", (150, 200, 250, 300, 350, 380, 421)))
    print("  by how far to the side, degrees: " + share(rows, "b", (0, 30, 60, 75, 91)))
    for x in bad:
        print(f"  layout {x['seed']}, {x['what']}: {x['status']}{', although it is done' if x['really'] else ''}; " + " | ".join(x["log"][-4:]))
    print(f"took {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
