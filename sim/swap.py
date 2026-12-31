"""Swaps slots over and over in simulation and counts the success rate. Sizes come from config/tasks/slot_swap.yaml.

  python -m sim.swap                        40 swaps with the configured sizes, random position and angle each time
  python -m sim.swap --gap 0.15 0.25 0.4    compare different gaps on each side of the bar (mm)
  python -m sim.swap --chamfer 1.2          what a 1.2 mm chamfer on the bar's bottom edges does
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
from gso101.safety import SafetyError
from gso101.skills import Robot, SkillError
from gso101.slots import SIDE_NAMES, SIDES, BoxView, Slots, other
from gso101.swap import Swapper
from gso101.table import Table
from sim.rehearse import ZERO_ERROR
from sim.slots import SlotWorld


def layout(rng, hand: Swapper, side: int = 0):
    """Lay out the slot box at random, position and angle. Returns (x, y, heading, which slot the bar is in).

    14-27 cm from the base axis, 45 degrees to either side, the slots' long side at most 55 degrees off "facing the base". Redraw spots the arm cannot reach or that it hides in photos.
    side 1 keeps to the left of straight ahead, -1 to the right.
    """
    half, hidden = np.array(hand.geo.box[:2]) / 2 + 6, np.array(hand.shadow(), np.float32)
    while True:
        r, b = rng.uniform(140, 270), rng.uniform(-45, 45)
        b = side * abs(b) if side else b
        x, y = PAN_AXIS_X + r * np.cos(np.radians(b)), r * np.sin(np.radians(b))
        yaw, bar = b + rng.uniform(-55, 55), str(rng.choice(SIDES))
        a = np.radians(yaw)
        turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        corners = [turn @ (half * s) + [x, y] for s in ([1, 1], [1, -1], [-1, 1], [-1, -1])]
        if any(cv2.pointPolygonTest(hidden, (float(c[0]), float(c[1])), False) >= 0 for c in corners):
            continue
        try:
            hand.plan(BoxView(None, np.array([x, y]), yaw, yaw, bar), other(bar))
        except SkillError:
            continue
        return float(x), float(y), float(yaw), bar


def turned(x, y, yaw) -> float:
    """Degrees the slots' long side is off "facing the base", positive counterclockwise."""
    return float((yaw - np.degrees(np.arctan2(y, x - PAN_AXIS_X)) + 90) % 180 - 90)


def bench(task, geo=None, box=(225.0, 0.0, 0.0), bar="left", far_mm=0.0, **kw):
    """Returns (world, robot). The arm has zero errors and uses a calibration result computed beforehand. far_mm: how far out the hand may lean, see workspace.far_mm."""
    rig = sim_rig()
    rig["workspace"]["far_mm"] = far_mm
    world = SlotWorld(task, geo, box, bar, offset_deg=ZERO_ERROR, **kw)
    arm = Executor(world, rig, joint_limits(NOMINAL_CALIBRATION, rig["arm"]["drive_margin_deg"]))
    return world, Robot(arm, rig, joint_limits(NOMINAL_CALIBRATION, rig["arm"]["plan_margin_deg"]), Table.load(ROOT / "tests" / "data" / "sim_table.json"))


def trials(seed, gap=None, chamfer=0.0, friction=0.5, times=2, stay=False, task=None, real=None, say=lambda *_: None):
    """Swap times times, laid out anew each time. With stay=True it is not laid out again; swap back and forth in place. Returns the result of each.

    The box's weight and the mat's slipperiness were never measured; each group draws them at random. real are the true sizes, to try what happens when the config was measured wrong.
    """
    rng = np.random.default_rng(seed)
    loose = dict(box_g=rng.uniform(20, 50), desk=rng.uniform(0.25, 0.6))
    task = copy.deepcopy(task or load_yaml("config/tasks/slot_swap.yaml"))
    task["bar"]["chamfer_mm"] = chamfer
    geo = real or Slots.from_task(task)
    world, robot = bench(task, geo.with_gap(gap) if gap is not None else geo, grip_friction=friction, seed=seed, **loose)
    hand, out = Swapper(robot, task, say), []
    for i in range(times):
        if i == 0 or not stay:
            hand.aside()                    # move aside first, then place the box
            world.set_box(*layout(rng, hand))
        start, t = world.seated_in(), world.now()
        before = world.box
        r = {"seed": seed, "from": start, "box": [round(v, 1) for v in before], "turned": round(turned(*world.box), 1), "ok": False, "why": "", "tries": 0}
        try:
            scene, view = hand.look()
            if view is None or view.bar != start:
                raise SkillError("unclear", f"the photo saw {view and (view.bar or view.note)}, actually in {start} {scene.notes}")
            r.update(hand.move(view, other(start)))
            r["claimed"] = True
            _, after = hand.look()
            r["seen"] = after.bar if after else None
        except (SkillError, SafetyError, Unreachable, MotionFault) as exc:
            r["why"] = f"{type(exc).__name__}: {exc}"
        r["moved"] = round(float(np.hypot(world.box[0] - before[0], world.box[1] - before[1])), 1)
        r.update(ok=world.seated_in() == other(start), held=robot.holding is not None, now=world.seated_in(),
                 seconds=round(world.now() - t), bar=[round(float(v), 2) for v in world.bar_state()])
        out.append(r)
        if robot.holding or world.seated_in() is None:
            break
    world.close()
    return out


def _job(a):
    return a, trials(*a)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=int, default=20, help="groups per case, two swaps per group")
    p.add_argument("--gap", type=float, nargs="*", default=[None])
    p.add_argument("--chamfer", type=float, nargs="*", default=[0.0])
    p.add_argument("--friction", type=float, nargs="*", default=[0.5], help="friction between fingers and bar")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) * 3 // 4))
    a = p.parse_args()
    cases, start, results = [(g, c, f) for g in a.gap for c in a.chamfer for f in a.friction], time.time(), []
    with ProcessPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(_job, (a.seed + i, *case)) for i in range(a.runs) for case in cases]):
            results.append(f.result())
    for case in cases:
        g, c, mu = case
        r = [x for a_, out in results if a_[1:] == case for x in out]
        ok, bad = [x for x in r if x["ok"]], [x for x in r if not x["ok"]]
        wrong = [x for x in r if x.get("claimed") and (not x["ok"] or x["seen"] != x["now"])]
        angle = ", ".join(f"{lo}-{hi} deg {sum(x['ok'] for x in b)}/{len(b)}" for lo, hi in ((0, 20), (20, 40), (40, 60))
                         if (b := [x for x in r if lo <= abs(x["turned"]) < hi]))
        print(f"gap each side {g if g is not None else 'as configured'}" + (f", chamfer {c}" if c else "") + (f", finger friction {mu}" if len(a.friction) > 1 else "")
              + f": {len(ok)}/{len(r)} succeeded (box turned {angle}) | in at the first try {sum(x['tries'] == 0 and x.get('rounds') == 1 for x in ok)}"
              + f" | {np.median([x['seconds'] for x in ok] or [0]):.0f} s each, slowest {max([x['seconds'] for x in ok] or [0])} s" + (f" | false successes {len(wrong)}" if wrong else ""))
        for x in bad:
            print(f"    group {x['seed']}, box {x['box']}, turned {x['turned']} degrees, starting from the {SIDE_NAMES.get(x['from'], '?')}: {x['why'] or 'no error; the photo saw ' + str(x.get('seen'))}; "
                  f"now {'held in the hand' if x['held'] else SIDE_NAMES.get(x['now'], 'not in a slot')}")
    print(f"took {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
