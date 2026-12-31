"""Run a task.

  python run.py --brain local --sim              simulation, no network
  python run.py --brain gemini --sim             simulated pictures + the real Gemini
  python run.py --brain local                    real arm (start the arm service first); asks before every step
  python run.py --task slot_swap --sim           task 2: move the white bar to the other slot; same options
  python run.py --task slot_swap --to left       which slot to insert into; default is the other one
  python run.py --task slot_swap --times 10      swap 10 times in a row and count successes
  python run.py --task slot_swap --cycles 30     30 unattended rounds, each swapping there and back: it drags a
                                                 misplaced box straight and re-inserts a crooked bar by itself
  python run.py --task slot_swap --practice pull    first runs on a real arm: only pull out and put back.
                                                 shift also moves it above the other slot
  python run.py --task ring_stack --sim          task 3: Tower of Hanoi, put two rings on the peg; same options
  python run.py --task ring_stack --look         take one photo and say what was recognised; the arm does not move
                                                 (a read-only service is enough)
  python run.py --task ring_stack --practice aim    after the base or a camera was bumped: put the flat ring down in
                                                 a few places, measure how photo and hand differ, fix the
                                                 calibration (about 1.5 min)
  python run.py --task ring_stack --cycles 30    task 3, 30 unattended rounds: stack both rings, then take them off
                                                 and lay them somewhere else
  python run.py --task ring_stack --practice tidy   peg knocked over, ring on its side or rolled away: the arm
                                                 sets it right by itself
  python run.py --task ring_stack --practice touch  first run on a real arm, or after changing thresholds: tap an
                                                 empty table lightly a few times to see that it backs off on contact
  python run.py --task ring_stack --practice pick   first runs on a real arm: pick a ring up and put it back.
                                                 hover also stops tilted above the peg
  python run.py --task anything --brain gemini --say "put the glue stick on the plate"
                                                 any sentence: Gemini looks at the photo and decides what to take
                                                 and where; sizes and heights are measured on the spot
"""
from __future__ import annotations

import argparse
import shutil
from contextlib import nullcontext
from datetime import datetime

import cv2

from gso101 import record
from gso101.anything_task import GeminiMoveBrain, MoveRunner
from gso101.brain import BrainError, GeminiBrain, LocalBrain
from gso101.config import NOMINAL_CALIBRATION, ROOT, joint_limits, load_calibration, load_rig, load_yaml, setting, sim_rig, sizes_measured, table_path, wrist_checked
from gso101.cycles import run_cycles
from gso101.film import Film
from gso101.skills import Robot, SkillError
from gso101.stack import remember
from gso101.stack_task import GeminiStackBrain, LocalStackBrain, StackRunner
from gso101.rings import annotate, look_at_parts
from gso101.table import Table
from gso101.swap import Swapper
from gso101.swap_cycles import run_cycles as run_swaps
from gso101.swap_task import GeminiSwapBrain, LocalSwapBrain, SwapRunner
from gso101.task import Runner

RESULT = {"done": "task complete", "stopped": "stopped, task not complete"}
BRAINS = {"swap": (GeminiSwapBrain, LocalSwapBrain), "stack": (GeminiStackBrain, LocalStackBrain), "anything": (GeminiMoveBrain, None)}


def many(run: SwapRunner | StackRunner, times: int, steps: int, reset=None) -> int:
    """Do it several times in a row and return the number of successes. Stop at the first failure. reset() puts things back in between."""
    good = 0
    for i in range(1, times + 1):
        if times > 1:
            print(f"── attempt {i} ──")
        if reset and i > 1:
            reset()
        run.again()
        status = run.run(steps)
        good += status == "done"
        if status != "done":
            break
    if times > 1:
        print(f"{i} attempts, {good} succeeded")
    return good


def look(run: StackRunner, folder) -> bool:
    """Task 3: arm folded, one photo in place, say clearly what was recognised. The arm does not move."""
    scene = run.hand.snap(run.robot.rig["arm_shadow_mm"])
    view, names = look_at_parts(scene, run.parts), run.parts.names
    for (kind, what), _, score in view.seen:
        xy = view.peg if kind == "peg" else view.rings[what]
        label = ("peg with " + ", ".join(names[n] for n in what[0]) if what[0] else "peg") if kind == "peg" else names[what]
        print(f"  {label}: ({xy[0]:.0f}, {xy[1]:.0f}) mm, match {score:.2f}")
    low = run.hand._in_the_way(view)
    print("  " + (view.note or "all three recognised") + (f"; {', '.join(low)} right in front of the folded gripper, move it a few centimetres" if low else ""))
    for name in run.parts.order[len(view.on):]:
        if view.peg is None or name not in view.rings:
            continue
        try:
            run.hand.plan(view, name)
        except SkillError as exc:
            print(f"  {names[name]}: {exc}")
    path = folder / "look.jpg"
    cv2.imwrite(str(path), annotate(scene, view, run.parts))
    print(f"  photo saved to {path.relative_to(ROOT)}")
    return not view.note and not low


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="cube_plate")
    p.add_argument("--brain", choices=["local", "gemini"], default="local")
    p.add_argument("--sim", action="store_true", help="run the simulation in this process, no service needed")
    p.add_argument("--yes", action="store_true", help="do not ask before each step. On a real arm only after several successful runs")
    p.add_argument("--steps", type=int, default=14, help="at most this many steps per run; bringing one thing nearer is one step, putting one ring on another")
    p.add_argument("--rest", action="store_true", help="go back to the rest pose when done")
    p.add_argument("--to", choices=["other", "left", "right"], default="other", help="task 2: which slot to insert into")
    p.add_argument("--times", type=int, default=1, help="tasks 2 and 3: how many times in a row")
    p.add_argument("--practice", choices=["pull", "shift", "aim", "touch", "pick", "hover", "tidy"], help="practise the first half only, then put things back. Task 2: pull, shift. Task 3: pick, hover; 'aim' measures how photo and hand differ and fixes the calibration, 'tidy' rights things that fell or rolled away")
    p.add_argument("--cycles", type=int, default=0, help="tasks 2 and 3: how many unattended rounds. Task 2: a round swaps there and back. Task 3: stack, then unstack by itself")
    p.add_argument("--look", action="store_true", help="task 3: take one photo and check recognition; the arm does not move")
    p.add_argument("--say", default="", help="for the any-sentence task (--task anything): what the arm should do")
    a = p.parse_args()
    task = load_yaml(f"config/tasks/{a.task}.yaml")
    kind = task.get("kind")
    if (kind == "anything") != bool(a.say):
        p.error('--task anything needs --say "..." with what to do; other tasks do not take it')
    if kind == "anything" and (a.brain != "gemini" or a.sim):
        p.error("--task anything needs --brain gemini and runs on the real arm. To try it in bulk in simulation use python -m sim.things")
    swap, stack, world, real = kind == "swap", kind == "stack", None, False
    if a.practice and a.practice not in {"swap": ("pull", "shift"), "stack": ("aim", "touch", "pick", "hover", "tidy")}.get(kind, ()):
        p.error(f"--practice {a.practice} does not apply to {a.task}")
    if a.look and not stack or a.cycles and not (stack or swap):
        p.error("--look only applies to ring_stack, --cycles only to slot_swap and ring_stack")
    if swap and a.cycles and a.brain == "gemini":
        p.error("task 2 does not ask Gemini during long unattended runs (4 calls per round); drop --brain gemini")
    if a.say:
        task["instruction"] = a.say
    gemini, local = BRAINS.get(kind, (GeminiBrain, LocalBrain))
    try:
        brain = gemini() if a.brain == "gemini" else local()      # check the API key before touching anything else
    except BrainError as exc:
        raise SystemExit(str(exc))
    if swap:
        task["to"] = a.to
        if a.to != "other":
            task["instruction"] = f"Put the white bar into the {'left' if a.to == 'left' else 'right'} slot."
        if a.brain == "gemini" and not a.practice:
            print(f"each swap asks Gemini twice, at least {2 * a.times} calls this time (free tier: 20 per day)")
    if stack and a.brain == "gemini" and not a.practice:
        print(f"each stack asks Gemini three times, at least {3 * a.times} calls this time (free tier: 20 per day)")
    if a.sim and stack:
        from sim.stack import bench
        world, robot = bench(task, drift=2.0)
        rig = robot.rig
    elif a.sim and swap:
        from sim.swap import bench, layout
        import numpy as np
        rng = np.random.default_rng()
        world, robot = bench(task)
        hand = Swapper(robot, task)
        hand.aside()
        world.set_box(*layout(rng, hand))
        rig = robot.rig
    elif a.sim:
        from sim.rehearse import build
        print("simulation: calibrating first, about 20 s")
        world, robot, rig, task = build(seed=0)
        world.set_cube(250, 80, 20)
        world.set_plate(235, -100)
    else:
        from gso101.service import RemoteArm
        arm = RemoteArm()
        info = arm.info()
        real = info["real"]
        rig = load_rig() if real else sim_rig()
        if info["real"] and not sizes_measured(a.task, task, rig):
            raise SystemExit(f"config/tasks/{a.task}.yaml still has sizes that were not measured. Measure them with calipers, fill them in, then set measured: true")
        if info["real"] and swap and not wrist_checked(task, rig):
            task["wrist_sides"] = [1]           # the camera cable has not been checked on the other side yet
        if not info["motion"] and not a.look:
            raise SystemExit("the arm service is read-only, it cannot run tasks")
        path = table_path(rig, info["real"])
        if not path.exists():
            raise SystemExit("not calibrated yet: run tools/self_calibrate.py, or tools/guide.py (README steps 5 and 6)")
        table = Table.load(path)
        if "correction" not in table.report:
            raise SystemExit("only the camera is calibrated, not the arm yet. Run tools/calibrate.py arm first")
        if rig["workspace"].get("far_mm") and "far" not in table.report:
            print("note: workspace.far_mm is set, but the far part of the desk is not calibrated (tools/calibrate.py far): out there the hand may be a centimetre off")
        limits = joint_limits(load_calibration(setting(rig, "follower.calibration")) if real else NOMINAL_CALIBRATION, rig["arm"]["plan_margin_deg"])
        robot = Robot(arm, rig, limits, table)
        if real and stack:
            remember(robot, path.with_name("wrist_learned.json"))

    folder = ROOT / rig["files"]["runs"] / f"{datetime.now():%Y%m%d_%H%M%S}_{a.task}_{brain.name}"
    record.write(folder, brain=brain, rig=rig, task=task, table=None if a.sim else table_path(rig, real), sim=a.sim or not real)
    recorded = real and not a.look and not a.cycles                     # every real run is recorded; long unattended runs record each round separately
    with Film(folder) if recorded else nullcontext(), record.Joints(arm, folder) if recorded else nullcontext():
        good = work(a, kind, robot, brain, task, folder, world)
    raise SystemExit(0 if good else 1)


def save_table(robot):
    """Save the corrected calibration, used by all three tasks. The old one is kept under another name."""
    path = table_path(robot.rig, robot.arm.info()["real"])
    old = path.with_suffix(f".{datetime.now():%Y%m%d_%H%M%S}_before_aim.json")
    shutil.copy2(path, old)
    robot.table.report.get("wrist", {}).pop("offset_mm", None)          # measured against the old photo conversion
    robot.table.save(path)
    print(f"  calibration updated, the old one saved as {old.name}")


def work(a, kind, robot, brain, task, folder, world) -> bool:
    """Run the task once (or practise, or take a photo); True on success. world only exists in simulation."""
    def ask(text):
        return input(f"  next: {text}. Go ahead? [y/N] ").strip().lower() == "y"

    confirm = None if a.yes or a.sim else ask
    if not a.look:
        robot.start()
    if kind == "stack":
        if a.sim:
            from sim.stack import scatter
        run = StackRunner(robot, brain, task, folder, confirm)

        def reset():
            if a.sim:
                scatter(world, run.hand)
            else:
                input("take both rings off, lay them and the peg apart again, move your hand away and press Enter: ")

        if a.sim and a.look:
            world.lay(peg=(215.0, 80.0), flat=(240.0, -50.0), tall=(180.0, -120.0))
        elif a.sim:
            scatter(world, run.hand)
        if a.look:
            return look(run, folder)
        if a.cycles:
            made, good = run_cycles(robot, brain, task, folder, a.cycles, not a.sim)
            print(f"{made} rounds, {good} complete | saved in {folder.relative_to(ROOT)}")
            if not robot.holding:
                StackRunner(robot, brain, task).hand.rest()
            return good == a.cycles
        if a.practice == "aim":
            good = a.times if run.aim() else 0
            if good and not a.sim:
                save_table(robot)
        elif a.practice in ("tidy", "touch"):
            good = a.times if (run.tidy if a.practice == "tidy" else run.touch)() else 0
        else:
            good = sum(run.practice(a.practice) for _ in range(a.times)) if a.practice else many(run, a.times, a.steps, reset)
        status = "done" if good == a.times else "stopped"
        if robot.holding and not a.sim:
            input("the ring is still in the gripper. Hold it with your hand, then press Enter to open the fingers: ")
            run.hand.drop_into_hand()
    elif kind == "swap" and a.cycles:
        made, good = run_swaps(robot, task, folder, a.cycles, not a.sim)
        print(f"{made} rounds, {good} complete | saved in {folder.relative_to(ROOT)}")
        return good == a.cycles
    elif kind == "swap":
        run = SwapRunner(robot, brain, task, folder, confirm)
        good = sum(run.practice(a.practice) for _ in range(a.times)) if a.practice else many(run, a.times, a.steps)
        status = "done" if good == a.times else "stopped"
        if robot.holding and not a.sim:
            input("the white bar is still in the gripper. Hold it with your hand, then press Enter to open the fingers: ")
            run.hand.drop_into_hand()
    elif kind == "anything":
        run = MoveRunner(robot, brain, task, folder, confirm)
        status = run.run(a.steps)
        run.hand.aside()
    else:
        status = Runner(robot, brain, task, folder, confirm).run(a.steps)
    print(RESULT[status], f"| saved in {folder.relative_to(ROOT)}")
    if a.rest and not robot.holding:
        run.hand.rest() if kind == "stack" else robot.rest()
    return status == "done"


if __name__ == "__main__":
    main()
