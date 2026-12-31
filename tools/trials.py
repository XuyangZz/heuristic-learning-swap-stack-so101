"""Scored trials to publish: random starting layouts drawn in advance, a frozen version of the code, every trial kept.

  python tools/trials.py plan --task cube_plate --n 10    draw the layouts and fix the criterion (commit the code first)
  python tools/trials.py sim results/<folder>             all of them in simulation
  python tools/trials.py next results/<folder>            real arm: a picture of where the next trial's things go
  python tools/trials.py go results/<folder>              check they are there, then run it (the arm moves)
  python tools/trials.py judge results/<folder> yes|no    what the person at the arm saw; then `next` again
  python tools/trials.py report results/<folder>          the table to publish

Decisions are made by fixed rules: no neural network takes part (the learned classifier for a tipped ring is switched off).
Every trial starts from the committed code alone: what the arm remembers of earlier tries is neither loaded nor saved.
Trials run in the order of the plan; a started trial cannot be repeated or skipped, and one that breaks off is a failure. On the real arm a trial counts as a success only if
the person says the criterion was met; in simulation the simulator's own state decides. Commit the plan before the first
real trial: nothing runs if the code differs from the version the plan names.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from gso101 import record  # noqa: E402
from gso101.brain import LocalBrain  # noqa: E402
from gso101.config import NOMINAL_CALIBRATION, ROOT, joint_limits, load_calibration, load_rig, load_yaml, setting, sim_rig, sizes_measured, table_path  # noqa: E402
from gso101.film import Film  # noqa: E402
from gso101.kinematics import PAN_AXIS_X, Unreachable, grasp_point  # noqa: E402
from gso101.motion import Executor, MotionFault  # noqa: E402
from gso101.rings import Parts, PartsView, look_at_parts  # noqa: E402
from gso101.safety import SafetyError  # noqa: E402
from gso101.service import RemoteArm  # noqa: E402
from gso101.skills import Robot, SkillError  # noqa: E402
from gso101.slots import BoxView, Slots, look_at_box, other  # noqa: E402
from gso101.stack import Stacker  # noqa: E402
from gso101.stack_task import LocalStackBrain, StackRunner  # noqa: E402
from gso101.swap import Swapper  # noqa: E402
from gso101.swap_task import LocalSwapBrain, SwapRunner  # noqa: E402
from gso101.table import Table  # noqa: E402
from gso101.task import Runner  # noqa: E402
from gso101.vision import _smooth_lab  # noqa: E402

RESULTS = ROOT / "results"
CRITERIA = {
    "cube_plate": "The cube ends on the plate with its centre within 35 mm of the plate's centre; nobody touches anything "
                  "after the start.",
    "slot_swap": "The bar stands fully down in the other slot and the box stands flat on the desk; nobody touches anything "
                 "after the start.",
    "ring_stack": "Both rings are on the post, the flat one below the tall one, both fully down, the post standing; nobody "
                  "touches anything after the start.",
}
NEAR_MM, NEAR_DEG = 12.0, 10.0      # how close to the drawn layout the person has to put things
AROUND = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))         # a layout is kept only if it can be done anywhere that close
CALLED = {"peg": "post", "flat": "flat ring", "tall": "tall ring"}
MAIN = {"cube_plate": "cube", "slot_swap": "box", "ring_stack": "peg"}          # the side this thing is on is the side of the layout


# ---- the layouts ----
def polar(radius: float, bearing: float) -> np.ndarray:
    """Arm coordinates (mm) from the pan axis: radius, degrees to the left."""
    return np.array([PAN_AXIS_X + radius * np.cos(np.radians(bearing)), radius * np.sin(np.radians(bearing))])


def near(area, point, margin: float) -> bool:
    return cv2.pointPolygonTest(np.array(area, np.float32), (float(point[0]), float(point[1])), True) > -margin


def reachable(robot: Robot, spec: dict, at, yaw: float, onto, support: float) -> bool:
    """Whether the arm can plan to take the cube at `at` and to set it down at `onto`."""
    width, tip, side = spec["grasp"]["width_mm"], spec["grasp"]["tip_mm"], robot.rig["gripper"]["side_clearance_mm"]
    opened, held = grasp_point(width, side), grasp_point(width)
    try:
        bearing = float(np.degrees(np.arctan2(onto[1], onto[0] - PAN_AXIS_X)))
        top = robot._solve(onto, robot.travel, held, bearing)
        robot._vertical(top, onto, robot.travel, tip + support + 1.0, held, robot.kin.jaw_yaw_deg(top))
    except Unreachable:
        return False
    for y in robot._yaw_options(spec, yaw, at):
        try:
            hover = robot._solve(at, robot.travel, opened, y)
            robot._vertical(hover, at, robot.travel, tip, opened, y)
            return True
        except Unreachable:
            pass
    return False


def anywhere_close(check, turns: bool = False) -> bool:
    """check(shift_mm, turn_deg) for the drawn spot and for the farthest a person may miss it."""
    return all(check(np.array(o) * NEAR_MM, t * NEAR_DEG) for o in AROUND for t in ((-1, 0, 1) if turns else (0,)))


def box_can_be_done(hand: Swapper, x: float, y: float, yaw: float, bar: str) -> bool:
    def check(shift, turn):
        at = np.array([x, y]) + shift
        if not in_view_from_rest(hand, at[0], at[1], yaw + turn, bar):
            return False
        try:
            hand.plan(BoxView(None, at, yaw + turn, yaw + turn, bar), other(bar))
        except (SkillError, Unreachable):
            return False
        return True

    return anywhere_close(check, turns=True)


def rings_can_be_done(hand: Stacker, spots: dict) -> bool:
    def check(shift, _):
        order = hand.parts.order
        if hand._in_the_way(PartsView(spots["peg"] + shift, order, {})):          # with the finished stack straight ahead the arm could not fold, and the next trial could not start
            return False
        try:
            for i, name in enumerate(order):
                hand.plan(PartsView(spots["peg"] + shift, order[:i], {n: spots[n] + shift for n in order[i:]}), name)
        except (SkillError, Unreachable):
            return False
        return True

    return anywhere_close(check)


def sides(rng, n: int) -> list[int]:
    """Which side of straight ahead each layout is on, 1 left and -1 right: as many on one as on the other, in random order.
    Drawn freely, the box of task 2 lands on the left only one time in six (the folded arm hides more of that side), and on 2026-12-31 ten out of ten came out on the right."""
    return [int(v) for v in rng.permutation([1, -1] * (n // 2) + ([int(rng.choice([1, -1]))] if n % 2 else []))]


def cube_layout(rng, robot: Robot, task: dict, side: int = 0) -> dict:
    cube, plate = task["objects"]["cube"], task["objects"]["plate"]
    radius, hidden = plate["shape"]["diameter_mm"] / 2, robot.rig["arm_shadow_mm"]
    while True:
        at, onto, yaw = (rng.uniform(150, 240), rng.uniform(-60, 60)), polar(rng.uniform(170, 240), rng.uniform(-75, 75)), rng.uniform(-45, 45)
        at = polar(at[0], side * abs(at[1]) if side else at[1])
        if np.hypot(*(at - onto)) < radius + 55 or near(hidden, at, 30) or near(hidden, onto, 10):
            continue
        def check(shift, turn):
            return (robot.env.allows_target(*(at + shift)) and robot.env.allows_target(*(onto + shift))
                    and reachable(robot, cube, at + shift, float(yaw) + turn, onto + shift, plate["support"]["height_mm"]))

        if anywhere_close(check, turns=True):
            return {"cube": at.round(1).tolist(), "yaw": round(float(yaw), 1), "plate": onto.round(1).tolist()}


def as_on_the_arm(name: str, task: dict) -> dict:
    """The task as the real arm runs it: the wrist turns one way only until its camera cable has been checked on the other."""
    if name == "slot_swap" and not task["wrist_checked"]:
        task["wrist_sides"] = [1]
    return task


def in_view_from_rest(hand: Swapper, x: float, y: float, yaw: float, bar: str) -> bool:
    """The person places the box and the photo is taken with the arm folded, then raised: the box must be seen past the
    folded gripper and not be swept when the hand lifts."""
    return hand.seen_past_arm(BoxView(None, np.array([x, y]), yaw, yaw, bar), 10)


def draw_layouts(name: str, n: int, seed: int, robot: Robot, task: dict) -> list[dict]:
    from sim.stack import layout as ring_layout          # the simulator's own way of drawing layouts: the same area and checks
    from sim.swap import layout as box_layout
    rng, out = np.random.default_rng(seed), []
    hand = Swapper(robot, task) if name == "slot_swap" else Stacker(robot, task) if name == "ring_stack" else None
    for side in sides(rng, n):
        if name == "cube_plate":
            out.append(cube_layout(rng, robot, task, side))
        elif name == "slot_swap":
            x, y, yaw, bar = box_layout(rng, hand, side)
            while not box_can_be_done(hand, x, y, yaw, bar):
                x, y, yaw, bar = box_layout(rng, hand, side)
            out.append({"box": [round(x, 1), round(y, 1)], "yaw": round(yaw, 1), "bar": bar})
        else:
            spots = ring_layout(rng, hand, side)
            while not rings_can_be_done(hand, spots):
                spots = ring_layout(rng, hand, side)
            out.append({k: v.round(1).tolist() for k, v in spots.items()})
    return out


# ---- the arm, real or simulated ----
def open_sim(name: str, task: dict):
    """A fresh simulated bench for one trial: (world, robot)."""
    if name == "slot_swap":
        from sim.swap import bench
        return bench(task, box=(500.0, 0.0, 0.0))             # out of the way until it is put where the plan says
    if name == "ring_stack":
        from sim.stack import bench
        return bench(task)
    from sim.rehearse import ZERO_ERROR
    from sim.world import SimWorld
    rig = sim_rig()
    world = SimWorld(cube=(250, 80, 20), plate=(235, -100), cube_size=task["objects"]["cube"]["shape"]["size_mm"][0], offset_deg=ZERO_ERROR)
    arm = Executor(world, rig, joint_limits(NOMINAL_CALIBRATION, rig["arm"]["drive_margin_deg"]))
    return world, Robot(arm, rig, joint_limits(NOMINAL_CALIBRATION, rig["arm"]["plan_margin_deg"]), Table.load(ROOT / "tests" / "data" / "sim_table.json"))


def planning_robot(sim: bool) -> tuple[Robot, Path | None]:
    """To draw layouts: the calibration files are enough, nothing is opened or moved."""
    if sim:
        rig = sim_rig()
        limits = joint_limits(NOMINAL_CALIBRATION, rig["arm"]["plan_margin_deg"])
        return Robot(None, rig, limits, Table.load(ROOT / "tests" / "data" / "sim_table.json")), None
    rig = load_rig()
    path = table_path(rig, True)
    limits = joint_limits(load_calibration(setting(rig, "follower.calibration")), rig["arm"]["plan_margin_deg"])
    return Robot(None, rig, limits, Table.load(path)), path


def real_robot() -> tuple[Robot, Path, bool]:
    """Through the running arm service. Unlike run.py it does not call stack.remember: each trial starts afresh."""
    arm = RemoteArm()
    real = arm.info()["real"]
    rig = load_rig() if real else sim_rig()
    rig["cameras"]["wrist"]["turned_classifier"] = False        # learned from pictures, so it takes no part
    path = table_path(rig, real)
    calibration = load_calibration(setting(rig, "follower.calibration")) if real else NOMINAL_CALIBRATION
    return Robot(arm, rig, joint_limits(calibration, rig["arm"]["plan_margin_deg"]), Table.load(path)), path, real


def put(world, robot: Robot, name: str, lay: dict):
    """Simulation: what the person does on the real desk."""
    seen = lambda p: tuple(float(v) for v in robot.cam.from_robot(p))
    if name == "cube_plate":
        world.set_cube(*seen(lay["cube"]), lay["yaw"])
        world.set_plate(*seen(lay["plate"]))
    elif name == "slot_swap":
        world.set_box(*seen(lay["box"]), lay["yaw"], lay["bar"])
    else:
        world.lay(**{n: seen(lay[n]) for n in ("peg", "flat", "tall")})


# ---- what the photo shows, against the plan ----
def observe(robot: Robot, name: str, task: dict, scene) -> dict:
    spot = lambda p: None if p is None else [round(float(v), 1) for v in p]
    if name == "cube_plate":
        cube, plate = (scene.find(k, task["objects"][k]) for k in ("cube", "plate"))
        return {"cube": spot(cube and robot.cam.to_robot(cube.xy_mm)), "yaw": cube and round(float(cube.yaw_deg), 1),
                "plate": spot(plate and robot.cam.to_robot(plate.xy_mm))}
    if name == "slot_swap":
        view = look_at_box(scene, task)
        return {"box": spot(view and view.xy_mm), "yaw": view and round(float(view.yaw_deg), 1), "bar": view and view.bar}
    view = look_at_parts(scene, Parts.from_task(task))
    return {"peg": spot(view.peg), "flat": spot(view.rings.get("flat")), "tall": spot(view.rings.get("tall")), "on": list(view.on)}


def differences(name: str, planned: dict, seen: dict) -> list[str]:
    out = []
    for key in {"cube_plate": ("cube", "plate"), "slot_swap": ("box",), "ring_stack": ("peg", "flat", "tall")}[name]:
        called = CALLED.get(key, key)
        if seen.get(key) is None:
            out.append(f"the {called} is not seen")
            continue
        off = float(np.hypot(*np.subtract(seen[key], planned[key])))
        if off > NEAR_MM:
            forward, left = np.subtract(planned[key], seen[key])
            out.append(f"the {called} is {off:.0f} mm off: move it {abs(forward):.0f} mm {'away from' if forward > 0 else 'towards'} the base "
                       f"and {abs(left):.0f} mm to the arm's {'left' if left > 0 else 'right'}")
    if name == "cube_plate" and seen.get("yaw") is not None and abs((seen["yaw"] - planned["yaw"] + 45) % 90 - 45) > NEAR_DEG:
        out.append("turn the cube as drawn")
    if name == "slot_swap" and seen.get("box") is not None:
        if abs((seen["yaw"] - planned["yaw"] + 90) % 180 - 90) > NEAR_DEG:
            out.append("turn the box as drawn")
        if seen["bar"] != planned["bar"]:
            out.append(f"stand the bar in the {planned['bar']} slot (left and right as seen from the arm)")
    if name == "ring_stack" and seen.get("on"):
        out.append("take the rings off the post")
    return out


def picture(robot: Robot, name: str, task: dict, lay: dict, image) -> np.ndarray:
    """The photo of the desk with outlines where the next trial's things go."""
    img, cam = image.copy(), robot.cam
    around = np.c_[np.cos(np.linspace(0, 2 * np.pi, 60)), np.sin(np.linspace(0, 2 * np.pi, 60))]

    def pixels(points, z):
        table = np.array([cam.from_robot(p) for p in points])
        return np.round(cam.project(np.c_[table, np.full(len(table), z)])).astype(int)

    def shape(points, z, text, colour=(0, 230, 255)):
        outline = pixels(points, z)
        cv2.polylines(img, [outline], True, colour, 3, cv2.LINE_AA)
        x, y = outline.min(0)
        cv2.putText(img, text, (int(x), int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2, cv2.LINE_AA)

    def square(centre, long, wide, yaw):
        a = np.radians(yaw)
        turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        return [turn @ (np.array([long, wide]) / 2 * s) + centre for s in ((1, 1), (1, -1), (-1, -1), (-1, 1))]

    if name == "cube_plate":
        size = task["objects"]["cube"]["shape"]["size_mm"][0]
        plate = task["objects"]["plate"]["shape"]
        shape(square(lay["cube"], size, size, lay["yaw"]), size, "cube")
        shape(np.array(lay["plate"]) + around * plate["diameter_mm"] / 2, plate["height_mm"], "plate", (255, 220, 60))
    elif name == "slot_swap":
        box = Slots.from_task(task).box
        shape(square(lay["box"], box[0], box[1], lay["yaw"]), box[2], f"box, bar in the {lay['bar']} slot")
    else:
        parts = Parts.from_task(task)
        shape(np.array(lay["peg"]) + around * parts.base / 2, parts.base_height, "post", (255, 220, 60))
        for n in ("flat", "tall"):
            shape(np.array(lay[n]) + around * parts.rings[n].outer / 2, parts.rings[n].height, f"{n} ring")
    return img


# ---- one trial ----
def attempt(robot: Robot, name: str, task: dict, folder: Path, say=print) -> str:
    """Run the task once with the fixed rules, then fold the arm. Returns the program's own verdict."""
    if name == "cube_plate":
        run = Runner(robot, LocalBrain(), task, folder, None, say)
    elif name == "slot_swap":
        run = SwapRunner(robot, LocalSwapBrain(), {**task, "to": "other"}, folder, None, say)
    else:
        run = StackRunner(robot, LocalStackBrain(), task, folder, None, say)
    status = run.run(10)
    if not robot.holding:
        run.hand.rest() if name == "ring_stack" else robot.rest()
    return status


def truth(world, name: str, task: dict, lay: dict) -> bool:
    if name == "cube_plate":
        cube, plate = world.data.body("cube").xpos[:2] * 1000, world.model.body("plate").pos[:2] * 1000
        return bool(np.hypot(*(cube - plate)) <= task["objects"]["plate"]["support"]["radius_mm"])
    if name == "slot_swap":
        return world.seated_in() == other(lay["bar"])
    return world.stacked() == ["flat", "tall"]


def films(folder: Path) -> list[dict]:
    """The videos stay out of git (too large): their fingerprints tie the published files to the trial."""
    return [{"file": f.name, "sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "mb": round(f.stat().st_size / 1e6, 1)} for f in sorted(folder.glob("*.mp4"))]


# ---- the files ----
def load(folder) -> tuple[Path, dict]:
    folder = Path(folder).resolve()
    return folder, json.loads((folder / "plan.json").read_text(encoding="utf-8"))


def rows(folder: Path, kind: str) -> list[dict]:
    path = folder / f"{kind}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def write_rows(folder: Path, kind: str, data: list[dict]):
    (folder / f"{kind}.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in data), encoding="utf-8")


def check_frozen(plan: dict, allow: bool = False):
    changed = record.changed_since(plan["commit"]) if plan["commit"] else None
    if changed == [] or allow:
        return
    raise SystemExit(f"the code is not the version in the plan ({(plan['commit'] or 'none')[:7]}): "
                     f"{', '.join(changed) if changed else 'git cannot tell'}. Make a new plan for a new version")


# ---- commands ----
def make_plan(a):
    task = load_yaml(f"config/tasks/{a.task}.yaml")
    code = record.code_version()
    if (code["commit"] is None or code["changed"]) and not a.allow_changes:
        raise SystemExit(f"commit the code first (changed: {', '.join(code['changed'] or ['no git repository'])})")
    if not a.sim and not sizes_measured(a.task, task, load_rig()):
        raise SystemExit(f"config/tasks/{a.task}.yaml: measure your objects, then set measured: true")
    robot, table = planning_robot(a.sim)
    if not a.sim:
        task = as_on_the_arm(a.task, task)
    seed = secrets.randbelow(10**6) if a.seed is None else a.seed
    plan = {"task": a.task, "n": a.n, "seed": seed, "created": datetime.now().isoformat(timespec="seconds"), "commit": code["commit"],
            "criterion": CRITERIA[a.task], "drawing": f"random, half of them with the {CALLED.get(MAIN[a.task], MAIN[a.task])} on the arm's left and half on its right, in random order",
            "decisions": "fixed rules, no neural network", "drawn_for": "simulation" if a.sim else "real desk",
            "calibration": record.calibration(table) if table else None, "layouts": draw_layouts(a.task, a.n, seed, robot, task)}
    folder = RESULTS / f"{datetime.now():%Y%m%d_%H%M%S}_{a.task}"
    folder.mkdir(parents=True)
    (folder / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{a.n} layouts drawn with seed {seed} for {a.task}, code {(code['commit'] or 'uncommitted')[:7]}: {folder.relative_to(ROOT)}")
    print(f"criterion: {CRITERIA[a.task]}")
    print(f"fix it in the history before the first trial:  git add {folder.relative_to(ROOT)} && git commit -m 'trial plan: {a.task}'")


def run_sim(a):
    folder, plan = load(a.folder)
    check_frozen(plan, a.allow_changes)
    name, done = plan["task"], rows(folder, "sim")
    task = load_yaml(f"config/tasks/{name}.yaml")
    for i in range(len(done) + 1, plan["n"] + 1):
        lay, place = plan["layouts"][i - 1], folder / f"sim_{i:02d}"
        world, robot = open_sim(name, task)                  # the arm starts folded, as on the real desk
        line = {"trial": i, "started": datetime.now().isoformat(timespec="seconds"), "judged_by": "simulator", "error": None}
        start = world.now()
        try:
            robot.start()
            put(world, robot, name, lay)                      # the layouts keep clear of the folded arm
            line["placed"] = observe(robot, name, task, robot.snap(robot.rig["arm_shadow_mm"]))
            line["check_would_refuse"] = differences(name, lay, line["placed"])
            record.write(place, brain=LocalBrain(), rig=robot.rig, task=task, sim=True, trial=i)
            line["program"] = attempt(robot, name, task, place, say=lambda *_: None)
        except (SkillError, SafetyError, Unreachable, MotionFault) as exc:
            line["program"], line["error"] = "broke off", f"{type(exc).__name__}: {exc}"
        line.update(success=truth(world, name, task, lay), seconds=round(world.now() - start))
        world.close()
        done.append(line)
        write_rows(folder, "sim", done)
        print(f"trial {i}/{plan['n']}: {'success' if line['success'] else 'FAILED'} in {line['seconds']} s" + (f" ({line['error']})" if line["error"] else ""))
    print(f"simulation: {sum(d['success'] for d in done)} of {len(done)}")


def waiting(done: list[dict]) -> dict | None:
    return next((d for d in done if d["success"] is None), None)


def next_trial(a) -> tuple[Path, dict, int, list[dict]]:
    folder, plan = load(a.folder)
    done = rows(folder, "real")
    if pending := waiting(done):
        raise SystemExit(f"trial {pending['trial']} has not been judged yet: python tools/trials.py judge {a.folder} yes|no")
    if len(done) >= plan["n"]:
        raise SystemExit(f"all {plan['n']} trials are done: python tools/trials.py report {a.folder}")
    return folder, plan, len(done) + 1, done


DIM, BUSY = 38.0, 0.8       # the mat this dark (lightness, 0-100) where a thing goes: turn a lamp there. Recognition worked at 45 and more. Load per core above which the arm may stutter


def warnings(robot: Robot, layouts: list[dict], image) -> list[str]:
    """What could spoil the coming trials, seen from here: spots of the mat that are too dark, a computer that is busy with something else."""
    out = []
    _, mat = _smooth_lab(image)
    for i, lay in enumerate(layouts, 1):
        for key in ("cube", "plate", "box", "peg", "flat", "tall"):
            if key in lay:
                u, v = np.round(robot.cam.project([[*robot.cam.from_robot(lay[key]), 0.0]])[0]).astype(int)
                light = float(mat[np.clip(v, 0, mat.shape[0] - 1), np.clip(u, 0, mat.shape[1] - 1), 0]) / 2.55
                if light < DIM:
                    out.append(f"dim where the {CALLED.get(key, key)} of trial {i} goes (lightness {light:.0f}, wanted {DIM:.0f}): turn a lamp there")
    load, cores = os.getloadavg()[0], os.cpu_count() or 1
    if load > BUSY * cores:
        out.append(f"this computer is busy (load {load:.0f} on {cores} cores): other programs may make the arm stutter")
    return out


class _Mute:
    """Standard output that may go away. The trial belongs to the record, not to whoever started it: on 2026-12-30 a restarted helper page closed the pipe and the next line printed broke off a scored trial."""

    def __init__(self, stream):
        self.stream = stream

    def write(self, text):
        try:
            self.stream.write(text)
        except (OSError, ValueError):
            pass
        return len(text)

    def flush(self):
        try:
            self.stream.flush()
        except (OSError, ValueError):
            pass

    def __getattr__(self, name):
        return getattr(self.stream, name)


def show_next(a):
    folder, plan, i, _ = next_trial(a)
    check_frozen(plan)
    name, task = plan["task"], load_yaml(f"config/tasks/{plan['task']}.yaml")
    robot, _, _ = real_robot()
    path, image = folder / f"{i:02d}_place.jpg", robot.arm.frame("top")[0]
    cv2.imwrite(str(path), picture(robot, name, task, plan["layouts"][i - 1], image), [cv2.IMWRITE_JPEG_QUALITY, 90])
    for text in warnings(robot, plan["layouts"], image) if i == 1 else []:
        print(f"note: {text}")
    print(f"trial {i} of {plan['n']}: put the things where {path.relative_to(ROOT)} shows, take your hands away, then run\n"
          f"  python tools/trials.py go {a.folder}")


def go(a):
    folder, plan, i, done = next_trial(a)
    check_frozen(plan)
    if not record.committed(folder / "plan.json"):
        raise SystemExit("commit the plan before the first trial, so that it is fixed in advance")
    name, task = plan["task"], load_yaml(f"config/tasks/{plan['task']}.yaml")
    robot, table, real = real_robot()
    if not real:
        print("note: the service is simulated; this does not count as a real-arm result")
    if real:
        task = as_on_the_arm(name, task)
    robot.start()
    if not robot.at_rest():
        raise SystemExit("fold the arm first: python -m gso101.service rest")
    lay = plan["layouts"][i - 1]
    seen = observe(robot, name, task, robot.snap(robot.rig["arm_shadow_mm"]))
    if wrong := differences(name, lay, seen):
        raise SystemExit("not started, the layout differs from the plan:\n  " + "\n  ".join(wrong))
    place = folder / f"{i:02d}"
    line = {"trial": i, "started": datetime.now().isoformat(timespec="seconds"), "judged_by": "person", "placed": seen,
            "program": "broke off", "success": None, "error": None, "note": "", "real_arm": bool(real),
            "calibration": record.calibration(table)["sha256"][:12]}
    done.append(line)
    write_rows(folder, "real", done)                        # from here on the trial counts, whatever happens
    record.write(place, brain=LocalBrain(), rig=robot.rig, task=task, table=table, sim=not real, trial=i, plan=folder.name)
    start, sys.stdout = time.monotonic(), _Mute(sys.stdout)
    try:
        with Film(place) if real else _no_film():
            line["program"] = attempt(robot, name, task, place)
    except Exception as exc:
        line["error"] = f"{type(exc).__name__}: {exc}"
    except KeyboardInterrupt:
        line["error"] = "stopped by hand"
    finally:
        line.update(seconds=round(time.monotonic() - start), films=films(place))
        write_rows(folder, "real", done)
    print(f"trial {i}: the program says {line['program']}" + (f" ({line['error']})" if line["error"] else "") +
          f"\ncriterion: {plan['criterion']}\nwas it met?  python tools/trials.py judge {a.folder} yes|no [--note ...]")


def _no_film():
    from contextlib import nullcontext
    return nullcontext()


def judge(a):
    folder, plan = load(a.folder)
    done = rows(folder, "real")
    line = waiting(done)
    if line is None:
        raise SystemExit("no trial is waiting to be judged")
    line.update(success=a.verdict == "yes", note=a.note)
    write_rows(folder, "real", done)
    good = sum(d["success"] for d in done)
    print(f"trial {line['trial']}: {'success' if line['success'] else 'failure'} recorded; {good} of {len(done)} so far, {plan['n'] - len(done)} to go")


def report_text(folder: Path, plan: dict) -> str:
    sim, real = rows(folder, "sim"), [d for d in rows(folder, "real") if d["success"] is not None]
    earlier = [p.parent.name for p in folder.parent.glob("*/plan.json") if p.parent != folder and p.parent.name < folder.name
               and json.loads(p.read_text(encoding="utf-8"))["commit"] == plan["commit"] and (p.parent / "real.jsonl").exists()]
    score = lambda got: f"{sum(d['success'] for d in got)} of {len(got)} ({100 * sum(d['success'] for d in got) / len(got):.0f} %)" if got else "not run"
    out = [f"# {plan['task']}: {plan['n']} random layouts", "",
           f"- Criterion, fixed before the first trial: {plan['criterion']}",
           f"- Code: commit `{plan['commit']}`; layouts drawn with seed {plan['seed']} ({plan['created']})" + (f", {plan['drawing']}" if plan.get("drawing") else ""),
           f"- Decisions: {plan['decisions']}",
           f"- Real arm: **{score(real)}**{'' if len(real) == plan['n'] or not real else f', {plan['n'] - len(real)} trials still to run'}"
           + ("" if all(d.get("real_arm", True) for d in real) else " (NOT the real arm: a simulated service was used)"),
           f"- Simulation, same layouts: {score(sim)}",
           *([f"- Calibration files used on the arm: {', '.join(sorted(used))}" + (" (it changed during the batch)" if len(used) > 1 else "")]
             if (used := {d["calibration"] for d in real if d.get("calibration")}) else []),
           *([f"- Real batches of this code before this one: {len(earlier)}" + (" (so this is the first try of this version on the arm)" if not earlier else "")] if real else []),
           "", "| # | simulation | real arm | program said | s | note |", "|---|---|---|---|---|---|"]
    mark = lambda d: "–" if d is None else "yes" if d["success"] else "**no**"
    for i in range(1, plan["n"] + 1):
        s = next((d for d in sim if d["trial"] == i), None)
        r = next((d for d in real if d["trial"] == i), None)
        note = "; ".join(x for x in ((r or {}).get("note"), (r or {}).get("error")) if x)
        out.append(f"| {i} | {mark(s)} | {mark(r)} | {(r or {}).get('program', '–')} | {(r or {}).get('seconds', '–')} | {note} |")
    return "\n".join(out) + "\n"


def report(a):
    folder, plan = load(a.folder)
    text = report_text(folder, plan)
    (folder / "report.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    s = sub.add_parser("plan")
    s.add_argument("--task", choices=CRITERIA, required=True)
    s.add_argument("--n", type=int, default=10)
    s.add_argument("--seed", type=int, help="default: drawn at random and recorded")
    s.add_argument("--sim", action="store_true", help="draw for the simulated desk (no calibration of yours needed)")
    s.add_argument("--allow-changes", action="store_true", help="development only: the plan does not name a clean version")
    for name in ("sim", "next", "go", "judge", "report"):
        s = sub.add_parser(name)
        s.add_argument("folder")
        if name == "sim":
            s.add_argument("--allow-changes", action="store_true", help="development only")
        if name == "judge":
            s.add_argument("verdict", choices=["yes", "no"])
            s.add_argument("--note", default="")
    a = p.parse_args()
    {"plan": make_plan, "sim": run_sim, "next": show_next, "go": go, "judge": judge, "report": report}[a.what](a)


if __name__ == "__main__":
    main()
