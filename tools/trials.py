"""Scored trials to publish: random starting layouts drawn in advance, a frozen version of the code, every trial kept.

  python tools/trials.py plan --task cube_plate --n 10    draw the layouts and fix the criterion (commit the code first)
  python tools/trials.py show results/<folder>            all layouts in one picture (plan makes one too)
  python tools/trials.py sim results/<folder> --jobs 4    all of them in simulation; --harder: closer to a real arm (see HARDER)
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
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from gso101 import reach, record  # noqa: E402
from gso101.brain import LocalBrain  # noqa: E402
from gso101.config import NOMINAL_CALIBRATION, ROOT, MissingSetting, joint_limits, load_calibration, load_rig, load_yaml, setting, sim_rig, sizes_measured, table_path, wrist_checked  # noqa: E402
from gso101.film import Film  # noqa: E402
from gso101.kinematics import PAN_AXIS_X, Unreachable, grasp_point  # noqa: E402
from gso101.motion import Executor, MotionFault  # noqa: E402
from gso101.rings import Parts, PartsView, look_at_parts  # noqa: E402
from gso101.safety import SafetyError  # noqa: E402
from gso101.service import RemoteArm  # noqa: E402
from gso101.skills import Robot, SkillError  # noqa: E402
from gso101.slots import BoxView, Slots, at, look_at_box, other, polar as distance  # noqa: E402
from gso101.stack import Stacker  # noqa: E402
from gso101.stack_task import LocalStackBrain, StackRunner  # noqa: E402
from gso101.swap import Swapper  # noqa: E402
from gso101.swap_keep import Keeper  # noqa: E402
from gso101.swap_task import LocalSwapBrain, SwapRunner  # noqa: E402
from gso101.table import Table, TableCamera  # noqa: E402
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
APART = 70.0                        # middles of the post and the rings at least this far apart, mm
BESIDE = 55.0                       # the middle of the cube at least this far outside the plate's rim, mm: the open fingers come down around it
ELSEWHERE = 30.0                    # an overhead camera this many mm from where the plan has it is another desk's, or was moved
SPACED = 0.6                        # two spots drawn for the same thing are at least this far apart, in widths of a piece (see spread)
# sim --harder: a gripper that tires, a clamped base that gives a little, joints as sticky as recorded on the real arm (sim/world.py); besides, for every layout anew, weights and friction at random, the photo PHOTO_OFF mm
# off in some direction and, where it is used, the wrist camera about EYE_OFF degrees askew
HARDER, PHOTO_OFF, EYE_OFF = dict(grip_torque=0.35, tires_after=1.7, base_give=0.2, stiff=0.29), 2.5, 1.2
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


# with the hand allowed to lean out (workspace.far_mm): spread over everything the arm reaches
def places(robot: Robot, half: float, high: float) -> np.ndarray:
    """The whole desk where a thing this big can stand, also if the person puts it NEAR_MM off: within the arm's reach, seen whole by the overhead camera, not
    hidden by the folded arm and not where the hand comes down. Whether the program manages it there is not asked. Rows of (mm from the turning axis, degrees left, cm2)."""
    from sim.anywhere import free
    most, step, out = min(90.0, *np.abs(robot.kin.limits[0])), 2.5, []
    for r in np.arange(reach.NEAREST + 5.0, robot.env.far - 10.0 - NEAR_MM, 10.0):
        for b in np.arange(-most + step / 2, most, step):
            if free(robot, at(r, b), half + NEAR_MM, high):
                out.append((r, b, r * np.radians(step) * 10.0 / 100.0))
    return np.array(out)


def pieces(spots: np.ndarray, n: int) -> list[np.ndarray]:
    """That area cut into n pieces of the same size: a nearer and a farther half, each from left to right."""
    spots = spots[np.argsort(spots[:, 0], kind="stable")]
    near_half, out = np.cumsum(spots[:, 2]) / spots[:, 2].sum() <= (n // 2) / n, []
    for part, m in ((spots[near_half], n // 2), (spots[~near_half], n - n // 2)):
        if m:
            part = part[np.argsort(-part[:, 1], kind="stable")]
            share = (np.cumsum(part[:, 2]) - part[:, 2] / 2) / part[:, 2].sum()
            out += [part[(share >= k / m) & (share < (k + 1) / m)] for k in range(m)]
    return out


def spread(rng, n: int, robot: Robot, half: float, high: float) -> np.ndarray:
    """n random spots for one thing (arm coordinates): one in each of n pieces, all the same size, of the desk it can stand on, and no two of them close together."""
    from sim.anywhere import free
    spots, out = places(robot, half, high), []
    cut, least = pieces(spots, n), SPACED * np.sqrt(100 * spots[:, 2].sum() / n)
    while len(out) < n:
        piece = cut[len(out)]
        for _ in range(60):
            r, b, _ = piece[rng.choice(len(piece), p=piece[:, 2] / piece[:, 2].sum())]
            xy = at(r + rng.uniform(-5, 5), b + rng.uniform(-1.25, 1.25))
            if free(robot, xy, half + NEAR_MM, high) and all(np.hypot(*(xy - o)) >= least for o in out):
                out.append(xy)
                break
        else:
            out = []                                        # the earlier ones leave no room here
    return np.array(out)


def headings(rng, n: int, most: float = 90.0) -> list[float]:
    """How far the box (or the cube: most 45) is turned from pointing at the arm, for each piece: evenly from -most to most degrees, a large and a small angle by turns, so that both come near and far, left and right."""
    edges = np.linspace(-most, most, n + 1)
    turns = sorted((float(rng.uniform(a, b)) for a, b in zip(edges[:-1], edges[1:])), key=abs)
    small, large, first = list(rng.permutation(turns[:n // 2])), list(rng.permutation(turns[n // 2:])), int(rng.integers(2))
    out = []
    for k in range(n):
        across, outer = (k, 0) if k < n // 2 else (k - n // 2, 1)
        wanted, rest = (large, small) if (across + outer + first) % 2 == 0 else (small, large)
        out.append(float((wanted or rest).pop()))
    return out


def footprint(name: str, robot: Robot, task: dict) -> tuple[float, float]:
    """Of the thing a layout is named after (MAIN): half across, whichever way it is turned, and height; mm."""
    if name == "cube_plate":
        size = task["objects"]["cube"]["shape"]["size_mm"]
        return float(np.hypot(*size[:2])) / 2, float(size[2])
    if name == "slot_swap":
        geo = Slots.from_task(task)
        return float(np.hypot(*geo.box[:2])) / 2, geo.box[2] + geo.proud
    return 20.0, Parts.from_task(task).top


def cubes_everywhere(rng, n: int, robot: Robot, task: dict) -> list[dict]:
    """The cube spread like that and turned evenly (it looks the same every 90 degrees), and likewise the plate; which of these spots make up one layout is random too."""
    plate = task["objects"]["plate"]["shape"]
    radius = plate["diameter_mm"] / 2
    while True:
        cubes, plates, out = spread(rng, n, robot, *footprint("cube_plate", robot, task)), list(spread(rng, n, robot, radius, plate["height_mm"])), []
        for xy, turn in zip(cubes, headings(rng, n, 45.0)):
            k = next((k for k in rng.permutation(len(plates)) if np.hypot(*(xy - plates[k])) >= radius + BESIDE), None)
            if k is None:
                break                                       # what is left does not go together: start over
            out.append({"cube": xy.round(1).tolist(), "yaw": round((float(distance(xy)[1]) + turn + 45) % 90 - 45, 1), "plate": plates.pop(k).round(1).tolist()})
        if len(out) == n:
            return [out[i] for i in rng.permutation(n)]


def boxes_everywhere(rng, n: int, robot: Robot, task: dict) -> list[dict]:
    spots = spread(rng, n, robot, *footprint("slot_swap", robot, task))
    bars, out = rng.permutation((["left", "right"] * n)[:n]), []
    for xy, turn, bar in zip(spots, headings(rng, n), bars):
        out.append({"box": xy.round(1).tolist(), "yaw": round((float(distance(xy)[1]) + turn + 180) % 360 - 180, 1), "bar": str(bar)})
    return [out[i] for i in rng.permutation(n)]


def rings_everywhere(rng, n: int, robot: Robot, task: dict) -> list[dict]:
    """The post spread like that, and likewise each of the rings; which of these spots make up one layout is random too."""
    hand = Stacker(robot, task)
    names = ("peg", *hand.parts.order)

    def fits(*spots):
        if min(np.hypot(*(a - b)) for i, a in enumerate(spots) for b in spots[:i]) < APART + NEAR_MM:
            return False
        return not any(hand._in_the_way(PartsView(spots[0] + s, (), {k: p + s for k, p in zip(names[1:], spots[1:])})) for s in np.array(AROUND) * NEAR_MM)

    while True:
        post, *rings = (list(spread(rng, n, robot, *footprint("ring_stack", robot, task))) for _ in names)
        out = []
        for peg in post:
            left = [(i, j) for i in range(len(rings[0])) for j in range(len(rings[1]))]
            pair = next((left[k] for k in rng.permutation(len(left)) if fits(peg, rings[0][left[k][0]], rings[1][left[k][1]])), None)
            if pair is None:
                break                                       # what is left does not go together: start over
            out.append(dict(zip(names, (p.round(1).tolist() for p in (peg, *(r.pop(k) for r, k in zip(rings, pair)))))))
        if len(out) == n:
            return [out[i] for i in rng.permutation(n)]


def leans_out(robot: Robot) -> bool:
    return robot.env.far > robot.env.ws["radius_mm"][1]


def described(name: str, lay: dict) -> str:
    """Where the things of a layout stand, in words; WORDS says how to read them."""
    def where(p):
        r, b = distance(p)
        return f"{r / 10:.0f} cm at {abs(b):.0f}° {'left' if b > 0 else 'right'}"

    def turned(p, every):
        t = (lay["yaw"] - distance(p)[1] + every / 2) % every - every / 2
        return f"turned {abs(t):.0f}° {'counterclockwise' if t > 0 else 'clockwise'}"
    if name == "slot_swap":
        return f"box {where(lay['box'])}, {turned(lay['box'], 180)}, bar in its {lay['bar']} slot"
    return ", ".join(f"{CALLED.get(k, k)} {where(lay[k])}" + (f", {turned(lay[k], 90)}" if k == "cube" else "") for k in ("cube", "plate", "peg", "flat", "tall") if k in lay)


WORDS = ("distances from the turning axis of the base, left and right as seen from the arm, 0° straight ahead; turned: seen from above, from where the long side of the box "
         "(or a face of the cube) points at the arm")


def cube_layout(rng, robot: Robot, task: dict, side: int = 0) -> dict:
    cube, plate = task["objects"]["cube"], task["objects"]["plate"]
    radius, hidden = plate["shape"]["diameter_mm"] / 2, robot.rig["arm_shadow_mm"]
    while True:
        at, onto, yaw = (rng.uniform(150, 240), rng.uniform(-60, 60)), polar(rng.uniform(170, 240), rng.uniform(-75, 75)), rng.uniform(-45, 45)
        at = polar(at[0], side * abs(at[1]) if side else at[1])
        if np.hypot(*(at - onto)) < radius + BESIDE or near(hidden, at, 30) or near(hidden, onto, 10):
            continue
        def check(shift, turn):
            return (robot.env.allows_target(*(at + shift)) and robot.env.allows_target(*(onto + shift))
                    and reachable(robot, cube, at + shift, float(yaw) + turn, onto + shift, plate["support"]["height_mm"]))

        if anywhere_close(check, turns=True):
            return {"cube": at.round(1).tolist(), "yaw": round(float(yaw), 1), "plate": onto.round(1).tolist()}


def as_on_the_arm(name: str, task: dict, rig: dict | None = None) -> dict:
    """The task as the real arm runs it: the wrist turns one way only until its camera cable has been checked on the other."""
    if name == "slot_swap" and not wrist_checked(task, rig or {}):
        task["wrist_sides"] = [1]
    return task


def in_view_from_rest(hand: Swapper, x: float, y: float, yaw: float, bar: str) -> bool:
    """The person places the box and the photo is taken with the arm folded, then raised: the box must be seen past the
    folded gripper and not be swept when the hand lifts."""
    return hand.seen_past_arm(BoxView(None, np.array([x, y]), yaw, yaw, bar), 10)


def rule(name: str, n: int, robot: Robot) -> str:
    """How draw_layouts spreads them, for the record."""
    main = CALLED.get(MAIN[name], MAIN[name])
    if not leans_out(robot):
        return f"random, half of them with the {main} on the arm's left and half on its right, in random order"
    return (f"spread evenly over all of the desk that the arm reaches and the overhead camera shows: that area cut into {n} pieces of the same size, near and far, from left to right, and one random spot for the "
            f"{main} in each, " + {"cube_plate": "headings evenly from -45 to 45 degrees with a large and a small one by turns, likewise for the plate",
                                   "slot_swap": "headings evenly from -90 to 90 degrees with a large and a small one by turns", "ring_stack": "likewise for each ring"}[name]
            + ", in random order. Whether the program manages it there was not asked")


def draw_layouts(name: str, n: int, seed: int, robot: Robot, task: dict) -> list[dict]:
    from sim.stack import layout as ring_layout          # the simulator's own way of drawing layouts: the same area and checks
    from sim.swap import layout as box_layout
    rng, out = np.random.default_rng(seed), []
    if leans_out(robot):
        return {"cube_plate": cubes_everywhere, "slot_swap": boxes_everywhere, "ring_stack": rings_everywhere}[name](rng, n, robot, task)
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
def open_sim(name: str, task: dict, plan: dict, rng=None):
    """A fresh simulated bench for one trial of the plan: (world, robot). With rng the harder one."""
    how = {} if rng is None else {**HARDER, "seed": int(rng.integers(10**6)), **{
        "cube_plate": lambda: dict(grip_friction=rng.uniform(0.35, 0.6)), "slot_swap": lambda: dict(box_g=rng.uniform(20, 50), desk=rng.uniform(0.25, 0.6)),
        "ring_stack": lambda: dict(friction=rng.uniform(0.2, 0.4), desk=rng.uniform(0.3, 0.6), density=rng.uniform(450, 800), grip_friction=rng.uniform(0.35, 0.6))}[name]()}
    world, robot = _bench(name, task, plan.get("far_mm") or 0.0, **how)
    if plan.get("camera"):
        hang_alike(world, robot, plan["camera"])
    if rng is not None and name != "cube_plate":
        eye = robot.rig["cameras"]["wrist"]["hand_eye"]
        askew = cv2.Rodrigues(np.radians(rng.normal(0, EYE_OFF, 3)))[0] @ cv2.Rodrigues(np.array(eye["turn"], float))[0]
        eye["turn"] = cv2.Rodrigues(askew)[0].ravel().tolist()
    return world, robot


def hang_alike(world, robot: Robot, real: dict):
    """Hang the simulated overhead camera where the real one hung when the layouts were drawn: some of them lie at the edge of its picture. The simulated calibration keeps the error it has."""
    was, new = robot.cam, TableCamera(real["K"], real["dist"], real["R"], real["t"], real["size"])
    desk = np.array([[x, y, 0.0] for x in range(140, 421, 40) for y in range(-240, 241, 40)])
    seen = was.to_robot(was.to_table(TableCamera(world.K, world.dist, world.R, world.t, was.size).project(desk)))
    new.correction = np.linalg.lstsq(np.c_[desk[:, :2], np.ones(len(desk))], seen, rcond=None)[0].T
    world.hang(new.K, new.dist, new.R, new.t)
    robot.cam = robot.table.camera = new


def _bench(name: str, task: dict, far_mm: float, **how):
    if name == "slot_swap":
        from sim.swap import bench
        return bench(task, box=(620.0, 0.0, 0.0), far_mm=far_mm, **how)      # out of the way until it is put where the plan says
    if name == "ring_stack":
        from sim.stack import bench
        return bench(task, far_mm=far_mm, **how)
    from sim.rehearse import ZERO_ERROR
    from sim.world import SimWorld
    rig = sim_rig()
    rig["workspace"]["far_mm"] = far_mm
    world = SimWorld(cube=(250, 80, 20), plate=(235, -100), cube_size=task["objects"]["cube"]["shape"]["size_mm"][0], offset_deg=ZERO_ERROR, **how)
    arm = Executor(world, rig, joint_limits(NOMINAL_CALIBRATION, rig["arm"]["drive_margin_deg"]))
    return world, Robot(arm, rig, joint_limits(NOMINAL_CALIBRATION, rig["arm"]["plan_margin_deg"]), Table.load(ROOT / "tests" / "data" / "sim_table.json"))


def planning_robot(sim: bool, far_mm: float = 0.0) -> tuple[Robot, Path | None]:
    """To draw layouts: the calibration files are enough, nothing is opened or moved. far_mm only counts in simulation; the real rig has its own."""
    if sim:
        rig = sim_rig()
        rig["workspace"]["far_mm"] = far_mm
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
def observe(robot: Robot, name: str, task: dict, scene, lay: dict | None = None) -> dict:
    """What the photo shows. lay is the layout asked for: a box lying crosswise could be read either way round, its slots are then named as in the plan."""
    spot = lambda p: None if p is None else [round(float(v), 1) for v in p]
    if name == "cube_plate":
        cube, plate = (scene.find(k, task["objects"][k]) for k in ("cube", "plate"))
        return {"cube": spot(cube and robot.cam.to_robot(cube.xy_mm)), "yaw": cube and round(float(cube.yaw_deg), 1),
                "plate": spot(plate and robot.cam.to_robot(plate.xy_mm))}
    if name == "slot_swap":
        view = look_at_box(scene, task, lay and lay["yaw"])
        seen = {"box": spot(view and view.xy_mm), "yaw": view and round(float(view.yaw_deg), 1), "bar": view and view.bar}
        if view and view.bar is None and Keeper(robot, task).far_out(view):
            seen["unsure"] = view.note                          # no reason to refuse: the program brings the box nearer and looks again
        return seen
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
        if seen["bar"] != planned["bar"] and not seen.get("unsure"):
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


def overview(robot: Robot, name: str, task: dict, layouts: list[dict], image) -> np.ndarray:
    """All layouts of a plan on one picture of the desk, numbered. With the far reach also the pieces of desk, all of the same size, from which the main thing (cube, box or post) was drawn, one spot in each."""
    img, cam = image.copy(), robot.cam
    ink, dark, orange, blue = (255, 255, 255), (25, 25, 25), (0, 150, 255), (255, 200, 110)
    pixels = lambda points: np.round(cam.project([[*cam.from_robot(p), 0.0] for p in points])).astype(np.int32)
    circle = lambda centre, across: [np.array(centre) + across / 2 * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 48, endpoint=False)]

    def block(centre, long, wide, yaw, aside=0.0):
        a = np.radians(yaw)
        turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        return [turn @ (np.array([long, wide]) / 2 * s + [0.0, aside]) + centre for s in ((1, 1), (1, -1), (-1, -1), (-1, 1))]

    def outline(points, colour=ink, thick=2):
        cv2.polylines(img, [pixels(points)], True, dark, thick + 2, cv2.LINE_AA)
        cv2.polylines(img, [pixels(points)], True, colour, thick, cv2.LINE_AA)

    def write(text, middle, size, colour=ink):
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, size, 2)
        x, y = int(np.clip(middle[0] - w / 2, 4, img.shape[1] - w - 4)), int(np.clip(middle[1] + h / 2, h + 4, img.shape[0] - 6))
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, size, dark, 6, cv2.LINE_AA)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, size, colour, 2, cv2.LINE_AA)

    if leans_out(robot):
        cut, tint = [], img.copy()
        for k, piece in enumerate(pieces(places(robot, *footprint(name, robot, task)), len(layouts))):
            shade = cv2.cvtColor(np.uint8([[[(100 + 100 * (k * 0.618 % 1)) % 180, 140, 240]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()          # from blue through red to orange: the mat is green
            mask = np.zeros(img.shape[:2], np.uint8)
            for r, b, _ in piece:
                cv2.fillPoly(mask, [pixels([at(r + dr, b + db) for dr, db in ((-5, -1.25), (5, -1.25), (5, 1.25), (-5, 1.25))])], 255)
            tint[mask > 0] = shade
            cut += cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        img = cv2.addWeighted(tint, 0.35, img, 0.65, 0)
        cv2.polylines(img, cut, True, (235, 235, 235), 1, cv2.LINE_AA)

    # what goes with the main thing first, with its number where no other number is; the main things on top
    main, beside, shapes = [pixels([lay[MAIN[name]]])[0] for lay in layouts], [], []
    if name == "cube_plate":
        shapes = [(i, lay["plate"], task["objects"]["plate"]["shape"]["diameter_mm"], blue) for i, lay in enumerate(layouts, 1)]
    elif name == "ring_stack":
        parts = Parts.from_task(task)
        shapes = [(i, lay[n], parts.rings[n].outer, colour) for n, colour in (("flat", blue), ("tall", orange)) for i, lay in enumerate(layouts, 1)]
    for i, centre, across, colour in shapes:
        outline(circle(centre, across), colour)
        rim = pixels(circle(centre, across + 24 if across < 60 else across - 26))
        spot = max(rim, key=lambda p: min(float(np.hypot(*(p - q))) for q in [*main, *beside]) + (0 if 20 < p[1] < img.shape[0] - 20 else -1000))
        beside.append(spot)
        write(str(i), spot, 0.6, colour)
    for i, lay in enumerate(layouts, 1):
        if name == "cube_plate":
            size = task["objects"]["cube"]["shape"]["size_mm"]
            cv2.fillPoly(img, [pixels(block(lay["cube"], size[0], size[1], lay["yaw"]))], (0, 120, 225), cv2.LINE_AA)
            outline(block(lay["cube"], size[0], size[1], lay["yaw"]))
        elif name == "slot_swap":
            geo = Slots.from_task(task)
            outline(block(lay["box"], geo.box[0], geo.box[1], lay["yaw"]))
            for side in ("left", "right"):
                cv2.fillPoly(img, [pixels(block(lay["box"], geo.slot[0], geo.slot[1], lay["yaw"], geo.y(side)))], orange if side == lay["bar"] else (225, 225, 225), cv2.LINE_AA)
        else:
            outline(circle(lay["peg"], parts.base), ink, 3)
        write(str(i), main[i - 1], 0.75)
    said = {"cube_plate": "orange: the cube, blue: the plate", "slot_swap": "orange: the slot the bar starts in", "ring_stack": "white: the post, blue: the flat ring, orange: the tall ring"}[name]
    for y, text, size in ((34, f"{len(layouts)} layouts of {name}", 0.9), (64, f"number: the trial   {said}", 0.6)):
        cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_DUPLEX, size, dark, 5, cv2.LINE_AA)
        cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_DUPLEX, size, ink, 1 if size < 0.8 else 2, cv2.LINE_AA)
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
    status = run.run(14)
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


def short(path: Path) -> Path:
    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else path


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


def desk(plan: dict, photo: str | None = None) -> tuple[Robot, np.ndarray]:
    """What the layouts of a plan are drawn on: (robot, picture). For the real desk a fresh photo of it, for a simulated one the simulated desk, and a plain
    green one where there is no camera; a plan made on somebody else's desk (or before the camera was moved) is seen through the camera it names."""
    far, real = plan.get("far_mm") or 0.0, plan.get("drawn_for") == "real desk"
    robot, camera = planning_robot(True, far)[0], plan.get("camera")
    if real:
        try:
            own = planning_robot(False)[0]
        except (OSError, ValueError, KeyError, MissingSetting):          # no desk of one's own here
            own = None
        then = camera and TableCamera(camera["K"], camera["dist"], camera["R"], camera["t"], camera["size"])
        real = own is not None and (then is None or np.linalg.norm(own.cam.centre - then.centre) < ELSEWHERE)
        if real:
            robot = own
        elif then is None:
            raise SystemExit("this plan is for a real desk that is not calibrated here")
        else:
            robot.cam = robot.table.camera = then
    w, h = robot.cam.size
    if photo:
        image = cv2.imread(photo)
        if image is None or image.shape[:2] != (h, w):
            raise SystemExit(f"{photo} is not a picture of {w}x{h} pixels")
        return robot, image
    if real or camera:
        from tools.calibrate import desk_photo
        return robot, desk_photo(robot.rig, robot.cam, take=real)
    from sim.world import SimWorld
    world = SimWorld(cube=(900, 0, 20), plate=(900, -300))                 # both out of sight
    try:
        return robot, world.frame("top")[0]
    finally:
        world.close()


def draw_all(folder: Path, plan: dict, photo: str | None = None) -> Path:
    robot, image = desk(plan, photo)
    path, task = folder / "layouts.jpg", load_yaml(f"config/tasks/{plan['task']}.yaml")
    cv2.imwrite(str(path), overview(robot, plan["task"], task, plan["layouts"], image), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return path


# ---- commands ----
def show(a):
    folder, plan = load(a.folder)
    print(f"all {plan['n']} layouts: {short(draw_all(folder, plan, a.photo))}")
    for i, lay in enumerate(plan["layouts"], 1):
        print(f"  {i:2d}  {described(plan['task'], lay)}")
    print(f"({WORDS})")


def make_plan(a):
    task = load_yaml(f"config/tasks/{a.task}.yaml")
    code = record.code_version()
    if (code["commit"] is None or code["changed"]) and not a.allow_changes:
        raise SystemExit(f"commit the code first (changed: {', '.join(code['changed'] or ['no git repository'])})")
    if not a.sim and not sizes_measured(a.task, task, load_rig()):
        raise SystemExit(f"config/tasks/{a.task}.yaml: measure your objects, then set measured: true")
    robot, table = planning_robot(a.sim, a.far)
    if not a.sim:
        task = as_on_the_arm(a.task, task, robot.rig)
    if leans_out(robot) and not a.sim and task.get("wrist_sides") == [1]:
        raise SystemExit("the leaning hand turns the wrist to -90 degrees: check the camera cable there with the power off, then set wrist_checked: true in config/rig.local.yaml")
    seed = secrets.randbelow(10**6) if a.seed is None else a.seed
    plan = {"task": a.task, "n": a.n, "seed": seed, "created": datetime.now().isoformat(timespec="seconds"), "commit": code["commit"],
            "criterion": CRITERIA[a.task], "drawing": rule(a.task, a.n, robot), "far_mm": robot.rig["workspace"].get("far_mm") or 0.0,
            "decisions": "fixed rules, no neural network", "drawn_for": "simulation" if a.sim else "real desk",
            "calibration": record.calibration(table) if table else None,
            "camera": None if a.sim else {k: v for k, v in robot.cam.to_dict().items() if k in ("K", "dist", "R", "t", "size")},
            "layouts": draw_layouts(a.task, a.n, seed, robot, task)}
    folder = RESULTS / f"{datetime.now():%Y%m%d_%H%M%S}_{a.task}"
    folder.mkdir(parents=True)
    (folder / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{a.n} layouts drawn with seed {seed} for {a.task}, code {(code['commit'] or 'uncommitted')[:7]}: {short(folder)}")
    print(f"criterion: {CRITERIA[a.task]}")
    print(f"all of them in one picture: {short(draw_all(folder, plan))}")
    print(f"fix it in the history before the first trial:  git add {short(folder)} && git commit -m 'trial plan: {a.task}'")


def sim_trial(folder: Path, plan: dict, i: int, harder: bool = False) -> dict:
    """Layout i in simulation, on a bench of its own. Returns its line for the record."""
    name, lay, place = plan["task"], plan["layouts"][i - 1], folder / f"sim_{'harder_' * harder}{i:02d}"
    task, rng = load_yaml(f"config/tasks/{name}.yaml"), np.random.default_rng([plan["seed"], i]) if harder else None
    world, robot = open_sim(name, task, plan, rng)              # the arm starts folded, as on the real desk
    line = {"trial": i, "started": datetime.now().isoformat(timespec="seconds"), "judged_by": "simulator", "error": None}
    start = world.now()
    try:
        robot.start()
        put(world, robot, name, lay)                            # the layouts keep clear of the folded arm
        line["placed"] = observe(robot, name, task, robot.snap(robot.rig["arm_shadow_mm"]), lay)
        line["check_would_refuse"] = differences(name, lay, line["placed"])
        record.write(place, brain=LocalBrain(), rig=robot.rig, task=task, sim=True, trial=i)
        if harder:
            way = rng.uniform(0, 2 * np.pi)
            robot.cam.correction[:, 2] += PHOTO_OFF * np.array([np.cos(way), np.sin(way)])
        line["program"] = attempt(robot, name, task, place, say=lambda *_: None)
    except (SkillError, SafetyError, Unreachable, MotionFault) as exc:
        line["program"], line["error"] = "broke off", f"{type(exc).__name__}: {exc}"
    line.update(success=truth(world, name, task, lay), seconds=round(world.now() - start))
    world.close()
    return line


def run_sim(a):
    folder, plan = load(a.folder)
    check_frozen(plan, a.allow_changes)
    jobs, harder = getattr(a, "jobs", 1), getattr(a, "harder", False)
    kind = "sim_harder" if harder else "sim"
    done = rows(folder, kind)
    todo = [i for i in range(1, plan["n"] + 1) if i not in {d["trial"] for d in done}]

    def keep(line):
        done.append(line)
        done.sort(key=lambda d: d["trial"])
        write_rows(folder, kind, done)
        print(f"trial {line['trial']}/{plan['n']}: {'success' if line['success'] else 'FAILED'} in {line['seconds']} s" + (f" ({line['error']})" if line["error"] else ""), flush=True)

    if jobs > 1:
        with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
            for ready in as_completed([pool.submit(sim_trial, folder, plan, i, harder) for i in todo]):
                keep(ready.result())
    else:
        for i in todo:
            keep(sim_trial(folder, plan, i, harder))
    print(f"simulation{', harder' * harder}: {sum(d['success'] for d in done)} of {len(done)}")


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


def for_this_desk(plan: dict, real: bool) -> None:
    if real and plan.get("drawn_for") == "simulation":
        raise SystemExit(f"this plan was drawn for the simulated desk, whose camera hangs elsewhere. Draw one for yours: python tools/trials.py plan --task {plan['task']} --n {plan['n']}")


def show_next(a):
    folder, plan, i, _ = next_trial(a)
    check_frozen(plan)
    name, task = plan["task"], load_yaml(f"config/tasks/{plan['task']}.yaml")
    robot, _, real = real_robot()
    for_this_desk(plan, real)
    path, image = folder / f"{i:02d}_place.jpg", robot.arm.frame("top")[0]
    cv2.imwrite(str(path), picture(robot, name, task, plan["layouts"][i - 1], image), [cv2.IMWRITE_JPEG_QUALITY, 90])
    for text in warnings(robot, plan["layouts"], image) if i == 1 else []:
        print(f"note: {text}")
    print(f"trial {i} of {plan['n']}: {described(name, plan['layouts'][i - 1])}. Put the things where {path.relative_to(ROOT)} shows, take your hands away, then run\n"
          f"  python tools/trials.py go {a.folder}")


def go(a):
    folder, plan, i, done = next_trial(a)
    check_frozen(plan)
    if not record.committed(folder / "plan.json"):
        raise SystemExit("commit the plan before the first trial, so that it is fixed in advance")
    name, task = plan["task"], load_yaml(f"config/tasks/{plan['task']}.yaml")
    robot, table, real = real_robot()
    for_this_desk(plan, real)
    if not real:
        print("note: the service is simulated; this does not count as a real-arm result")
    if real:
        task = as_on_the_arm(name, task, robot.rig)
    if (plan.get("far_mm") or 0.0) != (robot.rig["workspace"].get("far_mm") or 0.0):
        raise SystemExit(f"the plan was drawn for workspace.far_mm {plan.get('far_mm') or 0:.0f}, the rig is set to {robot.rig['workspace'].get('far_mm') or 0:.0f}")
    if real and leans_out(robot) and "far" not in robot.table.report:
        raise SystemExit("the far part of the desk is not calibrated, out there photo and hand can be a centimetre apart: run tools/calibrate.py far first")
    robot.start()
    if not robot.at_rest():
        raise SystemExit("fold the arm first: python -m gso101.service rest")
    lay = plan["layouts"][i - 1]
    seen = observe(robot, name, task, robot.snap(robot.rig["arm_shadow_mm"]), lay)
    if wrong := differences(name, lay, seen):
        raise SystemExit("not started, the layout differs from the plan:\n  " + "\n  ".join(wrong))
    if seen.get("unsure"):
        print(f"note: from this far the photo cannot tell which slot the bar is in; it should be the {lay['bar']} one")
    place = folder / f"{i:02d}"
    line = {"trial": i, "started": datetime.now().isoformat(timespec="seconds"), "judged_by": "person", "placed": seen,
            "program": "broke off", "success": None, "error": None, "note": "", "real_arm": bool(real),
            "calibration": record.calibration(table)["sha256"][:12]}
    done.append(line)
    write_rows(folder, "real", done)                        # from here on the trial counts, whatever happens
    record.write(place, brain=LocalBrain(), rig=robot.rig, task=task, table=table, sim=not real, trial=i, plan=folder.name)
    start, sys.stdout = time.monotonic(), _Mute(sys.stdout)
    try:
        with Film(place) if real else _no_film(), record.Joints(robot.arm, place):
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
    sim, hard, real = rows(folder, "sim"), rows(folder, "sim_harder"), [d for d in rows(folder, "real") if d["success"] is not None]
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
           *([f"- Simulation, same layouts, harder (weights and friction at random, photo {PHOTO_OFF} mm off, a gripper that tires, a base that gives, joints as sticky as the real arm's): {score(hard)}"] if hard else []),
           *([f"- Calibration files used on the arm: {', '.join(sorted(used))}" + (" (it changed during the batch)" if len(used) > 1 else "")]
             if (used := {d["calibration"] for d in real if d.get("calibration")}) else []),
           *([f"- Real batches of this code before this one: {len(earlier)}" + (" (so this is the first try of this version on the arm)" if not earlier else "")] if real else []),
           "", f"| # | layout | simulation | {'harder | ' if hard else ''}real arm | program said on the arm | note |", f"|---|---|---|{'---|' if hard else ''}---|---|---|"]
    mark = lambda d: "–" if d is None else ("yes" if d["success"] else "**no**") + (f", {d['seconds']} s" if d.get("seconds") is not None else "")
    for i in range(1, plan["n"] + 1):
        s, h, r = (next((d for d in got if d["trial"] == i), None) for got in (sim, hard, real))
        note = "; ".join(x for x in ((r or {}).get("note"), (r or {}).get("error"), *(f"{what}: {d['error']}" for what, d in (("simulation", s), ("harder", h)) if d and d.get("error"))) if x)
        out.append(f"| {i} | {described(plan['task'], plan['layouts'][i - 1]) if plan.get('layouts') else '–'} | {mark(s)} | {f'{mark(h)} | ' if hard else ''}{mark(r)} | {(r or {}).get('program', '–')} | {note} |")
    return "\n".join([*out, "", WORDS[0].upper() + WORDS[1:] + "."]) + "\n"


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
    s.add_argument("--far", type=float, default=0.0, metavar="MM", help="with --sim: how far the hand may lean out, as workspace.far_mm (420 on a clamped base); layouts then cover all of that")
    s.add_argument("--allow-changes", action="store_true", help="development only: the plan does not name a clean version")
    for name in ("show", "sim", "next", "go", "judge", "report"):
        s = sub.add_parser(name)
        s.add_argument("folder")
        if name == "show":
            s.add_argument("--photo", help="draw on this picture from the overhead camera instead of taking one")
        if name == "sim":
            s.add_argument("--jobs", type=int, default=1, help="this many layouts at the same time (each needs about 2 GB)")
            s.add_argument("--harder", action="store_true", help="closer to a real arm: weights and friction at random, the photo a bit off, a gripper that tires, a base that gives, joints as sticky as the real arm's; recorded on its own")
            s.add_argument("--allow-changes", action="store_true", help="development only")
        if name == "judge":
            s.add_argument("verdict", choices=["yes", "no"])
            s.add_argument("--note", default="")
    a = p.parse_args()
    {"plan": make_plan, "show": show, "sim": run_sim, "next": show_next, "go": go, "judge": judge, "report": report}[a.what](a)


if __name__ == "__main__":
    main()
