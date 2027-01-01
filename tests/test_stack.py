"""Task 3: Tower of Hanoi, putting the two rings on the post."""
import copy
import dataclasses
import json
import sys
import threading

import cv2
import mujoco
import numpy as np
import pytest

from gso101 import aim, checks
from gso101.brain import BrainError, GeminiBrain
from gso101.cycles import cool_down, cycle, free_hand, run_cycles
from gso101.config import NOMINAL_CALIBRATION, ROOT, joint_limits, sim_rig, load_yaml
from gso101.kinematics import FIXED_FACE_X, PAN_AXIS_X, TIP_Z, Unreachable, grasp_point
from gso101.motion import MoveResult
from gso101.rings import Parts, PartsView, hole_depth, look_at_parts, merged, not_mat
from gso101.skills import Robot, SkillError
from gso101.stack import LEVEL, MATCH, PECKS, SWEEP, Stacker
from gso101.stack_task import GeminiStackBrain, LocalStackBrain, Photo, StackDecision, StackRunner, parse_stack, spot
from gso101.table import Table
from gso101.unstack import clear, grab, handle, shift, spread, take_off
from gso101.upright import Lying, Raiser, _survey, _things, _too_near, can_rise, fallen, tidy
from gso101.vision import Scene
from gso101.wrist import WristCam, anchored, ring_in_hand
from sim import watch
from sim.rings import RingWorld
from sim.stack import bench, layout, scatter, trial
from test_brain import fake_api  # noqa: F401

QUIET = dict(say=lambda *_: None)
SPOTS = {"peg": (215.0, 70.0), "flat": (235.0, -40.0), "tall": (190.0, -115.0)}
# what tools/calibrate_wrist.py solved on the authors' arm on 2026-12-29: it draws a held ring about 40 px from where it is
OFF_EYE = {"focal_px": 749.3, "centre_px": [632.4, 392.2], "distortion": 0.1346, "distortion2": -0.1081, "at_mm": [7.84, 75.94, -12.63], "turn": [-2.6368, -0.0056, -0.0162]}
# tests use fixed sizes so later config changes do not affect them. To check the configured sizes, use python -m sim.stack
PEG = {"base_mm": 39.5, "top_mm": 31, "base_height_mm": 15, "post_mm": 9, "post_height_mm": 40}
RINGS = {"flat": {"outer_mm": 35.5, "hole_mm": 10, "height_mm": 12}, "tall": {"outer_mm": 27, "hole_mm": 10, "height_mm": 37}}


@pytest.fixture(scope="session")
def rings_task():
    task = copy.deepcopy(load_yaml("config/tasks/ring_stack.yaml"))
    task["peg"] = dict(PEG)
    for n, sizes in RINGS.items():
        task["rings"][n].update(sizes)
    return task


@pytest.fixture
def rings_bench(rings_task):
    """The arm is already aside and the three objects are at spots. on lists the rings already on the post."""
    made = []

    def make(spots=SPOTS, on=(), **kw):
        world, robot = bench(rings_task, **kw)
        made.append(world)
        hand = Stacker(robot, rings_task)
        hand.aside()
        world.lay(peg=spots["peg"], **{n: "peg" if n in on else spots[n] for n in ("flat", "tall")})
        return world, robot, hand

    yield make
    for world in made:
        world.close()


class Says:
    """A model answering from a script. Coordinates not given are taken from local recognition."""
    name = "script"

    def __init__(self, on, action, ring="", ring_point=None, peg_point=None):
        self.answer = on, action, ring, ring_point, peg_point

    def decide(self, photo, scene, view, parts, task, history):
        on, action, ring, a, b = self.answer
        local = [photo.point(spot(scene, view, n, parts)) for n in (ring, None)] if ring in view.rings else [[500, 500]] * 2
        return StackDecision(seen="", on_peg=list(on), action=action, ring=ring, ring_point=a or local[0], peg_point=b or local[1], reason="test")


# ---- sizes ----
@pytest.mark.parametrize("part, key, value, why", [("flat", "hole_mm", 9, "cannot go on"), ("tall", "outer_mm", 12, "too close to the hole"), ("peg", "top_mm", 8, "base top diameter"), ("peg", "post_height_mm", 13, "too short")])
def test_sizes_that_cannot_be_right_are_refused(rings_task, part, key, value, why):
    task = copy.deepcopy(rings_task)
    (task["peg"] if part == "peg" else task["rings"][part])[key] = value
    with pytest.raises(ValueError, match=why):
        Parts.from_task(task)


def test_heights_when_everything_is_on(rings_task):
    parts = Parts.from_task(rings_task)
    assert parts.top == 55 and parts.level("flat") == 15 and parts.level("tall") == 27


# ---- looking at photos ----
@pytest.mark.parametrize("on", [(), ("flat",), ("flat", "tall")])
def test_finds_the_parts_and_what_is_on_the_peg(rings_bench, rings_task, on):
    """All three are white and look alike. Where they are and how many rings are on must all be recognised correctly."""
    world, robot, hand = rings_bench()
    for peg, flat, tall in (((215, 70), (235, -40), (190, -115)), ((270, -20), (200, 110), (180, -120)), ((180, -110), (280, 40), (210, 100))):
        world.lay(peg=peg, flat=(560, 80), tall=(560, -80))
        world.lay(**{n: "peg" if n in on else xy for n, xy in (("flat", flat), ("tall", tall))})
        scene = Scene(world.frame()[0], robot.cam, robot.rig, shadow=False)
        view = look_at_parts(scene, hand.parts)
        assert view.on == on and view.note == "" and set(view.rings) == {"flat", "tall"} - set(on), view
        for name, xy in (("peg", view.peg), *view.rings.items()):
            assert np.hypot(*(xy - robot.cam.to_robot(np.array(world.where(name)[:2])))) < 6             # the camera calibration in the simulation is deliberately off by a few millimetres


def test_seen_positions_agree_with_each_other(rings_bench):
    """Stacking only depends on the offset between ring and post. An overall bias of one calibration does not count, but positions must agree with each other to within 1 mm."""
    world, robot, hand = rings_bench()
    off = []
    for k, (x, y) in enumerate(((200, 110), (250, 20), (200, -110), (270, -60), (240, 90))):
        for name in ("peg", "flat", "tall"):
            world.lay(peg=(560, 0), flat=(560, 80), tall=(560, -80))
            world.lay(**{name: (x, y)})
            view = look_at_parts(Scene(world.frame()[0], robot.cam, robot.rig, shadow=False), hand.parts)
            off.append((k, (view.peg if name == "peg" else view.rings[name]) - [x, y]))
    for k in range(5):
        spread = np.array([o for i, o in off if i == k])
        assert np.ptp(spread, axis=0).max() < 1.0, spread


def test_says_what_is_missing_or_not_seated(rings_bench):
    world, robot, hand = rings_bench()
    world.lay(tall=(560, -80))
    look = lambda: look_at_parts(Scene(world.frame()[0], robot.cam, robot.rig, shadow=False), hand.parts)
    assert look().note == "not found: tall ring" and look().on == ()
    world._put("flat", np.array(world.where("peg")[:2]) + [3, 1], hand.parts.top + 0.5, 0, 6)           # the flat ring resting on top of the post
    world.lay(tall=SPOTS["tall"])
    world._put("flat", np.array(world.where("peg")[:2]) + [3, 1], hand.parts.top + 0.5, 0, 6)
    mujoco.mj_forward(world.model, world.data)
    view = look()
    assert view.on != ("flat",) and view.note


@pytest.mark.parametrize("turn", [0, 35, 80])
def test_notices_a_ring_lying_on_its_side(rings_bench, turn):
    """A tall ring lying on its side is a white patch of about the same size from above, only without a hole in the middle. It was once mistaken for a standing one."""
    world, robot, hand = rings_bench()
    look = lambda: look_at_parts(Scene(world.frame()[0], robot.cam, robot.rig, shadow=False), hand.parts)
    for name in ("flat", "tall"):
        assert hole_depth(Scene(world.frame()[0], robot.cam, robot.rig, shadow=False), hand.parts.rings[name], robot.cam.from_robot(look().rings[name])) > 15
    world._put("tall", (270.0, -100.0), hand.parts.rings["tall"].outer / 2, turn, 90)
    mujoco.mj_forward(world.model, world.data)
    robot.arm.idle(0.3)
    view = look()
    assert "tall" not in view.rings and view.note and "flat" in view.rings


@pytest.mark.parametrize("name", ["bright", "dim"])
def test_real_photos_separate_sides_from_shadows(name):
    """Top and side faces of white parts count as "not mat", the shadow next to them does not. Checked against two real photos from task 2."""
    img = cv2.imread(str(ROOT / "tests" / "data" / "slots" / f"{name}.jpg"))
    solid, light = not_mat(img), cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0]
    n, labels, stats, _ = cv2.connectedComponentsWithStats((light > 235).astype(np.uint8))
    box = 1 + int(np.argmin(np.abs(stats[1:, cv2.CC_STAT_AREA] - 3400)))         # the top face of the slot box is about 3400 pixels, the arm is much larger
    x, y, w, h = stats[box, :4]
    assert solid[labels == box].mean() > 0.97
    around = np.zeros(light.shape, bool)
    around[max(0, y - 40):y + h + 40, max(0, x - 40):x + w + 40] = True
    around[y - 6:y + h + 6, x - 6:x + w + 6] = False
    shadow = around & (light < 0.75 * np.median(light[around]))
    assert shadow.sum() > 200 and solid[shadow].mean() < 0.03


def test_white_rings_on_a_shiny_part_of_the_mat():
    """First photo taken on site (2026-12-25): the mat next to the tall ring was grey with glare, the face of the ring was taken for mat, and the tall ring was nearly missed."""
    data = ROOT / "tests" / "data"
    scene, parts = Scene(cv2.imread(str(data / "rings_glare.jpg")), Table.load(data / "real_table.json").camera, sim_rig()), Parts.from_task(load_yaml("config/tasks/ring_stack.yaml"))
    assert not_mat(scene.image)[scene.masks["white"] > 0].mean() > 0.97
    view = look_at_parts(scene, parts)
    assert not view.note and view.on == ()
    for got, want in ((view.peg, (239, -75)), (view.rings["flat"], (264, 6)), (view.rings["tall"], (217, 112))):
        assert np.hypot(*(got - want)) < 3


# ---- nothing is fixed down ----
def test_the_base_is_loose_and_light(rings_bench):
    """Nothing is fixed down on site. Touch the top of the post and the base tilts or slides; take the hand away and it stands firm again."""
    world, robot, hand = rings_bench(desk=0.45)
    body, x, far, tilt = world.model.body("peg").id, world.where("peg")[0], 0.0, 0.0
    for k in range(60):
        push = np.array([0.06, 0, 0]) if k < 1 else np.zeros(3)                 # push the top of the post with 6 g of force for 0.02 s
        world.data.xfrc_applied[body] = np.r_[push, np.cross([0, 0, 0.045], push)]
        robot.arm.idle(0.02)
        far, tilt = max(far, world.where("peg")[0] - x), max(tilt, world.where("peg")[3])
    assert far > 1 or tilt > 1
    assert world.where("peg")[3] < 0.5 and abs(world.where("peg")[2]) < 0.3 and far < 40


def test_a_ring_does_not_swing_between_the_fingers(rings_bench):
    """The fingers touch the ring along a line, so turning it meets friction. The simulation once missed this and the ring swung like a pendulum."""
    world, robot, hand = rings_bench()
    view = hand.look()[1]
    hand.pick("tall", view.rings["tall"])
    turn, tick = [], world.tick

    def watch_it():
        tick()
        ring, grip = (world.data.body(n).xmat.reshape(3, 3) for n in ("tall", "gripper"))
        turn.append(np.degrees(np.arcsin(np.clip((grip.T @ ring[:, 2])[1], -1, 1))))
    hand._glide(hand._line(robot._ref()[:5], view.rings["tall"], hand._bottom()[2], 50, hand.held), 0.8)
    world.tick = watch_it
    hand.aside()
    assert np.abs(turn).max() < 3


# ---- motions ----
@pytest.mark.parametrize("seed, drift", [(1, 2.0), (2, 2.0), (7, 4.0), (9, 4.0)])
def test_stacks_both_rings_from_random_places(rings_task, seed, drift):
    """Random positions, friction and weights, with localisation off by a few millimetres as a whole. Afterwards the rings must really be on the post, and the photo must show it."""
    r = trial(seed, drift, task=rings_task)
    assert r["ok"] and r["seen"] == ["flat", "tall"] and not r["held"], r


def test_random_layouts_really_vary(rings_bench):
    _, robot, hand = rings_bench()
    rng = np.random.default_rng(3)
    spots = [layout(rng, hand) for _ in range(40)]
    for name in ("peg", "flat", "tall"):
        p = np.array([s[name] for s in spots])
        assert np.ptp(p[:, 0]) > 80 and np.ptp(p[:, 1]) > 180, name


@pytest.mark.parametrize("size", [0.97, 1.03])
def test_real_sizes_may_differ_a_little(rings_task, size):
    """Sloppy measurements or a slightly wrong camera scale: the rings must still go on when everything is 3% off. Not every time: with the real outline of the fingers 8 of 10 layouts, either way."""
    parts = Parts.from_task(rings_task)
    k = {f: getattr(parts, f) * size for f in ("base", "base_top", "base_height", "post", "post_height")}
    real = dataclasses.replace(parts, **k, rings={n: dataclasses.replace(r, outer=r.outer * size, hole=r.hole * size, height=r.height * size) for n, r in parts.rings.items()})
    done = [trial(seed, 2.0, task=rings_task, real=real) for seed in (3, 5, 6)]
    assert sum(r["ok"] for r in done) >= 2, [r for r in done if not r["ok"]]


def test_a_ring_that_does_not_go_on_is_put_back(rings_bench, monkeypatch):
    """When the ring will not go on at all, it stays in the gripper and is finally put back where it was, standing, not dropped on the way."""
    world, robot, hand = rings_bench()
    monkeypatch.setattr("gso101.stack.ROUNDS", 2)
    monkeypatch.setattr(Stacker, "hang", lambda self, *a: ("blocked", {"top_mm": 0.0, "met": "touch"}))
    view, before = hand.look()[1], world.where("flat")
    with pytest.raises(SkillError, match="the flat ring is back on the table") as e:
        hand.stack(view, "flat")
    robot.arm.idle(0.3)
    after = world.where("flat")
    assert e.value.code == "not_on" and not robot.holding
    assert np.hypot(after[0] - before[0], after[1] - before[1]) < 15 and after[2] < 0.5 and after[3] < 1


def test_a_jammed_sweep_never_pushes_down(rings_bench, monkeypatch):
    """With stiff joints the "sway while pulling" motion has stuck half way. The ring is then still on the near side of the post; lowering it further would put it beside the post, resting on the flat ring, at the same height as a properly stacked one."""
    world, robot, hand = rings_bench(on=("flat",))
    glide, said, jams = Stacker._glide, [], []
    hand.say = said.append

    def jam(self, path, *a, **k):
        if len(path) < 30 or jams:
            return glide(self, path, *a, **k)
        jams.append(glide(self, path[:12], *a, **k))
        return MoveResult("stuck", 0.0, 0.0, [])

    monkeypatch.setattr(Stacker, "_glide", jam)
    done = hand.stack(hand.look()[1], "tall")
    robot.arm.idle(0.3)
    assert jams and "a joint got stuck" in said[0] and done["tries"] == 2 and world.stacked() == ["flat", "tall"], (said, done)


def test_puts_the_ring_on_free_ground_when_its_place_is_taken(rings_bench, monkeypatch):
    """After a few tries the post may have been dragged to where the ring used to be. Find another free spot when putting the ring back; do not bring it down on the post."""
    world, robot, hand = rings_bench()
    monkeypatch.setattr("gso101.stack.ROUNDS", 2)

    def drag(self, *a):
        self.aside()
        world.lay(peg=(SPOTS["flat"][0] - 8, SPOTS["flat"][1] + 8))             # the post has been dragged to where the flat ring was
        return "blocked", {"top_mm": 0.0, "met": "touch"}

    monkeypatch.setattr(Stacker, "hang", drag)
    with pytest.raises(SkillError) as e:
        hand.stack(hand.look()[1], "flat")
    robot.arm.idle(0.3)
    flat, peg, tall = (world.where(n) for n in ("flat", "peg", "tall"))
    assert e.value.code == "not_on" and flat[2] < 0.5 and flat[3] < 1 and peg[3] < 1
    assert np.hypot(flat[0] - peg[0], flat[1] - peg[1]) > 45 and np.hypot(flat[0] - tall[0], flat[1] - tall[1]) > 40


def test_a_vanished_peg_is_caught_by_the_photo(rings_bench, rings_task, monkeypatch):
    """Someone takes the post away while the arm is on its way: the ring falls on the table and the hand really is empty. The next photo shows it, so success must not be reported."""
    world, robot, _ = rings_bench()
    pick = Stacker.pick
    monkeypatch.setattr(Stacker, "pick", lambda self, *a: (pick(self, *a), world.lay(peg=(560.0, 0.0)))[0])
    run = StackRunner(robot, LocalStackBrain(), rings_task, **QUIET)
    run.step()
    run.step()
    assert world.stacked() == [] and not run.history[0]["ok"]


# ---- the arm base just sits on the table ----
LOOSE = dict(loose_base=2.7, grip_friction=0.35)        # like the real arm: the front of the base lifts at 2.7 N of downward push, and the fingers are a bit slippery


@pytest.mark.parametrize("off", [(0.0, 0.0), (3.0, -1.5)])
def test_never_tips_the_arm_and_never_lets_a_ring_slip(rings_bench, off):
    """2026-12-25, first full run on the real arm: the tall ring caught on top of the post while the program kept pushing down; the base lifted three or four degrees, the ring slid in the fingers, yet the readings said it had reached the bottom."""
    world, robot, hand = rings_bench(**LOOSE)
    robot.cam.correction[:, 2] += off
    rock, slip, tick, drop = [], [], world.tick, Stacker._let_drop
    world.tick = lambda: (tick(), rock.append(world.rocked()))

    def watched(self):
        slip.append(world.where(self.robot.holding["name"])[2] - self._bottom()[2])
        return drop(self)

    Stacker._let_drop = watched
    try:
        for name in ("flat", "tall"):
            hand.stack(hand.look()[1], name)
    finally:
        Stacker._let_drop = drop
    robot.arm.idle(0.5)
    assert world.stacked() == ["flat", "tall"] and max(rock) < 2.0 and max(np.abs(slip)) < 2.0, (max(rock), slip)
    falls = hand.log[-1]["falls"]                                               # force and height of every lowering are recorded, to help debugging on the real arm
    assert falls and all(f["track"] and f["limit"] > f["free"] for f in falls) and json.dumps(hand.log)


@pytest.mark.parametrize("name, tries, least", [("flat", [(-1.0, 2.4, 2.3)], 1), ("flat", [(-2.9, 2.9, 1.8)], 1), ("tall", [(-0.6, -0.7, 1.4), (-1.0, 0.7, 1.0), (-1.0, -0.7, 2.0), (-1.0, 0.7, 2.0)], 2)])
def test_catches_the_post_with_an_elbow_as_sticky_as_the_real_one(rings_bench, name, tries, least):
    """2026-12-26, real arm: the scoop was slow, the elbow jerked, the hand bounced 5 mm up and down, the post slipped out of the hole and one try in two had to be repeated. Now twice as fast, with no jerking.
    Each try: how far off the post is thought to be, outwards and to the left, and how many mm the hand is above its reading, all within what was measured on the real arm. The tall ring hides the post: now and
    then a single try with it ends beside the post (one in seven or eight, 2027-01-01, whatever the fingers are like), and the next one puts that right; so two of four must do."""
    on = 0
    for out, left, high in tries:
        world, robot, hand = rings_bench(on=("flat",) if name == "tall" else (), **LOOSE, grip_torque=0.35, static={"elbow_flex": (1.6, 2.2)})
        hand.pick(name, hand.look()[1].rings[name])
        up = np.degrees(high / 200)
        world.offset = world.offset + [0, -up, 0, up, 0]
        peg = np.array(robot.cam.to_robot(world.where("peg")[:2]))
        way = hand._out(peg)
        aim, rim, deep, glide = peg + way[0] * out + way[1] * left, np.array([-hand.parts.rings[name].hole / 2, 0.0, 0.0]), [], Stacker._glide

        def watched(self, path, speed=None, *a, **k):
            done, start = None, self.arm.now()
            done = glide(self, path, speed, *a, **k)
            if speed == SWEEP and not deep:                                         # the first move at this speed is the scoop
                for q in self.arm.trail(start)[:, 1:]:
                    low = self.kin.point(q, self.held + rim)                        # the lower rim of the hole
                    if (low[:2] - aim) @ way[0] > -self.parts.post / 2 - 1:         # within 1 mm of the post, already scooping
                        deep.append(self.parts.top - (low[2] - float(robot.env.surface.z(*low[:2]))))
            return done

        Stacker._glide = watched
        try:
            state, seen = hand.hang(aim)
        finally:
            Stacker._glide = glide
        robot.arm.idle(0.5)
        if state == "on":
            on += 1
            assert world.stacked() == (["flat", "tall"] if name == "tall" else ["flat"]), seen
            assert len(tries) > 1 or min(deep) > 1.5, f"at its shallowest the rim of the hole was only {min(deep):.1f} mm below the post top"
    assert on >= least, (on, state, seen)


@pytest.mark.parametrize("name, real", [("flat", 22.3), ("tall", 17.5)])
def test_the_simulated_gripper_reads_like_the_real_one(rings_bench, name, real):
    """What the real gripper read while it held these rings (2027-01-01). With the flat pads of the original model it was 1 % more, so the fingers stood 1.5 mm wider."""
    world, robot, hand = rings_bench()
    hand.pick(name, hand.look()[1].rings[name])
    assert abs(robot.arm.state()["measured"][5] - real) < 0.8


@pytest.mark.parametrize("name", ["flat", "tall"])
@pytest.mark.parametrize("back, held", [(0.6, True), (1.5, False)])
def test_the_simulated_fingers_lose_a_ring_when_the_real_ones_do(rings_bench, monkeypatch, name, back, held):
    """Measured on the real arm: a goal 0.6 % more open for a moment, to have the full force of the gripper again (motion.regrip), does no harm; 1.5 % loses the ring. When the simulated fingers got their
    round ends (2027-01-01) the flat ring fell out at 0.5 % already, 14 times in 45 grips under the harder conditions, and that looked like a weakness of the program. Their contact is softer since."""
    world, robot, hand = rings_bench(grip_torque=0.35, tires_after=1.7, grip_friction=0.35)
    hand.pick(name, hand.look()[1].rings[name])
    hand._lift()
    robot.arm.idle(2.5)                                                         # by now the gripper has tired
    before = world.where(name)[2]
    monkeypatch.setattr("gso101.motion.EASE", back)
    robot.arm.regrip()
    robot.arm.idle(0.6)
    slid = before - world.where(name)[2]                                        # the tall one goes more slowly: 23 mm in that time
    assert before > 40 and (slid < 1.5 if held else slid > 10), (before, slid)


def test_knows_when_a_ring_only_rests_on_the_post(rings_bench):
    """A ring laid flat just rests on top of the post, with no sudden stop. The base is pushed into lifting and the readings keep going down; that must not count as going on."""
    world, robot, hand = rings_bench(**LOOSE)
    hand.pick("flat", hand.look()[1].rings["flat"])
    peg = np.array(robot.cam.to_robot(world.where("peg")[:2]))
    over = peg + hand._out(peg)[0] * 8.0                                        # the centre of the hole is 8 mm off, so the post top pushes against the solid part of the ring
    hand._travel(robot._hover_path(hand._reach(over, 70.0, hand.held, turn=0.0), hand.held))
    hand.turn = 0.0
    hand._glide(hand._straight(over, hand.parts.top + 1.0))
    low, met = hand._move(over, hand.parts.top - 9.0)
    fall = {**hand.falls[-1], "rock_px": 0.0, "kept": True}                     # even if the pictures look fine, effort all the way down means the ring did not go on
    assert not hand._threaded(fall) and world.where("flat")[2] > hand.parts.top - 2 and world.rocked() < 2.5, (low, met, world.where("flat"))


@pytest.mark.parametrize("name, rocked", [("flat", False), ("rocked", True)])
def test_the_feet_of_the_arm_show_when_it_tips(name, rocked):
    """Two pairs of frames from real recordings. flat: 2026-12-26, the tall ring jammed a few mm down, base not lifted; rocked: 2026-12-25, pushing down lifted the base three or four degrees."""
    data = ROOT / "tests/data"
    cam = Table.load(data / "real_table.json").camera
    before, after = (cv2.imread(str(data / "base" / f"{name}_{k}.jpg")) for k in ("before", "after"))
    moved = checks.base_shift(before, after, cam)
    assert moved > 5 if rocked else moved == 0.0
    assert checks.base_shift(np.zeros_like(before), after, cam) is None                # if the feet are not in view, say it cannot tell


@pytest.mark.parametrize("name, kept", [("held_in", True), ("held_leaning", True), ("held_turned", False), ("held_slid", False)])
def test_the_wrist_camera_shows_when_a_ring_turns_in_the_fingers(name, kept):
    """Four pairs of frames from real recordings. in, leaning: 2026-12-26, the tall and the flat ring going on the post; turned: the same day the flat ring missed, rested on the post top and tipped 25 degrees; slid: 2026-12-25, the tall ring slid 10 mm between the fingers."""
    before, after = (cv2.imread(str(ROOT / "tests/data/base" / f"{name}_{k}.jpg")) for k in ("before", "after"))
    assert checks.ring_kept(before, after) is kept
    assert checks.ring_kept(np.zeros_like(before), after) is None
    if name != "held_slid":                                                     # the second frame alone also gives the tipping angle
        ring, tip = ("tall", 12.0) if name == "held_in" else ("flat", 3.0)
        parts = Parts.from_task(load_yaml("config/tasks/ring_stack.yaml"))
        turn, slid, match, _ = ring_in_hand(WristCam(sim_rig()["cameras"]["wrist"]["hand_eye"]), after, parts.rings[ring], tip)
        assert match > 0.4 and abs(slid) < 3 and (abs(turn) < 6 if kept else 18 < turn < 28), (turn, slid, match)


@pytest.mark.parametrize("rock, deep, met, kept, state", [
    (0.0, 6.0, "heavy", True, "on"),            # base not lifted, ring not tipped, so the reading is true: 6 mm on and only jammed by the leaning post. All three stops on the real arm were like this
    (0.0, 3.0, "heavy", True, "blocked"),       # only 3 mm below the post top, still within the reading error
    (0.0, 5.5, "heavy", True, "on"),
    (4.0, 7.0, "heavy", True, "blocked"),       # the base lifted: the ring is pushing on the post top
    (4.0, 9.0, "", True, "blocked"),            # the readings say it is at the bottom, but the base is lifted
    (0.0, 6.8, "heavy", False, "turned"),       # 2026-12-26 real arm: the ring missed the post and tipped between the fingers, base not lifted
    (0.0, 9.0, "", False, "turned"),
    (None, 6.0, "heavy", None, "blocked"),      # the base cannot be seen and something was felt
    (0.0, 6.0, "heavy", None, "blocked"),       # wrist camera broken, no picture as evidence: at this small depth the ring may still be resting on the post (on the real arm a resting ring read at most 6.4 below)
    (0.0, 10.5, "", None, "on"),                # lowered further without meeting anything: only then is it on
    (None, 10.5, "", None, "on")])
def test_lets_go_only_when_the_ring_is_really_on_the_post(rings_bench, monkeypatch, rock, deep, met, kept, state):
    world, robot, hand = rings_bench()
    hand.pick("flat", hand.look()[1].rings["flat"])
    peg, dropped = robot.cam.to_robot(world.where("peg")[:2]), []
    monkeypatch.setattr(Stacker, "_move", lambda self, *a: self.falls.append({"to_mm": self.parts.top - deep, "met": met}))
    monkeypatch.setattr("gso101.stack.base_shift", lambda *_: rock)
    monkeypatch.setattr(Stacker, "_kept", lambda *_: kept)
    monkeypatch.setattr(Stacker, "_let_drop", lambda self: dropped.append(1) or True)
    got, seen = hand.hang(peg)
    assert got == state and bool(dropped) == (state == "on"), (got, seen)
    assert seen["hops"] == (PECKS if state == "blocked" else 0) and len(seen["falls"]) == seen["hops"] + 1


def test_changes_the_depth_when_the_post_is_not_caught(rings_bench, monkeypatch):
    """Retrying at the same depth mostly fails the same way: the post is a bit taller than measured and the outer rim of the hole meets the post top every time."""
    world, robot, hand = rings_bench()
    tried = []
    monkeypatch.setattr(Stacker, "hang", lambda self, peg, side, deeper, *_: (tried.append(deeper), ("blocked", {"top_mm": -6.0, "met": "heavy"}) if len(tried) < 6 else ("on", {}))[1])
    monkeypatch.setattr(Stacker, "_still_held", lambda self: None)
    hand.stack(hand.look()[1], "flat")
    assert tried[0] == 0.0 and min(tried) < -1.0 and max(tried) > 0.5


def test_goes_less_deep_after_getting_stuck(rings_bench, monkeypatch):
    """The post is a bit taller than measured, the ring scooped too deep and the post top blocks its underside. Go shallower next time."""
    world, robot, hand = rings_bench()
    tried = []
    monkeypatch.setattr(Stacker, "hang", lambda self, peg, side, deeper, *_: (tried.append(deeper), ("stuck", {}) if len(tried) < 4 else ("on", {}))[1])
    monkeypatch.setattr(Stacker, "_still_held", lambda self: None)
    hand.stack(hand.look()[1], "flat")
    assert tried[0] == 0 and tried[1] < 0, tried


def test_a_ring_that_slid_up_sits_less_deep_than_it_reads(rings_bench):
    world, robot, hand = rings_bench()
    robot.holding = {"name": "flat"}
    fall = {"to_mm": hand.parts.top - 6.0, "met": "heavy", "rock_px": 0.0, "kept": True}
    assert hand._threaded(fall) and hand._threaded({**fall, "slid_mm": None}) and hand._threaded({**fall, "slid_mm": -1.0})
    assert not hand._threaded({**fall, "slid_mm": 3.0})
    robot.holding = {"name": "tall"}                                            # a tall ring released wrongly ends up on its side, so demand more depth
    assert not hand._threaded(fall) and hand._threaded({**fall, "to_mm": hand.parts.top - 7.0})


def test_a_crooked_ring_is_set_down_and_tried_again_nearby(rings_bench, monkeypatch):
    """The ring is crooked in the hand: let go over the table beside the post so it settles level, grip it again and carry on, without moving aside for a photo."""
    world, robot, hand = rings_bench()
    hang, picks, pick, looks, look, spots, down = Stacker.hang, [], Stacker.pick, [], Stacker.look, [], Stacker._set_upright
    monkeypatch.setattr(Stacker, "pick", lambda self, *a: (picks.append(a[0]), pick(self, *a))[1])
    monkeypatch.setattr(Stacker, "look", lambda self, *a, **k: (looks.append(1), look(self, *a, **k))[1])
    monkeypatch.setattr(Stacker, "_set_upright", lambda self, name, xy: (spots.append(np.array(xy)), down(self, name, xy))[1])

    def once(self, peg, *a):
        if not spots:
            self._travel(self.robot._hover_path(self._reach(peg, self.robot.travel, self.held, turn=0.0), self.held))
            return "turned", {"top_mm": -6.8, "met": "heavy", "turn_deg": 20.0, "peg_mm": list(peg), "crooked": True}
        return hang(self, peg, *a)

    monkeypatch.setattr(Stacker, "hang", once)
    view = hand.look()[1]
    looks.clear()
    done = hand.stack(view, "flat")
    assert picks == ["flat", "flat"] and not looks and len(spots) == 1 and np.hypot(*(spots[0] - view.peg)) < 75, (picks, looks, spots)
    assert done["tries"] == 2 and world.stacked() == ["flat"]


@pytest.mark.parametrize("name, turn, eye", [("flat", 0.0, None), ("flat", 30.0, None), ("flat", -30.0, None), ("tall", 0.0, None), ("tall", -22.0, None),
                                             ("tall", 0.0, OFF_EYE), ("tall", -22.0, OFF_EYE), ("flat", 30.0, OFF_EYE)])
def test_sees_a_ring_turn_in_the_simulated_hand(rings_bench, monkeypatch, name, turn, eye):
    """The simulated wrist camera sees what the real one does: turning the ring about the line between the fingertips while lowering should be noticed; without turning it should report no movement. The same with the program's wrist calibration off (eye)."""
    world, robot, hand = rings_bench(on=("flat",) if name == "tall" else ())
    hand.wrist = WristCam(eye) if eye else hand.wrist
    hand.pick(name, hand.look()[1].rings[name])

    def move(self, *_):
        with world._lock:
            m, d = world.model, world.data
            i, g = m.jnt_qposadr[m.body(name).jntadr[0]], d.body("gripper")
            r = g.xmat.reshape(3, 3)
            q, spin, about = d.qpos[i + 3:i + 7].copy(), np.zeros(4), g.xpos + r @ [0.005, 0.0, -0.098]
            mujoco.mju_axisAngle2Quat(spin, r[:, 0], np.radians(turn))
            mujoco.mju_mulQuat(d.qpos[i + 3:i + 7], spin, q)
            mujoco.mju_rotVecQuat(d.qpos[i:i + 3], d.qpos[i:i + 3] - about, spin)
            d.qpos[i:i + 3] += about
            mujoco.mj_forward(m, d)
        self.falls.append({"to_mm": 50.0, "met": "heavy"})

    monkeypatch.setattr(Stacker, "_move", move)
    fall = hand._lower((0, 0), 0.0)
    up = world.data.body("gripper").xmat.reshape(3, 3).T @ world.data.body(name).xmat.reshape(3, 3)[:, 2]
    real = np.degrees(np.arctan2(-up[1], up[2]))                                # the fingers nudge it back a little after release, so compare with the true angle at this moment
    assert fall["kept"] is bool(abs(real) < 12) and fall["rock_px"] == 0.0 and abs(fall["turn_deg"] - real) < (6 if eye else 4), (fall, real)
    assert name == "tall" or bool(abs(real) > 14) == (turn != 0.0)                  # the tall ring is held over a long face and the fingers level it; the flat ring stays turned


def _twist(world, name, turn):
    """Turn the held ring by turn degrees about the line between the fingertips."""
    with world._lock:
        m, d = world.model, world.data
        i, g = m.jnt_qposadr[m.body(name).jntadr[0]], d.body("gripper")
        r = g.xmat.reshape(3, 3)
        q, spin, about = d.qpos[i + 3:i + 7].copy(), np.zeros(4), g.xpos + r @ [0.005, 0.0, -0.098]
        mujoco.mju_axisAngle2Quat(spin, r[:, 0], np.radians(turn))
        mujoco.mju_mulQuat(d.qpos[i + 3:i + 7], spin, q)
        mujoco.mju_rotVecQuat(d.qpos[i:i + 3], d.qpos[i:i + 3] - about, spin)
        d.qpos[i:i + 3] += about
        mujoco.mj_forward(m, d)


def test_wrong_order_is_undone_without_help(rings_bench, rings_task):
    """The flat ring had not actually gone on and the tall ring went on first (2026-12-28, real arm): notice the wrong order, take the ring off, start over and still finish the round."""
    world, robot, hand = rings_bench(grip_torque=0.35, **LOOSE)
    world.lay(peg=(187.0, -84.0), tall="peg", flat=(162.0, -134.0))
    robot.arm.idle(0.4)
    hand.aside()
    view = hand.look()[1]
    assert view.on == ("tall",) and "flat" in view.rings and "wrong order" in view.note
    said = []
    one = cycle(robot, LocalStackBrain(), rings_task, None, np.random.default_rng(3), said.append)
    assert one["complete"] and "wrong order, taken off and stacked again" in one["tidied"] and _apart(world), said


@pytest.mark.parametrize("name,turn", [("flat", 40.0), ("flat", -40.0), ("tall", 28.0), ("tall", -28.0)])
def test_a_crooked_ring_is_set_down_to_right_itself(rings_bench, name, turn):
    """The ring is crooked in the hand: let go as soon as its lower edge touches the table, let it settle level and upright by itself, then grip it again in place, without forcing it."""
    world, robot, hand = rings_bench(on=("flat",) if name == "tall" else (), grip_torque=0.35, **LOOSE)
    view = hand.look()[1]
    hand.pick(name, view.rings[name])
    _twist(world, name, turn)
    assert hand._level(view.peg, view.rings[name], [p for n, p in view.rings.items() if n != name])
    up = world.data.body("gripper").xmat.reshape(3, 3).T @ world.data.body(name).xmat.reshape(3, 3)[:, 2]
    assert robot.holding["name"] == name and abs(np.degrees(np.arctan2(up[1], up[2]))) < 6 and world.where(name)[2] > 5 and world.rocked() < 0.3


def test_a_broken_camera_does_not_stop_the_hand(rings_bench, monkeypatch):
    world, robot, hand = rings_bench()
    monkeypatch.setattr(robot.arm.backend, "frame", lambda name="top": (_ for _ in ()).throw(RuntimeError("camera disconnected")))
    assert hand._eye("top") is None and hand._eye("wrist", robot.arm.now() + 0.05) is None


def test_the_empty_hand_check_tells_a_dropped_ring_from_a_held_one(rings_bench):
    """After opening, close on nothing once: if the ring has dropped all the way the hand is empty; if it still rests on something it is gripped again. On the real arm the reading is 2.4 mm low while holding something."""
    world, robot, hand = rings_bench(on=("flat",))                              # the simulated gripper reads that much too little by itself since its fingers have the real outline
    hand.pick("tall", hand.look()[1].rings["tall"])
    robot.env.check = lambda *a, **k: None                                      # only check the grip, ignore the path
    hand._tap = lambda *a: None                                                 # the ring is propped up here; tapping it would push it down
    hand._glide(hand._straight(hand._bottom()[:2], hand.parts.top - 4.0))        # ring bottom near the post top, as high as when really stuck
    d = world.model.jnt_dofadr[world.model.body("tall").jntadr[0]]
    weight, tick = float(world.model.body("tall").mass[0]) * -world.model.opt.gravity[2], world.tick

    def float_it():                                                             # prop the ring up so it cannot fall
        world.data.qfrc_applied[d + 2] = weight
        world.data.qvel[d:d + 6] = 0
        tick()

    world.tick = float_it
    assert not hand._let_drop() and robot.holding and 21 < robot._gap() < 29
    world.tick = tick
    world.data.qfrc_applied[d + 2] = 0


def test_measures_how_far_the_photo_is_off(rings_bench, rings_task, tmp_path):
    """Once the base has been bumped the calibration is stale. By putting a ring down a few times and photographing it, the arm measures how far the photo is off; after correcting, measuring again should give nearly 0."""
    world, robot, _ = rings_bench(**LOOSE)
    run = StackRunner(robot, LocalStackBrain(), rings_task, tmp_path, **QUIET)
    before = robot.cam.correction.copy()
    robot.cam.correction[:, 2] += (4.0, -3.0)
    wrong = robot.cam.to_robot((230.0, 0.0))
    assert run.aim()
    found = json.loads((tmp_path / "aim.json").read_text())["found"]
    fixed = robot.cam.to_robot((230.0, 0.0))
    assert found["used"] >= 4 and np.hypot(*(fixed - before @ [230.0, 0.0, 1.0])) < 1.6 < np.hypot(*(wrong - before @ [230.0, 0.0, 1.0]))
    assert not robot.holding and not run.hand.look()[1].note                     # all three objects are still standing after the measurement


def test_aim_corrects_a_shifted_and_turned_photo(rings_bench):
    """What a bump does: the error grows towards the sides."""
    _, robot, _ = rings_bench()
    rng, true, marks, c = np.random.default_rng(1), robot.cam.correction.copy(), [], robot.cam.correction
    e = np.array([[0.0, -0.02], [0.02, 0.0]])                                    # photo = truth + shift + rotation
    c[:, 2], c[:, :2] = (np.eye(2) + e) @ (c[:, 2] - [220, 0]) + [220.8, 2.0], (np.eye(2) + e) @ c[:, :2]
    for i, xy in enumerate([(180, 90), (240, -100), (215, 125), (270, 10), (190, -110), (240, 60)]):
        a = np.radians(60.0 * (i % 2) + np.degrees(np.arctan2(xy[1], xy[0] - PAN_AXIS_X)))
        seen = robot.cam.to_robot(np.linalg.solve(true[:, :2], np.array(xy) - true[:, 2])) + rng.normal(0, 0.2, 2)
        marks.append({"hand_mm": list(xy), "seen_mm": seen.tolist(), "grip": [np.cos(a), np.sin(a)]})
    def worst():
        spots = [np.array(p, float) for p in ((200, 120), (200, -120), (260, 0), (220, 60))]
        return max(np.hypot(*(robot.cam.to_robot(np.linalg.solve(true[:, :2], p - true[:, 2])) - p)) for p in spots)
    before = worst()
    aim.correct(robot.cam, aim.solve(marks))
    assert before > 3 and worst() < 1.2


def test_aim_ignores_one_bad_mark():
    """One badly placed mark must not drag the whole calibration off."""
    rng, marks = np.random.default_rng(0), []
    for i, (x, y) in enumerate([(180, 60), (250, -70), (220, 110), (270, 10), (190, -40), (240, 60)]):
        a = np.radians(60.0 * (i % 2) + np.degrees(np.arctan2(y, x - PAN_AXIS_X)))
        seen = np.array([x, y], float) + [3.0, -2.0] + np.radians(0.3) * np.array([-y, x - 225.0]) + rng.normal(0, 0.2, 2)
        marks.append({"hand_mm": [x, y], "seen_mm": seen.tolist(), "grip": [np.cos(a), np.sin(a)]})
    marks[3]["seen_mm"][0] += 15.0
    found = aim.solve(marks)
    middle = np.array(found["middle_mm"])
    at_middle = np.array([3.0, -2.0]) + np.radians(0.3) * np.array([-middle[1], middle[0] - 225.0])
    assert found["used"] == 5 and np.hypot(*(np.array(found["shift_mm"]) - at_middle)) < 1.0 and abs(found["turn_deg"] - 0.3) < 0.4


def test_notices_a_ring_that_slipped_out(rings_bench, monkeypatch):
    world, robot, hand = rings_bench()

    def lose_it(self, *a):
        world.lay(flat=(560.0, 80.0))
        self.arm.grip(0.0)
        return "blocked", {"top_mm": 0.0, "met": "touch"}

    monkeypatch.setattr(Stacker, "hang", lose_it)
    with pytest.raises(SkillError) as e:
        hand.stack(hand.look()[1], "flat")
    assert e.value.code == "dropped" and not robot.holding and hand.felt is None        # it may just as well have slid down the post: nothing is known about what is on it


def test_turns_the_wrist_when_something_stands_close(rings_bench, rings_task):
    """With something standing on the inner side of a ring, turn the wrist to grip it; if neither side has room, say so."""
    world, robot, hand = rings_bench(spots={"peg": (215.0, 90.0), "flat": (250.0, -40.0), "tall": (205.0, -36.0)})
    view = hand.look()[1]
    turn = hand.plan(view, "flat")
    assert abs(turn) >= 30
    hand.pick("flat", view.rings["flat"], turn)
    assert robot.holding["name"] == "flat" and world.where("tall")[3] < 2                 # the tall ring next to it was not knocked over
    close = PartsView(np.array([215.0, 90.0]), (), {"flat": np.array([250.0, -40.0]), "tall": np.array([215.0, 60.0])})
    with pytest.raises(SkillError, match="too close to the post") as e:
        Stacker(robot, rings_task).plan(close, "flat")
    assert e.value.code == "crowded"


@pytest.mark.parametrize("peg", [(330.0, 0.0), (310.0, 110.0)])
def test_unreachable_peg_is_refused_before_picking(rings_bench, peg):
    _, robot, hand = rings_bench()
    view = PartsView(np.array(peg), (), {"flat": np.array([235.0, -40.0]), "tall": np.array([190.0, -115.0])})
    with pytest.raises(SkillError) as e:
        hand.stack(view, "flat")
    assert e.value.code == "out_of_reach" and not robot.holding


def test_only_the_next_ring_is_allowed(rings_bench):
    _, _, hand = rings_bench()
    with pytest.raises(SkillError) as e:
        hand.stack(hand.look()[1], "tall")
    assert e.value.code == "order"


@pytest.mark.parametrize("peg, clear", [((215.0, 10.0), False), ((205.0, 80.0), True)])
def test_checks_before_the_first_move_that_nothing_is_in_the_way(rings_task, peg, clear):
    """The arm is folded and the gripper rests straight ahead. Anything placed there gets knocked over when the hand rises. Look first; if something is in the way or not fully visible, do not move."""
    world, robot = bench(rings_task, peg=(560, 0), rings={"flat": (250.0, -60.0), "tall": (200.0, -120.0)})
    world._put("peg", peg)
    mujoco.mj_forward(world.model, world.data)
    before = robot.arm.state()["ref"]
    scene, view = Stacker(robot, rings_task).look()
    if clear:
        assert view.note == "" and robot.arm.state()["ref"] == before             # everything is clear, no need to move aside first
    else:
        assert view is None and "move it" in scene.notes[-1] and robot.arm.state()["ref"] == before
    world.close()


def test_does_not_fold_onto_the_finished_stack(rings_bench):
    """A finished stack is 65 mm tall; the arm must not fold back when it is straight ahead."""
    world, robot, hand = rings_bench(spots={**SPOTS, "peg": (255.0, 15.0)}, on=("flat", "tall"))
    said = []
    hand.say = said.append
    assert not hand.rest() and not robot.at_rest() and "Clear the table" in said[-1]
    world.lay(peg=(210.0, 110.0))
    world.lay(flat="peg", tall="peg")
    hand.view = None
    assert hand.rest() and robot.at_rest() and world.stacked() == ["flat", "tall"]


@pytest.mark.parametrize("until", ["pick", "hover"])
def test_practice_puts_the_ring_back(rings_bench, rings_task, until):
    """The first real runs practise only the first half; the ring must end up standing back on the table and the post must never be touched."""
    world, robot, _ = rings_bench()
    run, before, high, tick = StackRunner(robot, LocalStackBrain(), rings_task, **QUIET), {n: world.where(n) for n in ("peg", "flat")}, [], world.tick
    world.tick = lambda: (tick(), high.append((world.where("flat")[2], np.hypot(*np.subtract(world.where("flat")[:2], before["peg"][:2])))))
    assert run.practice(until) and world.stacked() == [] and not robot.holding
    assert np.hypot(*np.subtract(world.where("flat")[:2], before["flat"][:2])) < 15 and world.where("flat")[3] < 1
    assert np.hypot(*np.subtract(world.where("peg")[:2], before["peg"][:2])) < 0.5
    assert max(h for h, _ in high) > 50 and (min(d for _, d in high) < 45) == (until == "hover")


# ---- loops ----
def test_job_runs_and_is_recorded(rings_bench, rings_task, tmp_path):
    world, robot, _ = rings_bench()
    run = StackRunner(robot, LocalStackBrain(), rings_task, tmp_path, **QUIET)
    assert run.run() == "done" and world.stacked() == ["flat", "tall"]
    logs = [json.loads(p.read_text()) for p in sorted(tmp_path.glob("*.json"))]
    assert [e["action"] for e in logs] == ["stack", "stack", "done"] and logs[0]["detail"]["ring"] == "flat" and logs[2]["local_check"]
    assert len(list(tmp_path.glob("[0-9]*.jpg"))) == 3 and len(list(tmp_path.glob("photo_*.jpg"))) == 3        # the annotated ones, and the raw ones
    assert run.hand.rest() and robot.at_rest() and len(list(tmp_path.glob("photo_*.jpg"))) == 3                 # just photographed and the arm has not moved, so no new photo


@pytest.mark.parametrize("brain", [Says([], "stack", "tall"), Says(["flat"], "stack", "tall"), Says([], "done"), Says([], "ask_human"),
                                   Says([], "stack", "flat", ring_point=[900, 100]), Says([], "stack", "flat", peg_point=[100, 900])])
def test_does_not_move_when_the_model_is_wrong(rings_bench, rings_task, brain):
    """The post is actually empty. A wrong order, a misreading, "done" with nothing on, a request for help, or a wrong point from the model must all leave the arm still."""
    world, robot, _ = rings_bench()
    run = StackRunner(robot, brain, rings_task, **QUIET)
    run.hand.pick = lambda *_: pytest.fail("should not move")
    status = run.step()
    assert world.stacked() == [] and (status == "stopped" or not run.history[-1]["ok"])


def test_false_success_is_caught_by_the_photo(rings_bench, rings_task):
    world, robot, _ = rings_bench()
    run = StackRunner(robot, LocalStackBrain(), rings_task, **QUIET)
    run.hand.stack = lambda view, name: {"ring": name}          # claims success, did nothing
    assert run.run() == "stopped" and not run.history[0]["ok"] and "photo" in run.history[0]["result"]


def test_operator_can_refuse(rings_bench, rings_task):
    world, robot, _ = rings_bench()
    asked = []
    run = StackRunner(robot, LocalStackBrain(), rings_task, confirm=lambda text: asked.append(text), **QUIET)
    assert run.step() == "stopped" and world.stacked() == [] and "flat ring" in asked[0]


def test_model_answers_are_checked(rings_task):
    good = {"seen": "x", "on_peg": [], "action": "stack", "ring": "flat", "ring_point": [400, 500], "peg_point": [500, 300], "reason": "y"}
    assert parse_stack("```json\n" + json.dumps(good) + "\n```", rings_task).ring == "flat"
    for wrong in ({"ring": "blue"}, {"on_peg": ["flat"]}, {"on_peg": ["cup"]}, {"ring_point": [400]}, {"peg_point": [500, 1300]}, {"action": "push"}):
        with pytest.raises(BrainError):
            parse_stack(json.dumps({**good, **wrong}), rings_task)
    with pytest.raises(BrainError):
        parse_stack("not json", rings_task)


def test_gemini_gets_a_clear_picture_and_its_points_are_understood(rings_bench, rings_task, fake_api):  # noqa: F811
    world, robot, hand = rings_bench()
    scene, view = hand.look()
    photo = Photo(scene)
    for name in ("flat", "tall", None):                         # converting coordinates there and back stays within 1 pixel
        at = spot(scene, view, name, hand.parts)
        assert np.hypot(*(photo.pixel(photo.point(at)) - at)) < 1
    assert photo.image.shape[1] == 1280 and photo.image.shape[1] / photo.size[0] > 1.4           # enlarged compared with the original
    fake_api.reply = json.dumps({"seen": "", "on_peg": [], "action": "stack", "ring": "flat", "ring_point": photo.point(spot(scene, view, "flat", hand.parts)),
                                 "peg_point": photo.point(spot(scene, view, None, hand.parts)), "reason": ""})
    brain = GeminiStackBrain(GeminiBrain(base_url=fake_api.url, key="secret-key-123"))
    run = StackRunner(robot, brain, rings_task, **QUIET)
    assert run._disagree(brain.decide(photo, scene, view, hand.parts, rings_task, []), scene, view, photo) == ""
    text = fake_api.requests[0][2]["input"][0]["content"][1]["text"]
    assert "flat" in text and "tall" in text and rings_task["instruction"] in text


# ---- real arm entry point ----
def test_real_arm_refuses_sizes_nobody_measured(monkeypatch):
    import run as entry

    class RealArm:
        def info(self):
            return {"motion": True, "real": True, "pid": 1}

    monkeypatch.setattr(entry, "load_yaml", lambda path: {**load_yaml(path), "measured": False})
    monkeypatch.setattr("gso101.service.RemoteArm", RealArm)
    monkeypatch.setattr(sys, "argv", ["run.py", "--task", "ring_stack"])
    with pytest.raises(SystemExit, match="not measured"):
        entry.main()


def test_look_only_takes_a_photo(rings_bench, rings_task, monkeypatch, capsys, tmp_path):
    """The first step on the real arm: read-only service, motors off, take one photo and say what was recognised."""
    import run as entry
    world, robot = bench(rings_task, peg=SPOTS["peg"], rings={n: SPOTS[n] for n in ("flat", "tall")})
    before = robot.arm.state()["ref"]

    class ReadOnly:
        def info(self):
            return {"motion": False, "real": False, "pid": 1}

        def __getattr__(self, name):
            assert name in ("state", "frame", "now", "idle"), f"only taking a photo should not need {name}"
            return getattr(robot.arm, name)

    monkeypatch.setattr("gso101.service.RemoteArm", ReadOnly)
    monkeypatch.setattr(entry, "table_path", lambda *_: ROOT / "tests/data/sim_table.json")
    monkeypatch.setattr(entry, "load_yaml", lambda path: rings_task)
    monkeypatch.setattr(entry, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run.py", "--task", "ring_stack", "--look"])
    with pytest.raises(SystemExit) as e:
        entry.main()
    said = capsys.readouterr().out
    assert e.value.code == 0 and "all three recognised" in said and "flat ring: (" in said and "tall ring: (" in said
    assert robot.arm.state()["ref"] == before and len(list(tmp_path.rglob("look.jpg"))) == 1
    world.close()


def test_stacks_through_the_arm_service(rig, rings_task, sock):
    """On the real arm motions go through the long-running service; run through it here with the same communication."""
    from gso101.service import RemoteArm, Service
    from sim.rehearse import ZERO_ERROR
    world = RingWorld(Parts.from_task(rings_task), peg=SPOTS["peg"], rings={n: SPOTS[n] for n in ("flat", "tall")}, offset_deg=ZERO_ERROR)
    service, path = Service(rig, world, joint_limits(NOMINAL_CALIBRATION, 0.3), motion=True), sock
    server = threading.Thread(target=service.run, args=(path,), daemon=True)
    server.start()
    for _ in range(200):
        try:
            arm = RemoteArm(path)
            break
        except SystemExit:
            threading.Event().wait(0.05)
    robot = Robot(arm, rig, joint_limits(NOMINAL_CALIBRATION, 3.0), Table.load(ROOT / "tests/data/sim_table.json"))
    assert StackRunner(robot, LocalStackBrain(), rings_task, **QUIET).run() == "done"
    assert world.stacked() == ["flat", "tall"]
    arm.close()
    service._quit.set()
    server.join(5)


def test_browser_view_shows_the_stacking():
    screen = watch.Screen()
    screen.speed, screen.viewers = 8.0, 1
    watch.play_stack(screen, *watch.start_stack(screen), times=1)
    assert screen.good == screen.tries == 1 and screen.photos >= 2, screen.log


# ---- take the rings off itself, then do the next round ----
def _apart(world):
    """All three objects stand on the table, apart from each other."""
    at = {n: np.array(world.where(n)) for n in ("peg", "flat", "tall")}
    far = min(np.hypot(*(at[a] - at[b])[:2]) for a, b in (("peg", "flat"), ("peg", "tall"), ("flat", "tall")))
    on_desk = {n: v[2] < 1 and v[3] < 2 or n != "peg" and v[3] > 178 and abs(v[2] - world.parts.rings[n].height) < 1 for n, v in at.items()}           # both ends of a ring are the same, so standing upside down is fine
    return far > 55 and all(on_desk.values())


@pytest.mark.parametrize("on", [("flat", "tall"), ("flat",)])
def test_takes_the_rings_off_and_lays_them_out(rings_bench, on):
    """Take the rings off from the top and put them on free ground; with only the flat ring left, pinch it low down and drag the post to a new place without tipping it."""
    world, robot, hand = rings_bench(on=on, **LOOSE, grip_torque=0.35, static={"elbow_flex": (1.6, 2.2)})
    old, lean, tick = np.array(world.where("peg")[:2]), [], world.tick
    world.tick = lambda: (tick(), lean.append(world.where("peg")[3]))
    done = clear(hand, np.random.default_rng(3), lambda *_: None)
    robot.arm.idle(0.5)
    assert done["ok"] and done["off"] == list(on)[::-1] and done["tries"] == len(on) and _apart(world), done
    assert max(lean) < 12 and world.stacked() == [] and not robot.holding
    assert np.hypot(*(np.array(world.where("peg")[:2]) - old)) > 5              # a different place every time
    assert not hand._in_the_way(hand.look()[1])                                 # the arm can still fold back at any time


@pytest.mark.parametrize("yaw", [40.0, 130.0])
def test_pushes_a_ring_flat_that_stands_on_its_edge(rings_bench, yaw):
    """A ring tipped to ninety degrees and released stands like a coin, a rectangle in the photo. Recognise it, push it over from the side, and after a new photo it can be grabbed again."""
    world, robot, hand = rings_bench(**LOOSE)
    world._put("flat", robot.cam.from_robot((232.0, -35.0)), 17.75, yaw, 90.0)
    robot.arm.idle(0.4)
    assert world.where("flat")[3] > 80
    scene = hand.snap(hand.aside())
    name, xy, axis, _ = hand.edge(scene, look_at_parts(scene, hand.parts))
    assert name == "flat" and np.hypot(*(xy - [232.0, -35.0])) < 14
    view = hand.look()[1]
    lean = world.where("flat")[3]
    assert not view.note and "flat" in view.rings and min(lean, 180 - lean) < 3 and world.where("peg")[3] < 1 and world.where("tall")[3] < 1


def test_moves_towards_the_side_that_was_lifted(rings_bench, monkeypatch):
    """Whichever side lifted, the post top is under that side: move that way next time instead of trying left and right at random. While the post is in clear view, retry on the spot without moving aside for a photo."""
    _, robot, hand = rings_bench()
    moves, tips, looks, look = [], [-40.0, -20.0, 25.0], [], Stacker.look

    def hang(self, peg, side=0.0, deeper=0.0, *a):
        moves.append(side)
        if len(moves) <= len(tips):
            return "turned", {"turn_deg": tips[len(moves) - 1], "peg_mm": list(peg), "raw_mm": list(peg), "aim_mm": list(peg)}
        robot.holding = None
        return "on", {}

    monkeypatch.setattr(Stacker, "hang", hang)
    monkeypatch.setattr(Stacker, "_level", lambda *a: True)
    monkeypatch.setattr(Stacker, "look", lambda self, *a, **k: (looks.append(1), look(self, *a, **k))[1])
    view = hand.look()[1]
    looks.clear()
    assert hand.stack(view, "flat")["tries"] == 4 and not looks
    assert moves[0] == 0 and moves[1] < 0, moves


def test_glances_at_the_peg_on_the_way_instead_of_turning_away(rings_bench, rings_task, monkeypatch):
    """No moving aside for a photo after a ring goes on: while the hand hovers above the next ring the overhead camera sees the post, and the check is made then. If the ring is not on the post after all, do not grab yet; photograph again."""
    world, robot, _ = rings_bench()
    looks, look = [], Stacker.look
    monkeypatch.setattr(Stacker, "look", lambda self, *a, **k: (looks.append(1), look(self, *a, **k))[1])
    run = StackRunner(robot, LocalStackBrain(), rings_task, **QUIET)
    assert run.run(8) == "done" and world.stacked() == ["flat", "tall"] and len(looks) == 2, looks
    world, robot, _ = rings_bench()
    looks.clear()
    stack, spoiled = Stacker.stack, []

    def spoil(self, view, name):                                    # after the flat ring went on, someone takes it off and puts it aside
        done = stack(self, view, name)
        if name == "flat" and not spoiled:
            spoiled.append(1)
            world.lay(flat=SPOTS["flat"])
        return done

    monkeypatch.setattr(Stacker, "stack", spoil)
    run = StackRunner(robot, LocalStackBrain(), rings_task, **QUIET)
    assert run.run(8) == "done" and world.stacked() == ["flat", "tall"] and spoiled, run.history


def test_folds_straight_from_the_post_and_checks_from_there(rings_task):
    """The arm used to swing 60 degrees aside to photograph the finished stack and only then folded. It folds straight away and looks from there."""
    from sim.stack import bench
    world, robot = bench(rings_task)
    world.lay(**{n: tuple(robot.cam.from_robot(p)) for n, p in {"peg": (225.0, 70.0), "flat": (215.0, -65.0), "tall": (180.0, -125.0)}.items()})
    robot.start()
    folded, snap = [], robot.snap
    robot.snap = lambda hidden: (folded.append(robot.at_rest()), snap(hidden))[1]
    run = StackRunner(robot, LocalStackBrain(), rings_task, **QUIET)
    assert run.run(10) == "done" and world.stacked() == ["flat", "tall"] and run.hand.rest() and robot.at_rest()
    turned = -np.array([row[1] for row in robot.arm._trail])
    assert folded == [True, True] and turned.max() < 35 and turned.min() > -55, (folded, turned.min(), turned.max())
    world.close()


def test_glance_flags_missing_peg_when_unblocked(rings_bench):
    """When the arm does not hide the post and a glance on the way shows that it has fallen or moved away, the result must be False, not ignored."""
    world, robot, hand = rings_bench()
    hand.view = hand.look()[1]
    hand.expect = ("flat",)
    # move the post out of view to imitate it disappearing; the arm hovers above the tall ring, far from the post
    world.lay(peg=(560.0, 0.0))
    assert hand._glance() is False


def test_upright_lane_uses_wider_side_when_middle_is_crowded(rings_bench):
    """When the middle is taken up by the slot box and a ring and everything within ±40° is a few mm short, an outer lane within ±52.5° can be used while still respecting x_min."""
    _, _, hand = rings_bench()
    r = Raiser(hand)
    what = Lying(hand.parts, "tall")
    views = r._places(what, 154.0)
    others = [np.array([184.5, -138.8]), np.array([229.5, -39.8]), np.array([191.6, 48.4]), np.array([181.0, 53.6])]
    b = r.lane(others, *views, near=-35.0)
    assert 42.0 <= b <= 52.5
    xmin = hand.robot.rig["workspace"]["x_min_mm"] + 4.0
    assert all(r._at(b, q)[0] >= xmin for v in views for q, _ in v)


def test_fetch_grabs_side_ring_with_camera_outside(rings_bench):
    """A ring to the side and front of the base (x < x_min but far enough from the axis): fetch picks it up vertically with the wrist at -90°, camera facing out, and brings it to free ground without bumping the base."""
    world, robot, hand = rings_bench(spots={"peg": (197.0, -76.0), "flat": "peg", "tall": (95.0, -133.0)}, grip_torque=0.35)
    Raiser(hand).fetch("tall", np.array([95.0, -133.0]), [np.array([197.0, -76.0])])
    x, y, _, tilt = world.where("tall")
    assert x >= 124.0 and min(tilt, 180.0 - tilt) < 3.0, (x, y, tilt)
    assert world.where("peg")[3] < 3.0


def test_fetch_carries_the_ring_over_the_peg(rings_bench):
    """The post stands on the way back: the bottom of the ring must be above the post top before swinging over. Lifting only as high as the post top would knock over both post and ring."""
    peg = np.array([181.0, 96.0])
    world, robot, hand = rings_bench(grip_torque=0.35, **LOOSE)
    world.lay(peg=tuple(robot.cam.from_robot(peg)), flat=tuple(robot.cam.from_robot((227.0, -68.0))), tall=tuple(robot.cam.from_robot((110.0, 140.0))))
    robot.arm.idle(0.4)
    before = world.data.body("peg").xpos.copy()
    Raiser(hand).fetch("tall", np.array([110.0, 140.0]), [peg, np.array([227.0, -68.0])])
    assert np.hypot(*(world.data.body("peg").xpos - before)[:2]) < 0.002 and world.where("peg")[3] < 1.0 and world.where("tall")[3] < 3.0


def test_carries_on_when_someone_takes_the_ring_away(rings_bench, rings_task, monkeypatch):
    """2026-12-28, round 8 on the real arm: just as the hand went to grip the tall ring, a person took it and put it next to the base. The grip closed on nothing; a new photo found the ring, it was fetched back to free ground and the round was still finished."""
    world, robot, hand = rings_bench(on=(), grip_torque=0.35, **LOOSE)
    world.lay(peg=tuple(robot.cam.from_robot((197.0, -76.0))), flat=tuple(robot.cam.from_robot((198.0, 140.0))), tall=tuple(robot.cam.from_robot((220.0, -148.0))))
    robot.arm.idle(0.4)
    over, moved, said = Stacker._over, [], []

    def taken(self, name, *a):
        if name == "tall" and not moved:
            moved.append(world.lay(tall=tuple(robot.cam.from_robot((110.0, -140.0)))))
        return over(self, name, *a)

    monkeypatch.setattr(Stacker, "_over", taken)
    one = cycle(robot, LocalStackBrain(), rings_task, None, np.random.default_rng(4), said.append)
    assert moved and one["complete"] and "tall ring too far" in one["tidied"] and _apart(world), said


def test_probes_on_the_spot_and_remembers_where_it_worked(tmp_path):
    """A miss means trying another spot, never the same one again; where it worked is remembered and tried first for the next ring and after a restart."""
    from gso101.seek import Seek
    true, file = np.array([2.0, 3.0]), tmp_path / "seek.json"               # the spot that really works is 2 mm to the left and 3 mm lower

    def ring(seek):
        failed = []
        while True:
            at = seek.next(failed)
            ok = bool(np.abs(np.array(at) - true).max() <= 1.0)
            seek.add(*at, ok)
            if ok:
                return len(failed) + 1
            assert at not in failed
            failed.append(at)

    first = Seek(file)
    tries = [ring(first) for _ in range(6)]
    assert first.next() != (0.0, 0.0) and tries[0] > 1 and tries[-1] == 1 and sum(tries[2:]) <= 6, tries
    assert ring(Seek(file)) == 1 and Seek(tmp_path / "none.json").next() == (0.0, 0.0)


def test_a_success_the_photo_denies_is_taken_back(rings_bench, rings_task, tmp_path):
    """The hand believed the ring was on but the photo shows otherwise (2026-12-28, real arm): that probe must be changed to a failure in the record, or it would be tried first again next time."""
    from gso101.seek import Seek
    _, robot, _ = rings_bench()
    run, file = StackRunner(robot, LocalStackBrain(), rings_task, **QUIET), tmp_path / "seek.json"
    seek = Seek(file)
    for one in ((0, 0, True), (1, 0, True), (1, 0, False)):
        seek.add(*one)
    run.hand.credit, run.history = {"flat": [(seek, 1, 0)]}, [{"ring": "flat", "ok": True, "result": ""}]
    run._check_last(PartsView(np.array([200.0, 0.0]), (), {}))
    assert not run.history[0]["ok"] and [t[2] for t in Seek(file).past] == [1, 0, 0] and not run.hand.credit


def test_keeps_going_down_when_nothing_was_touched(rings_bench, monkeypatch):
    """Nothing was touched on the way down, the joints were just too stiff to get there: the ring is most likely on, so keep lowering instead of lifting out to search again."""
    _, robot, hand = rings_bench()
    view, top, asked = hand.look()[1], hand.parts.top, []
    hand.pick("flat", view.rings["flat"])
    monkeypatch.setattr(Stacker, "_hop", lambda *a: pytest.fail("should not lift it out"))
    monkeypatch.setattr(Stacker, "_let_drop", lambda self: True)
    monkeypatch.setattr(Stacker, "_beside", lambda self: 1.0)

    def lower(self, goal, free, more=0.0):
        asked.append(more)
        return {"to_mm": top - (3.6 if len(asked) == 1 else 8.0), "met": "", "kept": True, "rock_px": 0.0}

    monkeypatch.setattr(Stacker, "_lower", lower)
    assert hand.hang(view.peg)[0] == "on" and asked == [0.0, 3.0]


@pytest.mark.parametrize("depth, off, lets_go", [(5.5, 7.6, False), (5.5, 4.0, True), (8.0, 7.6, True), (8.0, 9.5, False), (8.0, 99.0, False)])
def test_a_shallow_ring_needs_the_post_closer_to_its_middle(rings_bench, monkeypatch, depth, off, lets_go):
    """Once on the real arm: only 5.5 mm deep with the post top 7.6 mm off centre. The post had been pushed crooked and the ring rested on top; it rolled away when released."""
    _, robot, hand = rings_bench()
    view, top, dropped = hand.look()[1], hand.parts.top, []
    hand.pick("flat", view.rings["flat"])
    monkeypatch.setattr(Stacker, "_lower", lambda self, goal, free, more=0.0: {"to_mm": top - depth, "met": "touch", "kept": True, "rock_px": 0.0})
    monkeypatch.setattr(Stacker, "_beside", lambda self: off)
    monkeypatch.setattr(Stacker, "_let_drop", lambda self: dropped.append(1) or True)
    assert hand.hang(view.peg)[0] == ("on" if lets_go else "beside") and bool(dropped) == lets_go


def test_an_unsure_angle_does_not_choose_the_side():
    """When the picture does not match well, even the sign of the measured angle may be wrong; it must not decide which way to move."""
    assert Stacker._lifted({"falls": [{"turn_deg": -14.0, "match": 0.6}, {"turn_deg": 18.0, "match": 0.2}]}) == -14.0
    assert Stacker._lifted({"falls": [{"turn_deg": 18.0, "match": 0.2}]}) == 0.0 and Stacker._lifted({}) == 0.0


def test_stops_lowering_a_ring_that_already_flipped(rings_bench, monkeypatch):
    """A ring already tipped over right after the scoop is not lowered any further: pressing only tips it more, and at ninety degrees it would be left standing on its edge."""
    _, robot, hand = rings_bench()
    view = hand.look()[1]
    hand.pick("flat", view.rings["flat"])
    monkeypatch.setattr(Stacker, "_tip", lambda self, image: -44.0)
    monkeypatch.setattr(Stacker, "_lower", lambda *a: pytest.fail("should not lower any further"))
    state, seen = hand.hang(view.peg)
    assert state == "turned" and seen["turn_deg"] == -44.0 and robot.holding and hand._bottom()[2] > hand.parts.top


@pytest.mark.parametrize("name, beside", [("flat", False), ("flat", True), ("tall", False), ("tall", True)])
def test_never_lets_go_with_the_post_outside_the_ring(rings_bench, monkeypatch, name, beside):
    """When the post has been pushed outside the ring, lowering the ring beside it shows nothing wrong in force, base or ring angle. Released, a tall ring falls on its side and the arm cannot stand it up by itself."""
    world, robot, hand = rings_bench(on=("flat",) if name == "tall" else ())
    hand.felt = ("flat",) if name == "tall" else ()
    hand.pick(name, hand.look()[1].rings[name])
    peg = np.array(robot.cam.to_robot(world.where("peg")[:2]))
    out, left = hand._out(peg)
    at = peg + (out * 6 + left * 26 if beside else 0)                           # the ring 27 mm beside the post, or exactly around it
    hand._travel(robot._hover_path(hand._reach(at, 70.0, hand.held, turn=0.0), hand.held))
    hand.turn = 0.0
    if beside:
        hand._glide(hand._straight(at, 46.0))
    else:
        hand._glide(hand._straight(at, 60.0))
        world.lay(peg=world.where(name)[:2], **({"flat": "peg"} if name == "tall" else {}))       # place the post exactly below the hole
        hand._glide(hand._straight(hand._bottom()[:2], 47.0))
    hand.falls = [{"to_mm": 46.0, "met": "", "rock_px": 0.0}]
    hand.falls[-1]["kept"] = hand._kept(None, hand._eye("wrist"))
    assert hand._threaded(hand.falls[-1])                                       # the earlier checks alone all say it is fine to let go
    off = hand._beside()
    assert off > 12 if beside else off < 5, off


def test_notices_the_peg_hanging_from_the_ring(rings_bench):
    """A ring stuck on the post lifts the post with it: that does not count as taken off; set them gently back on the table."""
    world, robot, hand = rings_bench(on=("flat", "tall"))
    peg = np.array(robot.cam.to_robot(world.where("peg")[:2]))
    m, d, tick = world.model, world.data, world.tick
    q, v = ({n: a[m.body(n).jntadr[0]] for n in ("peg", "flat", "tall")} for a in (m.jnt_qposadr, m.jnt_dofadr))
    gap = {n: d.qpos[q[n]:q[n] + 3] - d.qpos[q["tall"]:q["tall"] + 3] for n in ("peg", "flat")}

    def glued():                                                                # the post and flat ring follow the tall ring wherever it goes, unless they hit the table
        tick()
        for n in gap:
            to = d.qpos[q["tall"]:q["tall"] + 3] + gap[n]
            if d.qpos[q["tall"] + 2] + gap["peg"][2] > world.table_z / 1000 + 0.001:
                d.qpos[q[n]:q[n] + 3], d.qpos[q[n] + 3:q[n] + 7], d.qvel[v[n]:v[n] + 6] = to, (1, 0, 0, 0), 0

    world.tick = glued
    with pytest.raises(SkillError) as e:
        take_off(hand, hand.look()[1], peg + [-20.0, 85.0])
    world.tick = tick
    robot.arm.idle(0.5)
    assert e.value.code == "not_off" and not robot.holding and world.where("peg")[2] < 2, e.value


def test_a_grippy_desk_does_not_tip_the_peg_over(rings_bench):
    """On a grippy mat, pinching high drags the post over (it tipped on real run 27). Now it is dragged by the flat ring, 20 mm above the table: hardly any lean, and the tall ring taken off first is not touched. The real mat is about 0.4, here it is twice as grippy."""
    spots = {"peg": (205.0, -95.0), "flat": (205.0, -95.0), "tall": (205.0, -95.0)}
    world, robot, hand = rings_bench(spots=spots, on=("flat", "tall"), **LOOSE, grip_torque=0.35, desk=0.8)
    lean, tick = [], world.tick
    world.tick = lambda: (tick(), lean.append(world.where("peg")[3]))
    done = clear(hand, np.random.default_rng(8), lambda *_: None)
    robot.arm.idle(0.5)
    assert done["ok"] and done["tries"] == 2 and max(lean) < 12 and _apart(world), (done, max(lean))


def test_takes_the_rings_off_a_peg_that_is_far_away(rings_bench):
    """With the post dragged far away the hand cannot rise above the post top there: first drag it back a little by the ring, then lift."""
    spots = {"peg": (254.0, 129.0), "flat": (254.0, 129.0), "tall": (254.0, 129.0)}
    world, robot, hand = rings_bench(spots=spots, on=("flat", "tall"), **LOOSE, grip_torque=0.35)
    done = clear(hand, np.random.default_rng(4), lambda *_: None)
    robot.arm.idle(0.5)
    assert done["ok"] and _apart(world), done


def _lay_down(world, robot, name, foot, axis, on=()):
    """Lay the tall ring or the post on its side on the table: foot is the centre of the bottom face, axis points from the bottom face upwards."""
    what = Lying(world.parts, name, on)
    a, b = (np.array(robot.cam.from_robot(p)) for p in (np.array(foot), np.array(foot) + axis))
    d, high = (b - a) / np.hypot(*(b - a)), what.radius * np.cos(what.dip)
    yaw, dip = np.degrees(np.arctan2(d[1], d[0])), np.degrees(what.dip)
    world._put(name, a, high, yaw, 90 + dip)
    z = world.parts.base_height + 0.2
    for n in on:
        world._put(n, a + d * z * np.cos(what.dip), high - z * np.sin(what.dip) - 0.3, yaw, 90 + dip)
        z += world.parts.rings[n].height
    robot.arm.idle(0.6)
    return what


@pytest.mark.parametrize("name, foot, axis, on", [("tall", (250.0, -20.0), (-0.17, -0.985), ()), ("peg", (227.0, 72.0), (-0.56, 0.829), ("flat",)), ("peg", (215.0, -30.0), (0.8, 0.6), ()),
                                                  ("peg", (245.0, 10.0), (-0.94, 0.342), ("flat", "tall")), ("peg", (190.0, 40.0), (0.94, -0.342), ("flat", "tall"))])
def test_stands_a_fallen_part_up_again(rings_bench, name, foot, axis, on):
    """On the real arm the post with the flat ring has been dragged over, the tall ring has lain on its side and the whole stack has been pushed over: pick it up, turn the base towards the arm in the air, set it down, pinch again leaning back, stand it up outwards, and it rights itself.
    A whole stack is stood up in one go with both rings still on the post. No leaving and no new photo in between."""
    world, robot, hand = rings_bench(spots={"peg": (560.0, 0.0), "flat": (560.0, 80.0), "tall": (560.0, -80.0)}, **LOOSE, grip_torque=0.35)
    what, raiser = _lay_down(world, robot, name, foot, np.array(axis), on), Raiser(hand)
    assert world.where(name)[3] > 80
    seen = what.find(hand.snap(hand.aside()))
    assert np.hypot(*(seen[0] - foot)) < 8 or name == "tall"                    # both ends of the tall ring are the same, either may be the bottom
    raiser.stand(what, seen[0], seen[1])
    robot.arm.idle(0.5)
    lean = world.where(name)[3]
    assert min(lean, 180 - lean) < 3 and all(world.where(n)[3] < 3 for n in on), {n: world.where(n) for n in (name, *on)}
    assert name != "peg" or world.stacked() == list(on)


def test_the_simulator_counts_a_ring_that_is_on_whichever_way_up(rings_bench):
    """2026-12-31: two runs were called wrongly done although both rings were on the post: the tall one upside down, which cannot be told from upright; the flat one 5 degrees askew, the
    tall one 2 mm higher on it. A ring that hangs on the top of the post, or lies beside it, still does not count."""
    world, robot, hand = rings_bench(on=("flat", "tall"))
    parts, (x, y) = world.parts, world.where("peg")[:2]
    level = parts.base_height + parts.rings["flat"].height
    said, plain = {}, world.where
    world.where = lambda name: said.get(name) or plain(name)
    assert world.stacked() == ["flat", "tall"]
    said["tall"] = (x, y, level + parts.rings["tall"].height, 180.0)
    assert world.stacked() == ["flat", "tall"]
    said.update(flat=(x, y, parts.base_height + 0.3, 5.4), tall=(x, y, level + 1.9, 2.6))
    assert world.stacked() == ["flat", "tall"]
    for wrong in ((x, y, level + 9.0, 3.0), (x + 40.0, y, 0.0, 0.0), (x, y, level + 1.9, 12.0)):
        said["tall"] = wrong
        assert world.stacked() == ["flat"], wrong


@pytest.mark.parametrize("peg, foot, axis", [((258.0, -28.0), (190.0, 116.0), (0.3, 0.95)), ((315.0, -10.0), (180.0, -90.0), (-0.9, 0.44)), ((250.0, 90.0), (230.0, -60.0), (0.5, -0.87))])
def test_a_ring_lying_on_the_table_is_not_on_the_post(rings_bench, peg, foot, axis):
    """Right below the lens the post looks the same with the flat ring alone and with both on it, and the photo was explained the way that leaves nothing missing: with the tall ring lying on its side
    beside it, 172 of 446 photos said both were on, and a run that had dropped it was called done (2026-12-31, simulation)."""
    world, robot, hand = rings_bench(spots={"peg": peg, "flat": peg, "tall": (560.0, -80.0)}, on=("flat",))
    look = lambda: look_at_parts(Scene(world.frame()[0], robot.cam, robot.rig, shadow=False), hand.parts)
    _lay_down(world, robot, "tall", foot, np.array(axis) / np.hypot(*axis))
    view = look()
    assert view.on == ("flat",) and "tall ring" in view.note and np.hypot(*(view.peg - robot.cam.to_robot(peg))) < 6, view
    world.lay(peg=peg, flat="peg", tall="peg")
    assert look().on == ("flat", "tall") and not look().note


def test_a_carried_ring_that_stops_in_the_air_is_set_down_after_all(rings_bench, monkeypatch):
    """A stiff joint feels like a touch: carried to where it was to be stood up, the ring stopped 24 mm above the desk, the fingers opened, and leaning back from up there was out of reach. With
    joints like the real ones that ended every second rescue (2026-12-31, simulation)."""
    world, robot, hand = rings_bench(spots={"peg": (560.0, 0.0), "flat": (560.0, 80.0), "tall": (560.0, -80.0)}, **LOOSE, grip_torque=0.35)
    what, raiser = _lay_down(world, robot, "tall", (250.0, -20.0), np.array((-0.17, -0.985))), Raiser(hand)
    go, high = raiser.go, []

    def stops_half_way(path, speed, pct, *a, **k):
        if speed == 0.4 and len(path) == 14 and not high:
            done = go(path[:4], speed, pct, *a, **k)
            high.append(raiser.state(raiser.pinched[1])[2])
            return done
        return go(path, speed, pct, *a, **k)
    monkeypatch.setattr(raiser, "go", stops_half_way)
    seen = what.find(hand.snap(hand.aside()))
    raiser.stand(what, seen[0], seen[1])
    robot.arm.idle(0.5)
    lean = world.where("tall")[3]
    assert high and high[0] > 35 and min(lean, 180 - lean) < 3, (high, world.where("tall"))


@pytest.mark.parametrize("helps", [True, False])
def test_a_run_puts_a_fallen_ring_right_before_it_asks_a_person(rings_bench, monkeypatch, helps):
    """A tall ring that slips off on its way onto the post lies on its side. One run used to end there and ask for help; the unattended rounds had long been standing it up again by themselves."""
    from gso101 import cycles
    from gso101.stack_task import LocalStackBrain, StackRunner
    world, robot, hand = rings_bench(spots={"peg": (212.0, 80.0), "flat": (212.0, 80.0), "tall": (560.0, -80.0)}, on=("flat",), **LOOSE, grip_torque=0.35)
    _lay_down(world, robot, "tall", (240.0, -20.0), np.array([-0.17, -0.985]))
    said = []
    if not helps:
        monkeypatch.setattr(cycles, "recover", lambda *a: False)
    run = StackRunner(robot, LocalStackBrain(), hand.task, None, None, said.append)
    status = run.run(8)
    assert (status, world.stacked()) == (("done", ["flat", "tall"]) if helps else ("stopped", ["flat"])), said
    assert any("put right" in line for line in said) == helps and run.messes == (1 if helps else 1), said


def test_a_ring_left_in_the_hand_is_put_right_before_giving_up(rings_bench, monkeypatch):
    """A ring could go neither onto the post nor back to where it came from, and the run ended with the ring in the hand; the unattended rounds had long been setting it down somewhere else and carrying on."""
    from gso101.stack_task import LocalStackBrain, StackRunner
    world, robot, hand = rings_bench()
    said, failed, stack = [], [], Stacker.stack

    def cannot_put_it_down(self, view, name, *a, **k):
        if failed:
            return stack(self, view, name, *a, **k)
        failed.append(name)
        self.pick(name, view.rings[name], 0.0)
        raise SkillError("blocked", "touched something while putting it on the table; stopped")
    monkeypatch.setattr(Stacker, "stack", cannot_put_it_down)
    run = StackRunner(robot, LocalStackBrain(), hand.task, None, None, said.append)
    assert run.run(8) == "done" and world.stacked() == ["flat", "tall"] and failed == ["flat"] and run.messes == 1, said


@pytest.mark.parametrize("photo, spot, want", [
    ("both", (60.0, 150.0), {"peg": ((227, 72), (-0.56, 0.83)), "tall": ((245, 54),)}),
    ("apart", (-60.0, 150.0), {"peg": ((224, 70), (-0.45, 0.89)), "tall": ((266, -59),)})])
def test_recognises_what_fell_over_in_real_photos(rings_task, photo, spot, want):
    """Photos of fallen parts on the real arm (2026-12-26): in one the post and the tall ring touch and merge into one patch; in the other the tall ring on its side used to be mistaken for a standing post."""
    folder = ROOT / "tests" / "data" / "fallen"
    rig, parts = sim_rig(), Parts.from_task(rings_task)
    eye = type("Hand", (), {"robot": type("Robot", (), {"rig": rig})})
    scene = Scene(cv2.imread(str(folder / f"{photo}.jpg")), Table.load(folder / "table_20261226.json").camera, {**rig, "arm_shadow_mm": Stacker._shadow(eye, *spot)})
    view = look_at_parts(scene, parts)
    down = {w.name: (w, foot, axis) for w, foot, axis in fallen(scene, parts, view)}
    assert set(down) == {"peg", "tall"} and view.peg is None and not view.rings and down["peg"][0].on == ("flat",)
    what, foot, axis = down["peg"]
    assert np.hypot(*(foot - want["peg"][0])) < 5 and axis @ want["peg"][1] > 0.98
    what, foot, axis = down["tall"]
    middle = foot + axis * what.length / 2
    assert np.hypot(*(middle - want["tall"][0])) < 5


def test_a_tall_ring_far_from_below_the_camera_is_not_taken_for_a_fallen_one(rings_task):
    """Real arm, 2027-01-01: 41 cm out one looks into its hole from the side and sees the lit wall. On average that was 6 darker than the face, just at the limit, so every other photo said that it may be
    lying on its side. A ring that does lie, in a real photo from 2026-12-26, has nothing dark in its middle at all."""
    parts, rig, data = Parts.from_task(rings_task), sim_rig(), ROOT / "tests" / "data"
    photo, table = cv2.imread(str(data / "far_ring" / "far.jpg")), Table.load(data / "far_ring" / "table.json")
    for brighter in (0.7, 1.0, 1.2):
        scene = Scene(np.clip(photo * brighter, 0, 255).astype(np.uint8), table.camera, rig)
        view = look_at_parts(scene, parts)
        assert not view.note and view.peg is not None and set(view.rings) == {"flat", "tall"}, view.note
        assert hole_depth(scene, parts.rings["tall"], next(p for what, p, _ in view.seen if what == ("ring", "tall"))) > 10
    camera = Table.load(data / "fallen" / "table_20261226.json").camera
    scene = Scene(cv2.imread(str(data / "fallen" / "apart.jpg")), camera, rig)
    middle = camera.to_table([[775.0, 398.0]], parts.rings["tall"].outer / 2)[0]
    assert max(hole_depth(scene, parts.rings["tall"], middle + [a, b]) for a in (-4, 0, 4) for b in (-4, 0, 4)) < 3


def test_a_ring_seen_through_its_hole_is_still_there(rings_bench):
    """Seen from straight above, the hole of a ring shows mat. Nothing in the hole does not mean there is no ring here: it used to be overlooked, and a tall ring being stood up was put down on it."""
    world, robot, hand = rings_bench(spots={"peg": (216.0, 97.0), "flat": (266.0, 4.0), "tall": (560.0, -80.0)})
    _lay_down(world, robot, "tall", (201.0, -93.0), np.array([0.93, 0.36]))
    view, down, odd = _survey(hand)
    assert set(view.rings) == {"flat"} and view.peg is not None and [w.name for w, *_ in down] == ["tall"] and not odd
    scene = hand.snap(hand.aside())
    assert sorted(min(np.hypot(*(p - q)) for q in (view.peg, view.rings["flat"], (218, -86))) < 15 for p in _things(scene)) == [True] * 3


def test_a_heap_is_not_a_standing_peg(rings_bench):
    """The post with the flat ring has fallen and the tall ring lies against the back of its base: merged into one patch, it looks like a standing post with the tall ring on. Both must be recognised as fallen."""
    world, robot, hand = rings_bench(spots={"peg": (560.0, 0.0), "flat": (560.0, 80.0), "tall": (560.0, -80.0)})
    _lay_down(world, robot, "peg", (245.0, -68.0), np.array([-0.897, -0.442]), ("flat",))
    _lay_down(world, robot, "tall", (251.0, -59.0), np.array([0.98, 0.199]))
    view, down, _ = _survey(hand)
    assert view.peg is None and not view.rings and {w.name: w.on for w, *_ in down} == {"peg": ("flat",), "tall": ()}


@pytest.mark.parametrize("gap", [5.0, 0.3])
def test_standing_close_together_is_not_fallen(rings_bench, gap):
    """Two things standing properly, a few mm apart or even touching: both must be recognised as standing, not pinched as if fallen."""
    b = np.radians(35.0)
    tall = (215.0 + (33.25 + gap) * np.cos(b), -30.0 + (33.25 + gap) * np.sin(b))
    world, robot, hand = rings_bench(spots={"peg": (215.0, -30.0), "flat": (190.0, 95.0), "tall": tall})
    view, down, odd = _survey(hand)
    assert not view.note and not down and set(view.rings) == {"flat", "tall"} and view.on == ()
    assert np.hypot(*(view.rings["tall"] - tall)) < 6 and np.hypot(*(view.peg - (215.0, -30.0))) < 6


def test_moves_a_ring_away_that_stands_too_close(rings_bench):
    """The tall ring is right next to the post with no room for the fingers: take it to free ground so that all three are apart and clearly seen."""
    world, robot, hand = rings_bench(spots={"peg": (215.0, -30.0), "flat": (190.0, 95.0), "tall": (239.0, -2.0)}, **LOOSE, grip_torque=0.35)
    said, steps = [], []
    assert tidy(hand, said.append, steps) and steps == ["tall ring next to something else"], said
    view = hand.look()[1]
    assert not view.note and _apart(world) and np.hypot(*(view.peg - view.rings["tall"])) > 60


def test_pulls_the_tall_ring_off_a_fallen_stack(rings_bench):
    """The whole stack has fallen with the post top towards the base: pull the tall ring out towards the base, then carry it to a reachable spot; it must not be left right by the base."""
    world, robot, hand = rings_bench(spots={"peg": (560.0, 0.0), "flat": (560.0, 80.0), "tall": (560.0, -80.0)}, **LOOSE, grip_torque=0.35)
    what = _lay_down(world, robot, "peg", (206.0, 116.0), np.array([-0.8, -0.6]), ("flat", "tall"))
    _, down, _ = _survey(hand)
    assert [(w.name, w.on) for w, *_ in down] == [("peg", ("flat", "tall"))]
    Raiser(hand).strip(what, *down[0][1:])
    robot.arm.idle(0.5)
    tall, peg = world.where("tall"), world.where("peg")
    assert 120 < np.hypot(tall[0] - 38.8, tall[1]) < 185 and tall[3] > 80 and np.hypot(tall[0] - peg[0], tall[1] - peg[1]) > 60, (tall, peg)


def test_two_photos_are_put_together(rings_task):
    """When moving the arm to either side still hides something, take one photo from each side and merge them; if they disagree, do not merge."""
    parts = Parts.from_task(rings_task)
    peg, flat, tall = np.array([200.0, 60.0]), np.array([230.0, -40.0]), np.array([160.0, -30.0])
    a, b = PartsView(peg, (), {"flat": flat}, "not found: tall ring"), PartsView(None, (), {"flat": flat + 1, "tall": tall}, "the post is partly hidden by the arm")
    both = merged(a, b, parts)
    assert not both.note and set(both.rings) == {"flat", "tall"} and np.allclose(both.peg, peg)
    assert merged(a, PartsView(None, (), {"flat": flat + 20, "tall": tall}, "not found: the post"), parts) is None                     # the same ring is two centimetres apart
    assert merged(PartsView(peg, ("flat",), {}, "not found: tall ring"), PartsView(None, (), {"flat": flat, "tall": tall}, "not found: the post"), parts) is None      # one says on the post, the other says on the table
    assert merged(a, PartsView(None, (), {}, "not found: the post, flat ring, tall ring"), parts).note == "not found: tall ring"


@pytest.mark.parametrize("name, foot, axis, on, up", [
    ("tall", (205.0, 40.0), (0.62, 0.78), (), {"peg": (215.0, -70.0), "flat": (180.0, 120.0)}),
    ("peg", (200.0, -40.0), (0.97, -0.24), ("flat",), {"tall": (225.0, 90.0)}),
    ("peg", (225.0, 30.0), (-0.4, -0.92), (), {"tall": (190.0, 110.0), "flat": (250.0, -80.0)})])
def test_tidies_up_whatever_way_it_fell(rings_bench, name, foot, axis, on, up):
    """Whichever way it fell: turn it square and stand it up, photographing after each step, until all three stand, are clearly recognised and within reach."""
    world, robot, hand = rings_bench(spots={"peg": (560.0, 0.0), "flat": (560.0, 80.0), "tall": (560.0, -80.0), **up}, **LOOSE, grip_torque=0.35)
    axis = np.array(axis) / np.hypot(*axis)
    _lay_down(world, robot, name, foot, axis, on)
    said, steps = [], []
    assert tidy(hand, said.append, steps) and steps, said
    robot.arm.idle(0.5)
    lean = {n: world.where(n)[3] for n in ("peg", "flat", "tall")}
    assert lean["peg"] < 3 and all(min(lean[n], 180 - lean[n]) < 3 for n in ("flat", "tall")), (lean, said)
    view = hand.look()[1]
    assert not view.note and view.on == on
    assert tidy(hand, said.append, more := []) and not more                     # already fine, so do nothing


def test_the_loop_goes_on_after_something_fell(rings_bench, rings_task, tmp_path):
    """The tall ring ends up on its side during continuous rounds: do not stop to wait for a person; stand it up, carry on stacking and unstacking in this round, and record what was tidied."""
    world, robot, hand = rings_bench(**LOOSE, grip_torque=0.35)
    _lay_down(world, robot, "tall", (215.0, -95.0), np.array([0.3, -0.954]))
    said = []
    one = cycle(robot, LocalStackBrain(), rings_task, tmp_path / "a", np.random.default_rng(3), said.append)
    assert one["ready"] and one["on"] and one["complete"] and "tall ring fell" in one["tidied"] and _apart(world), said
    assert [r["ring"] for r in one["rings"] if r["ok"]] == ["flat", "tall"] and "  tidied up, carrying on with stacking" in said


def test_starts_folded_with_the_peg_lying_there(rings_bench, rings_task, tmp_path):
    """Starting with the arm folded and the post lying on the table: if all three are visible and the space straight ahead is empty, rise, stand it up and start from the beginning. With something straight ahead or something not visible, do not rise."""
    world, robot, hand = rings_bench(spots={"peg": (560.0, 0.0), "flat": (225.0, 95.0), "tall": (200.0, -125.0)}, **LOOSE, grip_torque=0.35)
    robot.rest()
    _lay_down(world, robot, "peg", (246.0, -20.0), np.array([-0.94, 0.342]))
    assert robot.at_rest() and not can_rise(hand, hand.look()[0])              # it lies straight ahead, rising would sweep it
    _lay_down(world, robot, "peg", (250.0, -45.0), np.array([-0.17, -0.985]))
    scene = hand.look()[0]
    assert can_rise(hand, scene)
    world.lay(tall=(560.0, 80.0))
    assert not can_rise(hand, hand.look()[0])                                   # one is missing: it may be right under the arm
    world.lay(tall=tuple(robot.cam.from_robot((200.0, -125.0))))
    robot.arm.idle(0.5)
    said = []
    made, good = run_cycles(robot, LocalStackBrain(), rings_task, tmp_path / "many", 1, False, seed=5, say=said.append)
    assert (made, good) == (1, 1) and "tidying it before starting" in said[0] and _apart(world), said


def test_knows_what_the_arm_really_hides(rings_bench):
    """The hidden regions were measured from real photos: with the arm aside to the right, the front left of the base is visible; where the arm itself sits does not count as visible."""
    _, _, hand = rings_bench()
    inside = lambda spot, p: cv2.pointPolygonTest(hand._shadow(*spot), p, True)
    assert inside((-60.0, 150.0), (160.0, 60.0)) < -30 and inside((60.0, 150.0), (150.0, -40.0)) < -30
    assert inside((60.0, 150.0), (100.0, 180.0)) > 5 and inside((-60.0, 150.0), (140.0, -170.0)) > 5 and inside((60.0, 150.0), (50.0, 0.0)) > 5


def test_drags_a_far_peg_back(rings_bench):
    """After several misses in a row the post can be pushed 27 cm out, where vertical fingers cannot reach the base: pinch it leaning forward and drag it back. A tall ring in front is moved aside first."""
    world, robot, hand = rings_bench(spots={"peg": (303.0, -62.0), "flat": "peg", "tall": (222.0, -48.0)}, **LOOSE, grip_torque=0.35)
    said, steps = [], []
    assert tidy(hand, said.append, steps) and steps == ["post too far"] * 2 and "moving that aside first" in said[0], said
    view = hand.look()[1]
    assert not view.note and view.on == ("flat",) and np.hypot(view.peg[0] - 38.8, view.peg[1]) < 225 and world.where("peg")[3] < 3 and world.stacked() == ["flat"]


def test_fetches_a_ring_that_rolled_too_far(rings_bench):
    """A ring rolled beyond vertical reach: pinch it leaning forward, bring it round the outside of the post and put it down nearby."""
    world, robot, hand = rings_bench(spots={"peg": (220.0, 106.0), "flat": (282.0, 166.0), "tall": (187.0, -100.0)}, **LOOSE)
    view, peg = hand.look()[1], world.where("peg")
    with pytest.raises(SkillError):
        hand.plan(view, "flat")
    Raiser(hand).fetch("flat", view.rings["flat"], [view.peg, view.rings["tall"]])
    after = hand.look()[1]
    assert not after.note and np.hypot(*(np.array(world.where("peg")[:2]) - peg[:2])) < 2 and world.where("flat")[3] < 1
    hand.plan(after, "flat")                                                    # now it can be grabbed


def test_fetches_a_far_ring_with_the_camera_inside(rings_bench):
    """A ring rolled far straight ahead: when pinching leaning forward the wrist camera must face inwards; facing out it would hit the table first and the hand could not get down."""
    world, robot, hand = rings_bench(grip_torque=0.35, **LOOSE)
    at = lambda *p: tuple(robot.cam.from_robot(p))
    world.lay(peg=at(218.0, -102.0), flat=at(320.0, 32.0), tall=at(232.0, 115.0))
    robot.arm.idle(0.4)
    said, steps = [], []
    assert tidy(hand, said.append, steps) and steps == ["flat ring too far"] and _apart(world), said


def test_nothing_to_take_off(rings_bench):
    world, robot, hand = rings_bench()
    done = clear(hand, np.random.default_rng(0), lambda *_: None)
    assert done["ok"] and done["off"] == [] and done["tries"] == 0


def test_never_moves_sideways_with_the_ring_still_on_the_post(rings_bench, monkeypatch):
    """Moving sideways when a ring will not come off would drag the post over: let go where it is and report that it was not taken off."""
    world, robot, hand = rings_bench(on=("flat", "tall"))
    straight = Stacker._straight
    monkeypatch.setattr(Stacker, "_straight", lambda self, xy, height, *a: straight(self, xy, min(height, 40.0), *a))      # however it lifts, it only gets 40 mm high
    with pytest.raises(SkillError) as e:
        take_off(hand, hand.look()[1], (230.0, -60.0))
    robot.arm.idle(0.5)
    assert e.value.code == "not_off" and not robot.holding and world.stacked() == ["flat", "tall"]


def test_too_close_together_can_be_told_with_a_ring_missing(rings_bench):
    """The tall ring had fallen over while the flat one was to be moved (2027-01-01, simulation): asked whether things stand too close, the program looked for it among the standing ones and broke off."""
    world, robot, hand = rings_bench()
    seen = hand.look()[1]
    assert not _too_near(hand, PartsView(seen.peg, (), {"flat": seen.rings["flat"]})) and not _too_near(hand, PartsView(seen.peg, (), {"tall": seen.rings["tall"]}))
    assert _too_near(hand, PartsView(seen.peg, (), {"flat": seen.peg + [38.0, 0.0]}))


def test_new_places_leave_room_for_everything(rings_bench):
    world, robot, hand = rings_bench(on=("flat", "tall"))
    view, rng = hand.look()[1], np.random.default_rng(1)
    seen = []
    for _ in range(4):
        peg, rings = spread(hand, view, rng)
        spots = [peg, *rings.values()]
        assert min(np.hypot(*(a - b)) for i, a in enumerate(spots) for b in spots[:i]) > 60 and not hand._in_the_way(PartsView(peg, (), rings))
        seen.append(peg)
    assert np.ptp(np.array(seen), axis=0).max() > 15                            # different every time
    again = spread(hand, PartsView(peg, ("flat",), {"tall": rings["tall"]}), rng, move_peg=False, wish=rings)[1]
    assert np.allclose(again["flat"], rings["flat"]) and "tall" not in again    # use the planned place if it still works
    near = PartsView(np.array([186.0, 44.0]), ("flat",), {"tall": np.array([162.0, -38.0])})        # the tall ring that was stood up is close to the base and the folded arm would hit it: it is already placed, so that must not rule out every spot
    assert spread(hand, near, rng)[1]["flat"] is not None
    edge = PartsView(np.array([243.0, 57.0]), ("flat",), {"tall": np.array([240.0, -79.0])})        # the post landed a millimetre or two off, a little close to the folding path: that must not rule out every spot
    assert spread(hand, edge, rng, move_peg=False)[1]["flat"] is not None


def test_keeps_going_round_after_round(rings_bench, rings_task, tmp_path):
    """Stack, unstack, stack again: every round is recorded, and a STOP file stops between rounds. Rings left on the post from last time are taken off first, so every round starts from scratch."""
    world, robot, hand = rings_bench(on=("flat",))
    said = []
    made, good = run_cycles(robot, LocalStackBrain(), rings_task, tmp_path / "many", 2, False, seed=5, say=said.append)
    log = [json.loads(line) for line in (tmp_path / "many" / "cycles.jsonl").read_text().splitlines()]
    assert made == 2 and [r["cycle"] for r in log] == [1, 2] and good == sum(r["complete"] for r in log) >= 1 and _apart(world), said
    assert "taking them off before starting" in said[0] and [[x["ring"] for x in r["rings"]][:2] for r in log] == [["flat", "tall"]] * 2
    assert (tmp_path / "many" / "02").is_dir()
    (tmp_path / "many" / "STOP").touch()
    assert run_cycles(robot, LocalStackBrain(), rings_task, tmp_path / "many", 2, False, say=said.append) == (0, 0)


def test_rests_folded_while_the_motors_are_hot(rings_bench, monkeypatch):
    world, robot, hand = rings_bench()
    heat = iter([58, 58, 50, 43])
    monkeypatch.setattr(robot.arm, "health", lambda: {"temperature_c": {"gripper": next(heat)}}, raising=False)
    monkeypatch.setattr("gso101.cycles.time.sleep", lambda s: None)
    said = []
    cool_down(hand, said.append)
    assert robot.at_rest() and "58 degrees" in said[0]


@pytest.mark.parametrize("turn", [28.0, -24.0])
def test_presses_a_turned_tall_ring_flat_before_letting_go(rings_bench, turn):
    """A tall ring tipped more than twenty degrees between the fingers would fall over if simply set down and released, and the arm could not stand it up by itself."""
    world, robot, hand = rings_bench(**LOOSE, grip_torque=0.35)
    hand.pick("tall", hand.look()[1].rings["tall"])
    hand._glide(hand._straight(hand._bottom()[:2], 40.0))
    m, d, g = world.model, world.data, world.data.body("gripper")
    i, r = m.jnt_qposadr[m.body("tall").jntadr[0]], g.xmat.reshape(3, 3)
    q, spin, about = d.qpos[i + 3:i + 7].copy(), np.zeros(4), g.xpos + r @ [0.005, 0.0, -0.098]
    mujoco.mju_axisAngle2Quat(spin, r[:, 0], np.radians(turn))
    mujoco.mju_mulQuat(d.qpos[i + 3:i + 7], spin, q)
    mujoco.mju_rotVecQuat(d.qpos[i:i + 3], d.qpos[i:i + 3] - about, spin)
    d.qpos[i:i + 3] += about
    mujoco.mj_forward(m, d)
    hand._down_to(np.array(SPOTS["tall"]))
    hand._release()
    robot.arm.idle(0.8)
    assert world.where("tall")[2] < 1 and world.where("tall")[3] < 2, world.where("tall")


def test_puts_down_what_it_still_holds(rings_bench):
    """A fault half way through stacking with the ring still held: put it back on free ground first, then deal with the post."""
    world, robot, hand = rings_bench()
    hand.pick("flat", hand.look()[1].rings["flat"])
    hand._glide(hand._straight(hand._bottom()[:2], hand.robot.travel))
    assert free_hand(hand, lambda *_: None) and not robot.holding
    robot.arm.idle(0.5)
    assert _apart(world)


# ---- what went wrong on the real arm on 2026-12-27 ----
class Gauge:
    """Force gauge: how hard the arm pushes down (N) and how many degrees the base lifts, plus the longest unbroken time above 2.5 N and above 0.5 degrees. The base lifts as soon as it is pushed, so force alone does not show how deep it pressed."""

    def __init__(self, world):
        import mujoco
        m, d = world.model, world.data
        arm = np.array([m.body_rootid[m.geom_bodyid[g]] == m.body_rootid[m.body("gripper").id] for g in range(m.ngeom)])
        self.most, self.longest, self.tilt, self.tipped, self.now, run, force, tick = 0.0, 0.0, 0.0, 0.0, 0.0, [0.0, 0.0], np.zeros(6), world.tick

        def watched():
            tick()
            up = 0.0
            for i in range(d.ncon):
                c = d.contact[i]
                if arm[c.geom1] != arm[c.geom2]:
                    mujoco.mj_contactForce(m, d, i, force)
                    up += float((c.frame.reshape(3, 3).T @ force[:3])[2]) * (1 if arm[c.geom2] else -1)
            tilt = float(world.rocked()) if world.model.njnt and "rock" in [world.model.joint(i).name for i in range(world.model.njnt)] else 0.0
            run[:] = run[0] + 0.02 if up > 2.5 else 0.0, run[1] + 0.02 if tilt > 0.5 else 0.0
            self.most, self.longest, self.tilt, self.tipped, self.now = max(self.most, up), max(self.longest, run[0]), max(self.tilt, tilt), max(self.tipped, run[1]), up

        world.tick = watched


def _glue(world, name="flat"):
    """The post follows the ring wherever it goes unless it hits the table: the ring is jammed on the post. Returns a way to release it."""
    m, d, tick = world.model, world.data, world.tick
    q, v = ({n: a[m.body(n).jntadr[0]] for n in ("peg", name)} for a in (m.jnt_qposadr, m.jnt_dofadr))
    gap = d.qpos[q["peg"]:q["peg"] + 3] - d.qpos[q[name]:q[name] + 3]

    def glued():
        tick()
        to = d.qpos[q[name]:q[name] + 3] + gap
        if to[2] > world.table_z / 1000 + 0.001:
            d.qpos[q["peg"]:q["peg"] + 7], d.qvel[v["peg"]:v["peg"] + 6] = [*to, 1, 0, 0, 0], 0

    world.tick = glued
    return lambda: setattr(world, "tick", tick)


def test_never_presses_the_peg_into_the_desk(rings_bench):
    """Real arm: the ring stuck on the post and lifted the post with it. The program thought it held only the ring, set it down, and kept pressing for four seconds after the base touched the table.
    Now it must notice the post still hanging; and even if it does not, every downward path has a force limit and stops on contact."""
    for blind in (False, True):
        world, robot, hand = rings_bench(on=("flat",), **LOOSE)
        view = hand.look()[1]
        grab(hand, view)                                                        # grip the flat ring on the post, lift it to 9 mm below the post top and glue it to the post, as happened that time
        hand._glide(hand._straight(hand._bottom()[:2], hand.parts.top - 9.0))
        loose = _glue(world)
        hand._lift()
        if blind:
            hand._hangs = lambda *a: False
        gauge, code = Gauge(world), ""
        try:
            hand._down_to(np.asarray(view.peg) + [-15.0, -80.0])
        except SkillError as exc:
            code = exc.code
        assert gauge.longest < 0.3 and gauge.tilt < 1.5 and gauge.tipped < 0.4 and (blind or code == "hanging"), (code, gauge.most, gauge.longest, gauge.tilt, gauge.tipped)
        loose()


def test_a_ring_that_slid_down_in_the_fingers_is_let_go_where_it_stands(rings_bench):
    """Simulation, 2026-12-31: the post, jammed in the tall ring, had pulled it 20 mm down in the fingers. Putting it back it stood on the table while the joints still read 20 mm; that was taken for an obstacle,
    twice, and the arm stopped with the ring in the hand."""
    world, robot, hand = rings_bench()
    view = hand.look()[1]
    hand.pick("tall", view.rings["tall"], 0.0)
    d, k = world.data, world.model.jnt_qposadr[world.model.body("tall").jntadr[0]]
    d.qpos[k + 2] -= 0.018
    mujoco.mj_forward(world.model, d)
    to = np.asarray(view.rings["tall"], float) + [0.0, 45.0 if view.rings["tall"][1] < 0 else -45.0]
    hand._down_to(to)
    hand._release()
    x, y, up, tilt = world.where("tall")
    assert robot.holding is None and np.hypot(x - to[0], y - to[1]) < 8 and up < 0.5 and tilt < 2, (x, y, up, tilt)


def _straight_down(world, hand, r, b, turn, sink=0.0):
    """Clear the table, open the fingers and build a path straight down from travel height to 4 mm above the table. sink is how many mm too low the program believes the table is: the fingertips will hit the real table on the way."""
    world.lay(peg=(560.0, 0.0), flat=(560.0, 80.0), tall=(560.0, -80.0))
    robot, t, local = hand.robot, np.radians(b), np.array([FIXED_FACE_X + 15.0, 0.0, TIP_Z])
    xy = np.array([PAN_AXIS_X + r * np.cos(t), r * np.sin(t)])
    robot.arm.grip(robot.gripper.pct(30.0))
    robot._go(robot._hover_path(hand._reach(xy, robot.travel, local, turn=turn), local))
    robot.env.surface.coef = np.array(robot.env.surface.coef, float) - [sink, 0.0, 0.0]
    return hand._line(robot._ref()[:5], xy, robot.travel + sink, 4.0, local, turn)


SPOTS_DOWN = [(235.0, -20.0, 0.0), (150.0, 25.0, 0.0), (200.0, 40.0, 90.0), (180.0, -35.0, -90.0)]          # distance from the axis, bearing, wrist turn


@pytest.mark.parametrize("spot", SPOTS_DOWN)
def test_stops_at_once_when_it_meets_something_hard(rings_bench, spot):
    """The base just sits on the table and lifts when pushed while the joints carry on down, so nothing seems to be touched: the old limit mostly never triggered and the base lifted more than two degrees.
    Now it turns back on the first touch and comes down slowly once more to confirm; the base hardly lifts and nothing stays pressed after stopping."""
    world, robot, hand = rings_bench(grip_torque=0.35, static={"elbow_flex": (1.6, 2.2)}, **LOOSE)
    path, gauge = _straight_down(world, hand, *spot, sink=15.0), Gauge(world)
    done = hand._glide(path, 0.6)
    robot.arm.idle(0.2)
    assert done.status == "contact" and hand.stops[-1]["real"], (done.status, hand.stops)
    assert gauge.tilt < 1.5 and gauge.tipped < 0.35 and gauge.now < 0.2, (gauge.tilt, gauge.tipped, gauge.now)


@pytest.mark.parametrize("spot", SPOTS_DOWN)
def test_sticky_joints_in_the_air_are_not_taken_for_contact(rings_bench, spot):
    """A joint that sticks for a moment in mid air looks much like a touch. With nothing underneath, the motion must go all the way down."""
    world, robot, hand = rings_bench(grip_torque=0.35, static={"elbow_flex": (1.8, 2.6)}, friction_scale=1.15, **LOOSE)
    path = _straight_down(world, hand, *spot)
    assert hand._glide(path, 0.6).status == "done"
    assert robot.env.heights(hand._q(), robot._gap())[1] < 7.0 and not any(s["real"] for s in hand.stops)


def test_a_false_stop_goes_on_after_a_second_try(rings_bench, monkeypatch):
    """A false stop in mid air: back off a little and come down again; if it gets past, finish the path; only a second stop at the same height counts as a real touch."""
    from gso101 import motion
    world, robot, hand = rings_bench(**LOOSE)
    feel, at = motion._Feel.touched, [40.0, 40.0]

    def jumpy(self, i, *a):
        feel(self, i, *a)
        if at and self.level[min(int(i), len(self.level) - 1)] < at[0]:
            at.pop(0)
            return True
        return False

    monkeypatch.setattr(motion._Feel, "touched", jumpy)
    path = _straight_down(world, hand, *SPOTS_DOWN[0])
    assert hand._glide(path, 0.6).status == "contact" and hand.stops[-1]["real"] and robot.env.heights(hand._q(), robot._gap())[1] > 45
    at[:] = [30.0]
    assert hand._glide(path, 0.6).status == "done" and not hand.stops[-1]["real"] and robot.env.heights(hand._q(), robot._gap())[1] < 7


def _slot_box(cam, xy, yaw):
    """The slot box of task 2 with the white bar in it. xy and yaw are in robot coordinates."""
    a = np.radians(yaw)
    (x, y), far = cam.from_robot(xy), cam.from_robot(np.asarray(xy, float) + [10 * np.cos(a), 10 * np.sin(a)])
    look = 'contype="1" conaffinity="7" friction="0.5 0.005 0.0001" density="450" rgba="0.95 0.95 0.94 1"'
    return (f'<body name="slotbox" pos="{x / 1000:.5f} {y / 1000:.5f} 0.0127" euler="0 0 {np.arctan2(far[1] - y, far[0] - x):.5f}"><freejoint/>'
            f'<geom type="box" size="0.025 0.020 0.015" {look}/><geom type="box" size="0.019 0.004 0.00525" pos="0 0.009 0.02025" {look}/></body>')


def test_keeps_clear_of_other_things_on_the_desk(rings_task):
    """The slot box of task 2 is also on the table (that was the real layout on the evening of 2026-12-27): recognise that it is not one of its own parts, do not put removed rings near it, and finish a round without ever touching it."""
    from sim.stack import bench as desk
    probe, robot = desk(rings_task)
    cam = robot.cam
    probe.close()
    box, peg = np.array([227.0, 88.0]), np.array([255.0, -95.0])
    world, robot = desk(rings_task, more=_slot_box(cam, box, 30.0), **LOOSE)
    world.lay(peg=tuple(cam.from_robot(peg)), flat="peg", tall="peg")
    robot.arm.idle(0.5)
    robot.start()
    hand, at = Stacker(robot, rings_task), world.data.body("slotbox").xpos.copy()
    hand.aside()
    done = clear(hand, np.random.default_rng(0), lambda *_: None)
    _, view = hand.look()
    away = [np.hypot(*(np.asarray(p) - box)) for p in [*view.rings.values(), view.peg]]
    assert done["ok"] and not view.on and min(away) > 75, (done, away)
    assert hand.strange and max(np.hypot(*(p - box)) for p in hand.strange) < 30
    one = cycle(robot, LocalStackBrain(), rings_task, None, np.random.default_rng(1), lambda *_: None)
    assert one["complete"] and np.hypot(*(world.data.body("slotbox").xpos - at)[:2]) < 0.0005, one
    world.close()


def test_starts_by_itself_when_only_the_order_is_wrong(rings_task):
    """The real setup on the morning of 2026-12-28: arm folded, slot box right next to the gripper, tall ring on the post, flat ring beside it. Nothing has fallen: rise, take the tall ring off and do not touch the box."""
    from gso101.cycles import _bare
    from sim.stack import bench as desk
    probe, robot = desk(rings_task)
    cam = robot.cam
    probe.close()
    box = np.array([193.7, 37.9])
    world, robot = desk(rings_task, more=_slot_box(cam, box, 6.0), **LOOSE)
    world.lay(peg=tuple(cam.from_robot((187.0, -84.5))), flat=tuple(cam.from_robot((162.2, -133.6))), tall="peg")
    robot.arm.idle(0.5)
    robot.start()
    hand, at, said = Stacker(robot, rings_task), world.data.body("slotbox").xpos.copy(), []
    assert can_rise(hand, hand.look()[0]) and _bare(hand, np.random.default_rng(2), said.append), said
    view = hand.look()[1]
    assert not view.on and not view.note and np.hypot(*(world.data.body("slotbox").xpos - at)[:2]) < 0.0005, said
    assert min(np.hypot(*(np.asarray(p) - box)) for p in [*view.rings.values(), view.peg]) > 70 and hand.strange
    world.close()


def test_sees_from_above_that_the_peg_came_along(rings_bench, monkeypatch):
    """Without a wrist camera, the post comes along on the ring half way through taking it off: from above, its old place is empty. While the wrist camera works this method is not needed."""
    world, robot, hand = rings_bench()
    peg = robot.cam.to_robot(SPOTS["peg"])
    world.lay(peg=(560.0, 0.0))
    assert not hand._gone(peg)
    frame = robot.arm.frame
    monkeypatch.setattr(robot.arm, "frame", lambda name="top": frame(name) if name == "top" else (_ for _ in ()).throw(RuntimeError("disconnected")))
    assert hand._gone(peg)
    world.lay(peg=SPOTS["peg"])
    assert not hand._gone(peg)


def test_other_things_hidden_by_the_arm_are_remembered(rings_bench):
    """Something hidden by the arm is still remembered; only when its place is visible and empty does it count as taken away."""
    _, robot, hand = rings_bench()
    scene, view = hand.look()
    p = np.array([230.0, 120.0])
    hand.strange[:] = [p]
    hand._remember_strangers(scene, view)
    assert not hand.strange                                         # that place is visible and nothing is there
    hand.strange[:] = [p]
    u, v = np.round(robot.cam.project([[*robot.cam.from_robot(p), 0.0]])[0]).astype(int)
    scene.visible[v - 10:v + 10, u - 10:u + 10] = 0
    hand._remember_strangers(scene, view)
    assert len(hand.strange) == 1


def test_tries_a_light_touch_on_the_bare_desk_first(rings_bench, tmp_path):
    """Before the first use on the real arm: tap a few places on bare table with an empty hand. No false stops in the air, back off at once when going further down, and one line recorded per descent."""
    world, robot, hand = rings_bench(grip_torque=0.35, static={"elbow_flex": (1.6, 2.2)}, **LOOSE)
    run, gauge = StackRunner(robot, LocalStackBrain(), hand.task, tmp_path, **QUIET), Gauge(world)
    assert run.touch() and gauge.tilt < 1.2 and gauge.tipped < 0.2, (gauge.tilt, gauge.tipped)
    rows = [json.loads(line) for line in (tmp_path / "downs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) >= 8 and [r["status"] for r in rows] == ["done", "contact"] * (len(rows) // 2)


def test_a_ring_lost_on_the_way_is_noticed(rings_bench):
    """Real arm: the flat ring sprang out of the fingertips right after lifting, and the program carried on empty-handed and even reported success."""
    world, robot, hand = rings_bench()
    view = hand.look()[1]
    hand.pick("flat", view.rings["flat"])
    world.lay(flat=(560.0, 80.0))
    robot.arm.grip(robot.gripper.pct(10.0))
    with pytest.raises(SkillError) as e:
        hand.hang(view.peg)
    assert e.value.code == "dropped" and not robot.holding


def test_drags_by_a_straight_wall_never_by_the_sloped_base(rings_bench):
    """The base is a slope and squeezes out of the fingers when pinched (it slipped twice on the real arm). With the flat ring on, pinch its sides; otherwise pinch the stem."""
    for on in (("flat",), ()):
        world, robot, hand = rings_bench(on=on, **LOOSE, grip_torque=0.35)
        wide, low = handle(hand.parts, hand.feel, on)
        assert low > hand.parts.base_height and wide == (hand.parts.rings["flat"].outer if on else hand.parts.post)
        view = hand.look()[1]
        to = np.asarray(view.peg) + [-20.0, -45.0]
        shift(hand, view, to)
        robot.arm.idle(0.4)
        at = np.asarray(robot.cam.to_robot(np.array(world.where("peg")[:2])), float)
        assert np.hypot(*(at - to)) < 9 and world.where("peg")[3] < 1 and world.stacked() == list(on), (at, to)


def test_keeps_the_wrist_camera_off_the_arms_own_base(rings_bench):
    """With the wrist at +90 degrees the camera is on the inner side and hits the base when drawing in (it did a dozen times on the real arm); at -90 degrees it faces out and cannot. These positions were measured on the real arm."""
    _, robot, hand = rings_bench()
    raiser, local = Raiser(hand), np.array([FIXED_FACE_X + 13.5, 0.0, TIP_Z + 9.0])
    q = lambda r, h, lean, turn: raiser.solve(raiser._at(0.0, r), h, local, lean, turn, [0.0, 20.0, 30.0, 65.0 - lean, turn])
    assert raiser.jammed(q(132.0, 21.0, 0.0, 90.0)) and raiser.jammed(q(158.0, 23.0, 16.0, 90.0)) and raiser.jammed(q(162.0, 24.0, 28.0, 90.0))
    assert not raiser.jammed(q(172.0, 22.0, 0.0, 90.0)) and not raiser.jammed(q(100.0, 22.0, 0.0, -90.0)) and not raiser.jammed(q(110.0, 33.0, -22.0, -90.0))


def test_puts_the_hand_right_before_scooping(rings_bench):
    """The base rotation joint is stiff and often stops 1 degree off; with the hand 200 mm out that is 3 mm, and the post top hits the edge of the ring. A look and a correction before scooping keep the left-right error under 2 mm."""
    world, robot, hand = rings_bench(static={"shoulder_pan": (1.4, 1.8), "elbow_flex": (1.6, 2.2)}, **LOOSE, grip_torque=0.35)
    off, glide = [], Stacker._glide

    def watched(self, path, speed=None, *a, **k):
        if speed == SWEEP and self.robot.holding and not off:
            ring, peg = (np.asarray(robot.cam.to_robot(np.array(world.where(n)[:2])), float) for n in ("flat", "peg"))
            off.append(float((ring - peg) @ self._out(peg)[1]))
        return glide(self, path, speed, *a, **k)

    Stacker._glide = watched
    try:
        done = hand.stack(hand.look()[1], "flat")
    finally:
        Stacker._glide = glide
    assert abs(off[0]) < 2.0 and done["tries"] == 1 and world.stacked() == ["flat"], (off, done["tries"])


def test_learns_how_far_off_the_wrist_camera_is(rings_bench):
    """Every successful stack shows how far off to the left or right the wrist camera was. The first few are discounted and trust grows with their number; an obvious misreading does not count. On a retry only the real movement of the post is used."""
    _, robot, hand = rings_bench()
    peg = np.array([220.0, 60.0])
    out, left = hand._out(peg)
    assert hand._bias() == 0.0 and (hand._where(peg, peg + left * 2.0, None) - peg) @ left == pytest.approx(1.0)
    for _ in range(8):
        hand._learn({"raw_mm": (peg + left * 1.6 - out * 3.0).tolist(), "seat_mm": peg.tolist()})
    hand._learn({"raw_mm": (peg + left * 9.0).tolist(), "seat_mm": peg.tolist()})
    assert len(robot.learned) == 8 and hand._bias() == pytest.approx(1.28, abs=0.02)
    assert abs((hand._where(peg, peg + left * 1.6, None) - peg) @ left) < 0.4 and abs((hand._where(peg, peg - out * 4.0, None) - peg) @ out) < 1e-6
    before = {"raw_mm": peg + left * 1.6, "aim_mm": peg}
    assert hand._where(peg, peg + left * 1.6 + out * 3.0, before) == pytest.approx(peg + out * 3.0)


def test_what_was_learned_survives_a_restart(rings_bench, tmp_path):
    """The learned offset is saved to disk and used again after a restart."""
    from gso101.stack import remember
    _, robot, hand = rings_bench()
    remember(robot, tmp_path / "wrist_learned.json")
    assert robot.learned == []
    hand = Stacker(robot, hand.task)
    left = hand._out((220.0, 60.0))[1]
    for _ in range(3):
        hand._learn({"raw_mm": (np.array([220.0, 60.0]) + left * 1.5).tolist(), "seat_mm": [220.0, 60.0]})
    robot.learned = []
    remember(robot, tmp_path / "wrist_learned.json")
    assert robot.learned == [1.5, 1.5, 1.5] and Stacker(robot, hand.task)._bias() == pytest.approx(0.9)


def test_a_missed_grip_near_the_end_of_aiming_is_not_wasted(rings_bench, monkeypatch):
    """Real arm: the 9th grip of a calibration measurement closed on nothing and the first 8 were wasted. Now six are enough to compute from."""
    _, robot, hand = rings_bench()
    carry, done = Stacker.carry, []

    def once(self, *a, **k):
        if len(done) == 6:
            raise SkillError("missed", "the fingers closed to 3 mm apart, did not catch the flat ring")
        done.append(1)
        return carry(self, *a, **k)

    monkeypatch.setattr(Stacker, "carry", once)
    marks = aim.measure(hand, lambda *_: None)
    assert len(marks) == 6 and aim.solve(marks)["used"] >= 4


@pytest.mark.parametrize("slope", [(0.0185, 0.0), (0.0, 0.0185), (0.0, -0.0185)])
def test_flat_ring_can_be_gripped_on_a_table_calibrated_a_degree_off_level(rings_bench, slope):
    """On 2026-12-30 the real table came out 1.06 degrees off level: one open finger was planned 0.4 mm below the floor."""
    world, robot, hand = rings_bench()
    robot.env.surface.coef = (robot.env.surface.coef[0], *slope)
    ring = hand.parts.rings["flat"]
    for turn in (0.0, 30.0, -30.0, 45.0, -45.0, 60.0):
        _, down = hand.reach_down("flat", SPOTS["flat"], turn)          # raises if a fingertip would come too low
        low = robot.env.heights(down[-1], ring.outer + 2 * hand.feel["reach_mm"])[1]
        assert low >= hand.feel["tip_mm"]["flat"] - 0.3


def test_a_held_ring_is_measured_although_the_wrist_calibration_is_off(rings_task):
    """Real arm, 2026-12-30: with OFF_EYE no angle of the held tall ring could be measured (match 0.05), the picture comparison took the moving background for the ring moving, and a level ring already 10 mm down the post was put back on the table. Anchored on the picture taken at the grip, the same calibration measures it."""
    grip, low_a, low_b = (cv2.imread(str(ROOT / "tests/data/base" / f"held_real_{k}.jpg")) for k in ("grip", "low_a", "low_b"))
    ring, off = Parts.from_task(rings_task).rings["tall"], WristCam(OFF_EYE)
    assert ring_in_hand(off, low_a, ring, 12.0)[2] < MATCH
    cam = anchored(off, grip, ring, 12.0)
    level = ring_in_hand(cam, grip, ring, 12.0)[0]
    for image in (grip, low_a, low_b):
        turn, _, match, _ = ring_in_hand(cam, image, ring, 12.0)
        assert match >= MATCH and abs(turn - level) < LEVEL, (match, turn)


def test_nudges_onto_the_post_without_setting_the_ring_down(rings_bench, monkeypatch):
    """Scooped 7.5 mm too far out, the tall ring comes to rest on top of the post: stay against it, move over until the hole lines up, and let it down. Also with the wrist calibration off, and never by way of the table."""
    world, robot, hand = rings_bench(on=("flat",))
    hand.wrist = WristCam(OFF_EYE)
    truth = np.array(robot.cam.to_robot(world.where("peg")[:2]))      # aim by the truth plus a known error: what the simulated wrist camera reads differs a little between computers
    monkeypatch.setattr(Stacker, "_where", lambda self, *_: truth + self._out(truth)[0] * 7.5)
    for table in ("_set_upright", "_put_back"):
        monkeypatch.setattr(Stacker, table, lambda *_: pytest.fail("put down on the table"))
    done = hand.stack(hand.look()[1], "tall")
    assert world.stacked() == ["flat", "tall"] and done["tries"] == 1 and done["log"][0]["hops"] >= 1, done["log"]
    assert all(fall["kept"] and fall["match"] >= MATCH for fall in done["log"][0]["falls"]), done["log"][0]["falls"]


def test_a_ring_set_down_to_level_is_not_carried_back(rings_bench, monkeypatch):
    """Real arm, 2026-12-30: after gripping it again beside the post the angle could not be read, so the ring was carried back to where it had first stood, set down, looked for and picked up a third time before the next try."""
    world, robot, hand = rings_bench()
    hang, picks, pick, backs, put, tried = Stacker.hang, [], Stacker.pick, [], Stacker._put_back, []
    monkeypatch.setattr(Stacker, "pick", lambda self, *a: (picks.append(a[0]), pick(self, *a))[1])
    monkeypatch.setattr(Stacker, "_put_back", lambda self, *a: (backs.append(1), put(self, *a))[1])
    monkeypatch.setattr(Stacker, "_now_tilt", lambda self: None)

    def once(self, peg, *a):
        if not tried:
            tried.append(1)
            self._travel(self.robot._hover_path(self._reach(peg, self.robot.travel, self.held, turn=0.0), self.held))
            return "turned", {"top_mm": -6.8, "met": "heavy", "turn_deg": 20.0, "peg_mm": list(peg), "crooked": True}
        return hang(self, peg, *a)

    monkeypatch.setattr(Stacker, "hang", once)
    done = hand.stack(hand.look()[1], "flat")
    assert picks == ["flat", "flat"] and not backs and done["tries"] == 2 and world.stacked() == ["flat"], (picks, backs)


def _sideways_at_closing(world, hand, monkeypatch):
    """Pick the flat ring; return how far (mm) across the jaws the hand was from the ring's true centre when they closed."""
    truth = np.array(hand.robot.cam.to_robot(world.where("flat")[:2]))
    off, grip, ring = [], hand.arm.grip, hand.parts.rings["flat"]

    def close(pct, *a):
        if pct == 0.0 and not off:
            q = hand._q()
            jaws = hand.kin.pose(q)[1][:2, 0] / np.linalg.norm(hand.kin.pose(q)[1][:2, 0])
            here = hand.kin.point(q, grasp_point(ring.outer, hand.feel["reach_mm"]))[:2] - truth
            off.append(float(abs(here[0] * jaws[1] - here[1] * jaws[0])))
        return grip(pct, *a)

    view = hand.look()[1]
    monkeypatch.setattr(hand.arm, "grip", close)
    hand.pick("flat", view.rings["flat"])
    return off[0]


def test_a_hover_reading_to_one_side_does_not_shift_the_grip(rings_bench, monkeypatch):
    """Real arm, 2026-12-30: above the ring the pan read 4.8 mm short, that much was added to the way down, the next command went all the way, and the narrow fingertips flicked the flat ring out."""
    world, _, hand = rings_bench()
    monkeypatch.setattr(Stacker, "_short", lambda self, xy, local: self._out(xy)[1] * 6.0)
    assert _sideways_at_closing(world, hand, monkeypatch) < 2.5 and hand.robot.holding


def test_the_pan_is_turned_back_before_closing(rings_bench, monkeypatch):
    """Whatever left the hand 5 mm to one side at the bottom (a sticking pan), it is put right before the fingers close."""
    world, _, hand = rings_bench()
    to_grip = Stacker._to_grip
    monkeypatch.setattr(Stacker, "_to_grip", lambda self, name, start, xy, turn: to_grip(self, name, start, np.asarray(xy, float)[:2] + self._out(xy)[1] * 5.0, turn))
    assert _sideways_at_closing(world, hand, monkeypatch) < 2.5 and hand.robot.holding


def test_a_wrist_reading_that_fits_the_measured_offset_is_used(rings_bench, monkeypatch):
    """Real arm, 2026-12-30: the overhead photo was 6.3 mm off (tools/check_wrist.py had said so), so the wrist camera, which was right, disagreed by more than AGREE and was ignored."""
    world, robot, hand = rings_bench()
    truth = np.array(robot.cam.to_robot(world.where("flat")[:2]))
    robot.cam.correction[:, 2] -= (5.0, 5.0)                        # the photo now reads everything 7 mm short and to the right
    robot.table.report["wrist"] = {"offset_mm": [5.0, 5.0]}
    seen = hand.look()[1].rings["flat"]
    assert np.hypot(*(seen - truth)) > 6.0
    off, grip, ring = [], hand.arm.grip, hand.parts.rings["flat"]

    def close(pct, *a):
        if pct == 0.0 and not off:
            off.append(float(np.linalg.norm(hand.kin.point(hand._q(), grasp_point(ring.outer, hand.feel["reach_mm"]))[:2] - truth)))
        return grip(pct, *a)

    monkeypatch.setattr(hand.arm, "grip", close)
    hand.pick("flat", seen)
    assert off[0] < 5.0 and hand.robot.holding      # the old code closed 9 mm off; how close the new one gets differs a little between computers (4.2 mm on Linux)


def test_a_ring_beyond_the_upright_hand_is_brought_nearer_first(rings_bench, monkeypatch):
    """2026-12-30: a flat ring 27.5 cm out was refused. With workspace.far_mm the hand leans out, sets it down nearer and stacking goes on as usual."""
    world, robot, hand = rings_bench(spots={**SPOTS, "flat": (370.0, -20.0)})
    monkeypatch.setitem(robot.rig["workspace"], "far_mm", 420.0)
    monkeypatch.setattr(robot.env, "far", 420.0)
    said = []
    hand.say = said.append
    hand.stack(hand.look()[1], "flat")
    assert world.stacked() == ["flat"] and any("bringing it nearer" in line for line in said), said
