"""Task 2: moving the white bar to the other slot."""
import copy
import dataclasses
import json
import re
import sys
import threading

import cv2
import mujoco
import numpy as np
import pytest

from gso101.brain import BrainError, GeminiBrain
from gso101.checks import base_shift
from gso101.config import NOMINAL_CALIBRATION, ROOT, joint_limits, load_yaml
from gso101.drag import BoxTrack
from gso101.kinematics import FIXED_FACE_X, PAN_AXIS_X, Unreachable
from gso101.skills import Robot, SkillError
from gso101.slot_eye import SURE, SlotEye
from gso101.slots import SIDES, BoxView, Slots, close_up, look_at_box, other, shade
from gso101.swap import Swapper
from gso101.swap_task import GeminiSwapBrain, LocalSwapBrain, SwapDecision, SwapRunner, parse_swap
from gso101.table import Table
from gso101.vision import Scene
from gso101.wrist import WristCam
from sim import watch
from sim.history import camera
from sim.slots import SlotWorld
from sim.swap import bench, layout, trials, turned
from test_brain import fake_api  # noqa: F401

QUIET = dict(say=lambda *_: None)
# tests use fixed sizes so later config changes do not affect them. To check the configured sizes, use python -m sim.swap
SIZES = {"box": {"length_mm": 50, "width_mm": 40, "height_mm": 30}, "slot": {"length_mm": 40, "width_mm": 10, "depth_mm": 19.5, "wall_mm": 10},
         "bar": {"length_mm": 38, "thick_mm": 8, "height_mm": 30}}


@pytest.fixture(scope="session")
def slots_task():
    return {**load_yaml("config/tasks/slot_swap.yaml"), **copy.deepcopy(SIZES)}


@pytest.fixture
def swap_bench(slots_task):
    """The arm already swung aside to the left, the box straight ahead."""
    made = []

    def make(box=(225.0, 10.0, -6.0), bar="left", **kw):
        made.append(bench(slots_task, None, (560.0, 200.0, 0.0), bar, **kw))
        world, robot = made[-1]
        Swapper(robot, slots_task).aside()
        world.set_box(*box, bar)
        return world, robot

    yield make
    for world, _ in made:
        world.close()


class Says:
    """A model answering from a script."""
    name = "script"

    def __init__(self, *answers):
        self.answers = list(answers)

    def decide(self, *_):
        bar, action, to = self.answers.pop(0)
        return SwapDecision(seen="", bar_slot=bar, action=action, to_slot=to, reason="test")


# ---- sizes ----
@pytest.mark.parametrize("part, key, value, why", [("slot", "width_mm", 7.9, "slot width"), ("slot", "length_mm", 36, "slot length"), ("bar", "height_mm", 21, "cannot hold"),
                                                   ("slot", "wall_mm", 24, "do not fit"), ("slot", "depth_mm", 31, "slot depth")])
def test_sizes_that_cannot_be_right_are_refused(slots_task, part, key, value, why):
    task = copy.deepcopy(slots_task)
    task[part][key] = value
    with pytest.raises(ValueError, match=why):
        Slots.from_task(task)


# ---- seeing ----
OPEN_VIEW = [[0, -75], [110, -75], [110, 75], [0, 75]]          # arm folded in the photo, hiding only near the base


@pytest.mark.parametrize("sticker", [False, True])
def test_finds_the_box_and_the_slot_with_the_bar(swap_bench, slots_task, sticker):
    """The bar is as white as the box; it must be recognised with nothing stuck on it, and with blue tape too."""
    world, robot = swap_bench(sticker=sticker)
    hand = Swapper(robot, slots_task)
    for i, (x, y, off) in enumerate([(200, 50, -15), (260, -50, 3), (190, 0, 0), (270, 55, -30), (230, -30, 20), (215, 60, -5)]):
        yaw = np.degrees(np.arctan2(y, x - PAN_AXIS_X)) + off
        world.set_box(x, y, yaw, SIDES[i % 2])
        scene, view = hand.look()
        assert view is not None, scene.notes
        assert np.hypot(view.xy_mm[0] - x, view.xy_mm[1] - y) < 4 and abs(view.yaw_deg - yaw) < 1.5 and view.bar == SIDES[i % 2]     # the fingers leave 5 mm on each side


@pytest.mark.parametrize("name, bar, yaw", [("straight", "left", -3), ("turned", "right", -24), ("bright", "left", 0), ("dim", "left", 0)])
def test_reads_real_photos_without_any_sticker(rig, slots_task, name, bar, yaw):
    """Real photos, nothing stuck on the bar. The first two are old low-resolution ones from 12-20, the last two from 12-24, with all lamps on and some off."""
    folder = ROOT / "tests" / "data" / "slots"
    cam = Table.load(folder / "table_20261224.json").camera if name in ("bright", "dim") else camera("ep_060")
    scene = Scene(cv2.imread(str(folder / f"{name}.jpg")), cam, {**rig, "arm_shadow_mm": OPEN_VIEW})
    view = look_at_box(scene, slots_task)
    dark = shade(scene, view.found, Slots.from_task(slots_task), view.yaw_table_deg)
    assert view.found.score > 0.9 and abs(view.yaw_deg - yaw) < 4 and view.bar == bar
    assert dark[bar] < 8 and dark[other(bar)] > 11


@pytest.mark.parametrize("name, bar, box, yaw", [("pink", "right", (217, 92), -24), ("all_lamps", "left", (184, -98), -26)])
def test_reads_the_photos_that_stopped_the_scored_runs(rig, slots_task, name, bar, box, yaw):
    """Real desk, 2026-12-30. One lamp off: in the dim part of the mat white comes out pink and only a corner of the box counted as white, outline match 0.75. All lamps on: the empty slot has no shadow left and looked as white as the bar."""
    folder = ROOT / "tests/data/slots"
    scene = Scene(cv2.imread(str(folder / f"{name}.jpg")), Table.load(folder / "table_20261230.json").camera, rig)
    view = look_at_box(scene, slots_task)
    assert view is not None and view.bar == bar and np.hypot(*(view.xy_mm - box)) < 2 and abs(view.yaw_deg - yaw) < 3, scene.notes


def test_strong_close_up_makes_the_empty_slot_stand_out(rig, slots_task):
    """In the original the empty slot is only a tenth darker than the box top, and Gemini got it wrong once. The close-up shown to it must make the empty slot clearly grey and keep the bar white."""
    folder = ROOT / "tests" / "data" / "slots"
    scene = Scene(cv2.imread(str(folder / "dim.jpg")), Table.load(folder / "table_20261224.json").camera, {**rig, "arm_shadow_mm": OPEN_VIEW})
    view = look_at_box(scene, slots_task)

    def levels(picture):
        light = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
        return np.median(light[300:480, 260:330]), np.median(light[300:480, 450:510])          # the bar in the left slot, the floor of the empty right slot

    (bar, floor), (bar2, floor2) = levels(close_up(scene, view)), levels(close_up(scene, view, strong=True))
    assert bar - floor < 40 and bar2 - floor2 > 70


def test_says_so_when_it_cannot_tell(swap_bench, slots_task):
    world, robot = swap_bench()
    j = world.model.body("bar").jntadr[0]
    world.data.qpos[world.model.jnt_qposadr[j]:][:3] = [0.55, 0.3, 0.1]                 # someone took the bar away
    robot.arm.idle(0.5)
    scene, view = Swapper(robot, slots_task).look()
    assert view.bar is None and "empty" in view.note
    u, v = (int(c) for c in view.found.pixel)
    scene.image[v - 40:v + 40, u - 40:u + 40] = scene.image[v - 40:v + 40, u - 40:u + 40].max(axis=(0, 1))      # light too strong, no shadow in the slot
    assert look_at_box(scene, slots_task).bar is None


@pytest.mark.parametrize("x, y, clear", [(200, 10, False), (235, -10, False), (225, 62, True), (180, -90, True)])
def test_checks_before_the_first_move_that_the_box_is_not_in_the_way(slots_task, x, y, clear):
    """Folded, the gripper rests straight ahead; a box there would be hit by raising the hand. Look first, do not move if in the way, and ask the person to move it."""
    world, robot = bench(slots_task, box=(x, y, float(np.degrees(np.arctan2(y, x - PAN_AXIS_X))) - 15), bar="left")
    before = robot.arm.state()["ref"]
    scene, view = Swapper(robot, slots_task).look()
    if clear:
        assert view.bar == "left" and world.box[0] == pytest.approx(x, abs=0.5) and world.box[1] == pytest.approx(y, abs=0.5)
    else:
        assert view is None and "move the slot box" in scene.notes[-1] and robot.arm.state()["ref"] == before
        said = []
        assert SwapRunner(robot, LocalSwapBrain(), slots_task, say=said.append).step() == "stopped" and "move the slot box" in said[-1]
    world.close()


@pytest.mark.parametrize("box, bar", [((187.0, -112.0, -89.0), "left"), ((220.0, 92.0, -4.0), "right"), ((177.0, -117.0, -67.0), "right")])
def test_goes_straight_to_the_box_and_straight_home(slots_task, box, bar):
    """In the scored runs of 2026-12-30 the arm first swung 60 degrees to the left for a second photo, whichever side the box was on, and again before folding. The first photo shows all it needs: from rest to the box and back, nothing else."""
    world, robot = bench(slots_task, box=box, bar=bar)
    robot.start()
    folded, snap = [], robot.snap
    robot.snap = lambda hidden: (folded.append(robot.at_rest()), snap(hidden))[1]
    run = SwapRunner(robot, LocalSwapBrain(), {**slots_task, "to": "other", "wrist_sides": [1]}, **QUIET)
    assert run.run(10) == "done" and world.seated_in() == other(bar) and robot.at_rest()
    turned = -np.array([row[1] for row in robot.arm._trail])                 # the base joint, left positive
    there = float(np.degrees(np.arctan2(box[1], box[0] - PAN_AXIS_X)))
    assert folded == [True, True] and (np.sign(there) * turned).min() > -4 and (np.sign(there) * turned).max() < abs(there) + 9, (folded, turned.min(), turned.max())
    world.close()


def test_turns_aside_only_when_the_photo_from_rest_is_not_enough(slots_task, monkeypatch):
    """The folded arm's photo shows the box but not which slot the bar is in: then it takes the second look."""
    world, robot = bench(slots_task, box=(190.0, -110.0, -60.0), bar="left")
    robot.start()
    hand, seen = Swapper(robot, slots_task), []

    def unclear_at_first(scene, task, facing=None):
        view = look_at_box(scene, task, facing)
        seen.append(1)
        return dataclasses.replace(view, bar=None, note="both slots look alike") if len(seen) == 1 else view

    monkeypatch.setattr("gso101.swap.look_at_box", unclear_at_first)
    view = hand.look()[1]
    assert view.bar == "left" and len(seen) == 2 and robot.arm.state()["ref"][0] < -50
    world.close()


def test_unfolding_keeps_clear_of_what_stands_in_the_way(swap_bench, slots_task):
    """Rising and turning at once is only done where the hand passes well above or beside the box; with something tall right beside the folded gripper it is not."""
    world, robot = bench(slots_task, box=(190.0, -110.0, -60.0), bar="left")
    robot.start()
    hand = Swapper(robot, slots_task)
    view = hand.look()[1]
    *_, above = hand.plan(view, "right")
    path = robot.unfold(above, hand._things(view))
    assert path is not None and np.allclose(path[-1], above) and np.abs(np.diff(np.vstack([robot.rig["arm"]["rest_deg"], *path]), axis=0)).max() < 12
    assert robot.unfold(above, [*hand._things(view), (215.0, -25.0, 20.0, 70.0)]) is None
    world.close()


def test_a_leaning_bar_is_not_called_seated(swap_bench, slots_task):
    world, robot = swap_bench(sticker=True)
    j = world.model.body("bar").jntadr[0]
    i = world.model.jnt_qposadr[j]
    world.data.qpos[i + 2] += 0.02
    world.data.qpos[i:i + 2] += [0.012, 0.0]
    robot.arm.idle(1.0)
    assert world.seated_in() is None
    _, view = Swapper(robot, slots_task).look()
    assert view.bar is None and "crooked" in view.note


# ---- the box can slide ----
def test_the_box_is_not_fixed(swap_bench):
    """On site the box is not glued. In simulation too it must slide when pushed, stop when released, with the bar still in its slot."""
    world, robot = swap_bench(box=(225.0, 10.0, 0.0), box_g=30.0, desk=0.4)
    body = world.model.body("slots").id
    for force, slides in ((0.08, False), (0.2, True)):          # friction is about 0.4 x (30 + 6) g = 0.14 N
        x = world.box[0]
        world.data.xfrc_applied[body, 0] = force
        robot.arm.idle(0.1)
        world.data.xfrc_applied[body, 0] = 0
        robot.arm.idle(0.3)
        assert (world.box[0] - x > 3) == slides
    x = world.box[0]
    robot.arm.idle(0.5)
    assert abs(world.box[0] - x) < 0.5 and world.seated_in() == "left"


def test_knows_where_the_box_went_from_the_way_the_bar_moved(slots_task):
    """A 1 mm gap on each side. Pushed farther than the gap, the slot wall touches the bar and fixes the box position; moving within the gap, the box does not move."""
    geo = Slots.from_task(slots_task)
    track = BoxTrack(geo, "left", (225.0, 20.0), 0.0)
    assert track.slot()[2][:2].min() > 1.5                      # at first neither direction is known
    for step in np.arange(0, 6.01, 0.1):
        track.move((225.0 + step, 20.0), 0.0)
    for step in np.arange(0, 7.01, 0.1):
        track.move((231.0, 20.0 + step), 0.0)
    centre, yaw, spread = track.slot()
    assert np.allclose(centre, [230.0, 26.0], atol=0.15) and abs(np.degrees(yaw)) < 0.2 and spread[:2].max() < 0.1
    for xy in ((229.2, 26.0), (230.8, 26.0), (230.0, 25.2), (230.0, 26.8)):
        track.move(xy, 0.0)
    assert np.allclose(track.slot()[0], centre)
    for turn in np.arange(0, 12.1, 0.2):                        # twist 12 degrees in place: 3 degrees of play in the gap, the box turns by the rest
        track.move(centre, np.radians(turn))
    assert abs(np.degrees(track.slot()[1]) - 9.0) < 0.3


@pytest.mark.parametrize("seed", [41, 42])
def test_keeps_track_of_a_real_sliding_box(slots_task, seed):
    """After pulling out, how far the estimated slot centre is from the true one in simulation. Insertion leaves only 1 mm on each side."""
    rng = np.random.default_rng(seed)
    world, robot = bench(slots_task, box=(225.0, 70.0, 5.0), bar="left", seed=seed, box_g=rng.uniform(20, 50), desk=rng.uniform(0.25, 0.6))
    hand = Swapper(robot, slots_task)
    view = hand.look()[1]
    hand._grasp(view, "right")
    seat = hand._draw(view)
    box, bar = (world.data.body(n) for n in ("slots", "bar"))
    turn = box.xmat.reshape(3, 3).T                             # the hand tilts a few degrees and the bar with it, so compare the centres of the bottom edge; the bar's own centre would be off by nearly 1 mm
    x, y, _ = turn @ (bar.xpos - 0.015 * bar.xmat.reshape(3, 3)[:, 2] - box.xpos) * 1000
    off = hand.kin.point(hand._q(), hand.foot)[:2] - seat.xy    # how far the bar's bottom edge is now from the estimated slot centre; a relative comparison, independent of calibration error
    assert world.bar_state()[2] > 19.5 and world.box_lift()[0] < 0.5
    assert abs(x - off @ seat.along) < 0.7 and abs(y - world.geo.y("left") - off @ seat.across) < 0.7
    world.close()


# ---- motions ----
@pytest.mark.parametrize("seed, gap", [(11, 0.8), (13, None), (14, None)])
def test_swaps_there_and_back(slots_task, seed, gap):
    """Swap back and forth without laying out again. The box may be nudged a little but must not be dragged along."""
    out = trials(seed, gap, task=slots_task, stay=True)
    assert len(out) == 2 and all(r["ok"] and r["seen"] == r["now"] and not r["held"] for r in out), out
    assert {r["from"] for r in out} == set(SIDES) and max(r["moved"] for r in out) < 20


@pytest.mark.parametrize("seed", [21, 22, 23])
def test_swaps_with_a_new_place_and_angle_every_time(slots_task, seed):
    out = trials(seed, task=slots_task, times=3)
    assert len(out) == 3 and all(r["ok"] and r["seen"] == r["now"] for r in out), out
    assert len({tuple(r["box"]) for r in out}) == 3


def test_random_layouts_really_vary(swap_bench, slots_task):
    """In simulation the box position and angle must differ clearly each time, and all be doable."""
    _, robot = swap_bench()
    hand, rng = Swapper(robot, slots_task), np.random.default_rng(5)
    spots = np.array([(x, y, turned(x, y, yaw), bar == "left") for x, y, yaw, bar in (layout(rng, hand) for _ in range(60))], float)
    assert np.ptp(spots[:, 0]) > 90 and np.ptp(spots[:, 1]) > 220 and spots[:, 2].min() < -40 and spots[:, 2].max() > 40
    assert 0.25 < spots[:, 3].mean() < 0.75


def test_left_and_right_hold_for_a_box_lying_sideways(swap_bench, slots_task):
    """With the box on the right and turned a lot, the "left slot" is actually in front. The directions were mixed up once, putting the bar outside the box."""
    world, robot = swap_bench(box=(165.3, -112.0, -92.3), bar="right")
    hand = Swapper(robot, slots_task)
    hand.move(hand.look()[1], "left")
    assert world.seated_in() == "left"


@pytest.mark.parametrize("height", [28.5, 31.5])
def test_height_may_be_a_little_off(slots_task, height):
    """Height measurements and the table calibration are each off by about a millimetre; 1.5 mm together must not matter."""
    geo = Slots.from_task(slots_task)
    world, robot = bench(slots_task, dataclasses.replace(geo, box=(*geo.box[:2], height)), (225.0, 70.0, 5.0), "left")
    hand = Swapper(robot, slots_task)
    hand.move(hand.look()[1], "right")
    assert world.seated_in() == "right"
    world.close()


def test_a_lost_box_is_not_reported_as_done(swap_bench, slots_task, monkeypatch):
    """The box vanishes after pulling out: the hand still reaches its height. Only the photo can say it failed."""
    world, robot = swap_bench()
    run, draw = SwapRunner(robot, LocalSwapBrain(), slots_task, **QUIET), Swapper._draw

    def draw_and_lose_the_box(self, *a):
        seat = draw(self, *a)
        world.move_box(600.0, 500.0, 0.0)
        return seat

    monkeypatch.setattr(Swapper, "_draw", draw_and_lose_the_box)
    assert run.run(3) == "stopped" and not run.history[0]["ok"] and "photo" in run.history[0]["result"]


@pytest.mark.parametrize("seed", [31, 32])
def test_works_when_the_joints_stick_even_more(slots_task, monkeypatch, seed):
    """The default joint friction matches real-arm records. With 30% more it must still swap, without false alarms."""
    monkeypatch.setattr("sim.swap.SlotWorld", lambda *a, **k: SlotWorld(*a, friction_scale=1.3, **k))
    out = trials(seed, task=slots_task)
    assert len(out) == 2 and all(r["ok"] and r["seen"] == r["now"] for r in out), out


def test_blocked_slot_puts_the_bar_back(swap_bench, slots_task):
    """If it will not go in, do not let go: put it back into the original slot, then report."""
    world, robot = swap_bench()
    world.plug("right")
    hand = Swapper(robot, slots_task)
    with pytest.raises(SkillError, match="put it back into the left slot") as e:
        hand.move(hand.look()[1], "right")
    assert e.value.code == "not_in" and world.seated_in() == "left" and not robot.holding


def test_keeps_holding_when_both_slots_are_blocked(swap_bench, slots_task, monkeypatch):
    world, robot = swap_bench()
    hand, draw = Swapper(robot, slots_task), Swapper._draw

    def draw_then_block(self, *a):
        seat = draw(self, *a)
        world.plug("left", "right")
        return seat

    monkeypatch.setattr(Swapper, "_draw", draw_then_block)
    with pytest.raises(SkillError, match="not released") as e:
        hand.move(hand.look()[1], "right")
    assert e.value.code == "stuck" and robot.holding and robot._gap() > 5
    with pytest.raises(SkillError, match="still holding something"):       # holding something, it may neither move aside for a photo nor go to rest
        hand.look()


@pytest.mark.parametrize("until", ["pull", "shift"])
def test_practice_puts_the_bar_back(swap_bench, slots_task, until):
    """The first times on the real arm practise only the first part; the bar must end up back in its slot."""
    world, robot = swap_bench()
    went = []
    glide = Swapper._glide

    run = SwapRunner(robot, LocalSwapBrain(), slots_task, **QUIET)
    run.hand._glide = lambda *a, **k: (glide(run.hand, *a, **k), went.append(world.bar_state()[1:3]))[0]
    assert run.practice(until) and world.seated_in() == "left" and not robot.holding
    assert max(up for _, up in went) > 20                       # it really was pulled out
    assert (min(y for y, _ in went) < -6) == (until == "shift")            # only shift goes over the right slot


def test_lets_go_when_the_path_is_impossible(swap_bench, slots_task, monkeypatch):
    """About to pull out, it finds it cannot reach while the bar is still in its slot: let go and lift first, not stay there holding it."""
    world, robot = swap_bench()
    hand, slide = Swapper(robot, slots_task), Swapper._slide

    def out_of_reach_with_the_bar(self, *a, **k):
        if robot.holding:
            raise Unreachable("cannot reach")
        return slide(self, *a, **k)

    monkeypatch.setattr(Swapper, "_slide", out_of_reach_with_the_bar)
    with pytest.raises(Unreachable):
        hand.move(hand.look()[1], "right")
    assert not robot.holding and world.seated_in() == "left" and hand._tip() > 50


@pytest.mark.parametrize("lean", [0.0, 35.0])
def test_touch_after_letting_go_catches_a_leaning_bar(swap_bench, slots_task, lean):
    """One end of the bar rests on the slot rim, invisible in photos. After letting go, lifting a bit and closing the hand tells whether it sticks up."""
    world, robot = swap_bench()
    hand = Swapper(robot, slots_task)
    hand._grasp(hand.look()[1], "right")
    if lean:
        hand._open()
        j = world.model.body("bar").jntadr[0]
        i, a, t = world.model.jnt_qposadr[j], np.radians(world.box[2]) / 2, np.radians(lean) / 2
        world.data.qpos[i + 3:i + 7] = [np.cos(a) * np.cos(t), -np.sin(a) * np.sin(t), np.cos(a) * np.sin(t), np.sin(a) * np.cos(t)]
        world.data.qpos[i:i + 3] += [0.005 * np.cos(2 * a), 0.005 * np.sin(2 * a), 0.02]
        robot.arm.idle(0.8)
        assert world.seated_in() is None
    assert hand._let_go() == (not lean) and not robot.holding and hand._tip() > 50


def off_by(monkeypatch, along=0.0, across=0.0):
    """Make the program estimate the slot a few mm off."""
    draw = Swapper._draw

    def wrong(self, *a):
        seat = draw(self, *a)
        return dataclasses.replace(seat, xy=seat.xy + seat.along * along + seat.across * across)

    monkeypatch.setattr(Swapper, "_draw", wrong)


def no_wrist_camera(monkeypatch, world):
    frame = world.frame

    def broken(name="top"):
        if name == "wrist":
            raise RuntimeError("the wrist camera dropped out")
        return frame(name)

    monkeypatch.setattr(world, "frame", broken)


@pytest.mark.parametrize("along, across", [(3.0, 0.0), (-3.0, 0.0), (7.0, 0.0), (0.0, 2.0), (0.0, -2.0)])
def test_goes_in_at_once_though_the_slot_is_not_quite_there(swap_bench, slots_task, monkeypatch, along, across):
    """Only 1 mm gap on each side while the slot estimate is off by a few mm. Look with the wrist camera above the slot, align, then insert: in at the first go."""
    world, robot = swap_bench()
    hand = Swapper(robot, slots_task)
    off_by(monkeypatch, along, across)
    assert hand.move(hand.look()[1], "right")["tries"] == 0 and world.seated_in() == "right"


@pytest.mark.parametrize("bend", [(3.0, 0.0, 0.0), (0.0, -3.0, 0.0), (-2.0, 2.0, 2.0)])
def test_the_wrist_camera_may_be_bent(swap_bench, slots_task, bend):
    """The cable of the real arm can pull the wrist camera a few degrees askew, shifting the box by millimetres in the picture so a slot edge is easily taken for the box edge. Calibrate right after gripping.
    Bent in all three ways it may still not make out the slot from above; then it goes by where the hand felt it."""
    world, robot = swap_bench()
    hand = Swapper(robot, slots_task)
    hand.eye.cam.turn = cv2.Rodrigues(np.radians(bend))[0] @ hand.eye.cam.turn
    assert hand.move(hand.look()[1], "right")["tries"] == 0 and world.seated_in() == "right" and len(hand.seen) == 1 - (bend[0] < 0 and not hand.seen)


def photo_off(robot, forward: float, left: float):
    robot.cam.correction[:, 2] += (forward, left)


@pytest.mark.parametrize("box, forward, left", [((225.0, 10.0, -5.5), 0.0, 3.0), ((225.0, 60.0, -12.0), 1.0, 4.0), ((205.0, -80.0, -40.0), -3.0, -3.0)])
def test_goes_by_what_the_hand_felt_when_the_slot_is_not_seen(swap_bench, slots_task, box, forward, left):
    """Seen well right after gripping, but not from above the other slot (2026-12-31, simulation, the wrist camera bent). The photo then taken from the side was believed, though it was off by more than the
    slot has room: it went into neither slot and the arm stopped with the bar in the air. On the real desk photo and hand were 3 to 6 mm apart."""
    world, robot = swap_bench(box=box)
    photo_off(robot, forward, left)
    hand = Swapper(robot, slots_task)
    hand.eye.look = lambda *a, **kw: None
    done = hand.move(hand.look()[1], "right")
    assert done["tries"] == 0 and done["rounds"] == 1 and world.seated_in() == "right" and hand.mark is not None and not hand.seen


def test_puts_the_bar_back_by_what_the_hand_felt(swap_bench, slots_task):
    """The other slot is blocked, the photo is off and the wrist camera sees nothing: the bar must still get back into the slot it came from, not stay in the hand."""
    world, robot = swap_bench(box=(225.0, 60.0, -12.0))
    photo_off(robot, 1.0, 4.0)
    world.plug("right")
    hand = Swapper(robot, slots_task)
    hand.eye.look = lambda *a, **kw: None
    with pytest.raises(SkillError) as failed:
        hand.move(hand.look()[1], "right")
    assert failed.value.code == "not_in" and world.seated_in() == "left" and robot.holding is None


def test_a_box_carried_off_is_found_by_the_photo(swap_bench, slots_task, monkeypatch):
    """If the box is no longer where the hand left it, only the photo can say where it went; how far that is off the wrist camera has seen before gripping."""
    world, robot = swap_bench(box=(215.0, 50.0, -12.0))
    photo_off(robot, 2.0, -3.0)
    hand, again, missed_by = Swapper(robot, slots_task), Swapper._look_again, []
    hand.eye.look = lambda *a, **kw: None

    def from_the_truth(side):
        x, y, yaw = world.box
        return float(np.hypot(*(hand.seats[side].xy - [x, y] - hand.geo.y(side) * np.array([-np.sin(np.radians(yaw)), np.cos(np.radians(yaw))]))))

    def look_again(self, side, **kw):
        if not missed_by:
            world.data.qpos[world.model.jnt_qposadr[world.model.body("slots").jntadr[0]]:][:2] += (-0.004, 0.018)
            mujoco.mj_forward(world.model, world.data)
            missed_by.append(from_the_truth(side))
        felt = again(self, side, **kw)
        missed_by.append(from_the_truth(side))
        return felt
    monkeypatch.setattr(Swapper, "_look_again", look_again)
    try:
        hand.move(hand.look()[1], "right")
    except SkillError:                          # finding it again does not mean it always goes in
        pass
    assert missed_by[0] > 15 and missed_by[1] < 3.0, missed_by


@pytest.mark.parametrize("bend", [(0.0, 0.0, 0.0), (3.0, 0.0, 0.0), (0.0, -3.0, 0.0), (-2.0, -2.0, -2.0)])
def test_reads_real_wrist_pictures(slots_task, bend):
    """Wrist photos of a real swap on 2026-12-24. Bar and box are both white with faint edges. Measured directly on the photos, the bar's bottom edge is about 0.3 mm right of the slot centre."""
    geo, data = Slots.from_task(slots_task), ROOT / "tests/data/slots"
    note = json.loads((data / "wrist_swap.json").read_text())
    eye, held = SlotEye(WristCam(note["eye"]), geo), None
    eye.cam.turn = cv2.Rodrigues(np.radians(bend))[0] @ eye.cam.turn
    for shot in note["shots"]:
        image = cv2.resize(cv2.imread(str(data / shot["file"])), (1280, 720), interpolation=cv2.INTER_CUBIC)
        lab, turn, a = eye.paint(image), np.array(shot["hand_turn"]), np.radians(shot["box_yaw_deg"])
        sign = np.sign(turn[:2, 1] @ [np.cos(a), np.sin(a)])
        view, y = (lab, turn, np.array(shot["hand_mm"]), shot["box_mm"], a, note["tip_mm"]), geo.y(shot["side"])
        if held is None:                                # first picture: the bar still stands in the slot
            *_, held = eye.calibrate(*view, y * sign)
            continue
        box = eye.look(*view, y * sign)
        r, t, clear = eye.find_foot(lab, *held, box, y * sign)
        across = sign * (box[0].T @ (r @ [0, 0, -geo.bar[2]] + t - box[1]))[1] - y
        assert clear > SURE and abs(across + 0.3) < 0.35, (shot["file"], clear, across)


@pytest.mark.parametrize("box", [(234.0, 14.0, -3.0), (235.0, -91.0, -50.0), (190.0, 60.0, 5.0)])
def test_the_elbow_may_stick(swap_bench, slots_task, box):
    """The real elbow, once stopped, needs a big push to start and then jumps a few mm, pulling the bar just inserted back out. It must not be used while pushing into the slot."""
    world, robot = swap_bench(static={"elbow_flex": (2.2, 2.8)}, friction_scale=1.15)
    world.set_box(*box, "left")
    hand = Swapper(robot, {**slots_task, "wrist_sides": [1]})
    assert hand.move(hand.look()[1], "right")["tries"] == 0 and world.seated_in() == "right"


def _misjudged(swap_bench, slots_task, monkeypatch, along: float, across: float):
    """The wrist camera broken and the slot this far from where it is thought to be: (how often it tried again, None if it stopped with the bar in the hand; what it said). It never lets go of a crooked bar."""
    with monkeypatch.context() as patch:
        world, robot = swap_bench()
        said, let_go, seated = [], Swapper._let_go, []
        patch.setattr(Swapper, "_let_go", lambda self: seated.append(let_go(self)) or seated[-1])
        no_wrist_camera(patch, world)
        hand = Swapper(robot, slots_task, said.append)
        off_by(patch, along, across)
        try:
            tries = hand.move(hand.look()[1], "right")["tries"]
            assert seated == [True] and world.seated_in() == "right", (along, across)
            return tries, said
        except SkillError as e:
            assert e.code == "stuck" and robot.holding and not seated, (along, across, e)
            return None, said


def test_a_miss_is_noticed_before_letting_go(swap_bench, slots_task, monkeypatch):
    """Wrist camera broken and the slot estimate off to the side, the bar on the rim. Notice it while still holding the bar, take another photo and insert it itself. Between round fingertips the bar may turn
    when it meets the rim (2027-01-01); then it stops with the bar in the hand. So not every one goes in, but at least two of four."""
    done = [_misjudged(swap_bench, slots_task, monkeypatch, 0.0, across) for across in (2.0, -1.5, -2.0, -2.5)]
    again = [said for tries, said in done if tries]
    assert len([1 for tries, _ in done if tries is not None]) >= 2 and again, [tries for tries, _ in done]
    assert all(any("not in (" in text for text in said) for said in again)


@pytest.mark.parametrize("along", [8.0, -4.0, -6.0])
def test_what_it_cannot_put_right_it_does_not_let_go_of(swap_bench, slots_task, monkeypatch, along):
    """The same with one end of the bar on the wall of the slot. Between square fingers it stood firm and was worked in; between round ones it mostly turns. Then it stops and says so."""
    _misjudged(swap_bench, slots_task, monkeypatch, along, 0.0)


def test_an_end_left_on_the_wall_is_pushed_in(swap_bench, slots_task, monkeypatch):
    """The slot is really 4.5 mm nearer than estimated and nobody sees it: after the push the outer end still lies on the wall. Lifting it out and trying again did not get it in at all here; pushing on does
    (2026-12-31, simulation: with the joints as stiff as the real ones a third of the bars were lifted out again though they were as good as in)."""
    world, robot = swap_bench()
    no_wrist_camera(monkeypatch, world)
    hand = Swapper(robot, slots_task)
    off_by(monkeypatch, 4.5)
    assert hand.move(hand.look()[1], "right")["tries"] <= 1 and world.seated_in() == "right"


def tilts(monkeypatch, world) -> list:
    """Records how many degrees the base lifted along the way."""
    log, step = [], world.joints.step
    monkeypatch.setattr(world.joints, "step", lambda: (log.append(world.rocked()), step())[1])
    return log


@pytest.mark.parametrize("across", [9.0, 7.0, -9.0])
def test_stops_at_once_when_a_finger_lands_on_the_bar(swap_bench, slots_task, monkeypatch, across):
    """The box was bumped a few mm after the photo and the wrist camera does not see it, so a finger lands on top of the bar. The base just stands there and lifts if pressed on: stop at first touch, lift, say why, take a new photo and carry on."""
    world, robot = swap_bench(loose_base=2.7)
    hand, rocked = Swapper(robot, slots_task), tilts(monkeypatch, world)
    monkeypatch.setattr(Swapper, "_sight", lambda self, view: None)
    view = hand.look()[1]
    a = np.radians(view.yaw_deg)
    wrong = dataclasses.replace(view, xy_mm=np.asarray(view.xy_mm, float) + across * np.array([-np.sin(a), np.cos(a)]))
    with pytest.raises(SkillError, match="fingers stopped") as stop:
        hand._grasp(wrong, "right")
    assert stop.value.code == "blocked" and not robot.holding and max(rocked) < 0.4, max(rocked)
    hand.move(hand.look()[1], "right")
    assert world.seated_in() == "right"


@pytest.mark.parametrize("across", [7.0, -7.0])
def test_steps_aside_when_a_finger_lands_on_the_bar(swap_bench, slots_task, monkeypatch, across):
    """No help from the wrist camera and the photo 7 mm off: going down in the same way again would end the same way. First it opens the fingers wider, which is enough here; if not even that, it tries a little to one side, then to the other."""
    world, robot = swap_bench(loose_base=2.7)
    said = []
    hand, rocked = Swapper(robot, slots_task, said.append), tilts(monkeypatch, world)
    monkeypatch.setattr(Swapper, "_sight", lambda self, view: None)
    view = hand.look()[1]
    a = np.radians(view.yaw_deg)
    hand.move(dataclasses.replace(view, xy_mm=np.asarray(view.xy_mm, float) + across * np.array([-np.sin(a), np.cos(a)])), "right")
    assert world.seated_in() == "right" and any("open wider" in text for text in said) and max(rocked) < 0.4, said


@pytest.mark.parametrize("across", [7.0, -7.0])
def test_steps_aside_when_wider_fingers_do_not_help(swap_bench, slots_task, monkeypatch, across):
    world, robot = swap_bench(loose_base=2.7)
    said = []
    hand = Swapper(robot, slots_task, said.append)
    monkeypatch.setattr(Swapper, "_sight", lambda self, view: None)
    monkeypatch.setattr(Swapper, "open_to", lambda self, side_mm: None)
    view = hand.look()[1]
    a = np.radians(view.yaw_deg)
    hand.move(dataclasses.replace(view, xy_mm=np.asarray(view.xy_mm, float) + across * np.array([-np.sin(a), np.cos(a)])), "right")
    assert world.seated_in() == "right" and sum("of there" in text for text in said) == (2 if across > 0 else 1), said



def beside_the_bar(world) -> float:
    """The simulator's own answer: how much room there is between the fixed finger and the bar, mm. 5 is meant."""
    bar, hand = world.data.body("bar"), world.data.body("gripper")
    return float((hand.xmat.reshape(3, 3).T @ (bar.xpos - hand.xpos))[0] * 1000 - FIXED_FACE_X - 4)


def at_closing(robot, world) -> list:
    """Notes the room beside the fixed finger each time the hand is about to close on the bar."""
    grip, seen = robot.arm.grip, []
    robot.arm.grip = lambda pct, *a: (seen.append(beside_the_bar(world)) if pct == 0.0 else None, grip(pct, *a))[1]
    return seen


@pytest.mark.parametrize("across", [9.0, 6.0, -6.0, -9.0])
def test_looks_down_before_gripping_and_goes_where_the_bar_really_is(swap_bench, slots_task, across):
    """Photo and hand disagree by several mm (the real arm on 2026-12-30: 4 to 6 mm after a calibration made for task 3, with 5 mm beside each finger). Seen from the hand it is plain where the bar is."""
    world, robot = swap_bench(loose_base=2.7)
    hand = Swapper(robot, slots_task)
    view, room = hand.look()[1], at_closing(robot, world)
    a = np.radians(view.yaw_deg)
    hand.move(dataclasses.replace(view, xy_mm=np.asarray(view.xy_mm, float) + across * np.array([-np.sin(a), np.cos(a)])), "right")
    assert world.seated_in() == "right" and len(room) == 1 and abs(room[0] - 5) < 2.5, room
    assert hand.guided and abs(np.hypot(*hand.sighted[:2]) - abs(across)) < 3.5, hand.sighted


def test_goes_by_the_photo_once_a_bent_wrist_camera_has_misled_it(swap_bench, slots_task):
    """The camera was knocked further askew than it can tell. A finger comes down on the bar: it lifts and grips where the photo puts the box, and does not ask that camera again."""
    world, robot = swap_bench(loose_base=2.7)
    said = []
    hand = Swapper(robot, slots_task, said.append)
    hand.eye.cam.turn = cv2.Rodrigues(np.radians([0.0, -4.0, 0.0]))[0] @ hand.eye.cam.turn
    hand.move(hand.look()[1], "right")
    assert world.seated_in() == "right" and hand.askew and any("where the photo puts the box" in text for text in said), said


def test_a_sticky_moment_in_the_air_is_not_a_landing(swap_bench, slots_task, monkeypatch):
    """The hand still in mid air, a sticky joint looks like contact: lift a little and come down once more, do not give up at that."""
    world, robot = swap_bench()
    hand, glide, stops = Swapper(robot, slots_task), robot.arm.glide, []

    def early(path, *a, **k):                       # the first way down reports contact half way
        if k.get("press", a[2] if len(a) > 2 else None) is None or stops:
            return glide(path, *a, **k)
        stops.append(1)
        return dataclasses.replace(glide(path[:len(path) // 3], *a[:2]), status="contact")

    monkeypatch.setattr(robot.arm, "glide", early)
    hand.move(hand.look()[1], "right")
    assert stops and world.seated_in() == "right"


@pytest.mark.parametrize("box", [(225.0, 10.0, -6.0), (200.0, -70.0, -40.0), (215.0, 60.0, -10.0)])
def test_never_lets_go_of_a_jammed_bar(swap_bench, slots_task, monkeypatch, box):
    """Wrist camera broken and the slot 5 mm off: one end of the bar presses on the end wall, pushing on lifts the base, yet the readings look fully inserted. Either insert it properly or stop holding it; never let go crooked."""
    world, robot = swap_bench(loose_base=2.7)
    world.set_box(*box, "left")
    no_wrist_camera(monkeypatch, world)
    hand = Swapper(robot, {**slots_task, "wrist_sides": [1]})
    off_by(monkeypatch, 5.0)
    try:
        hand.move(hand.look()[1], "right")
        assert world.seated_in() == "right"
    except SkillError as e:
        assert e.code == "stuck" and robot.holding, e


def test_stops_with_the_bar_in_hand_when_the_base_tips(swap_bench, slots_task, monkeypatch):
    """The base's feet moving in the overhead picture means the hand is pushing on something. The bar has already twisted in the fingers and further pushing only makes it worse: do not release, do not retry."""
    world, robot = swap_bench(box=(215.0, 62.0, 5.0))
    monkeypatch.setattr("gso101.swap.base_shift", lambda *_: 2.6)
    hand = Swapper(robot, slots_task)
    with pytest.raises(SkillError, match="not released") as stop:
        hand.move(hand.look()[1], "right")
    assert stop.value.code == "stuck" and robot.holding and hand.rock == [2.6] and len(hand.sunk) == 1


def test_does_not_judge_the_base_when_the_arm_hides_its_feet(swap_bench, slots_task, monkeypatch):
    """Facing straight ahead, the arm hides both feet of the base; what moves in the picture is the arm. Skip the base check then, or a seated bar would be judged not seated."""
    world, robot = swap_bench()
    monkeypatch.setattr("gso101.swap.base_shift", lambda *_: 2.6)
    hand = Swapper(robot, slots_task)
    hand.move(hand.look()[1], "right")
    assert world.seated_in() == "right" and hand.rock == [None]


def test_the_base_check_is_skipped_without_a_picture(swap_bench, slots_task, monkeypatch):
    """The overhead camera drops out mid-swap: skip the base check if it cannot be seen; the bar is in the hand, do not stop half way."""
    world, robot = swap_bench(box=(215.0, 62.0, 5.0))
    hand, frame = Swapper(robot, slots_task), world.frame
    view = hand.look()[1]

    def broken(name="top"):
        if name == "top":
            raise RuntimeError("the overhead camera dropped out")
        return frame(name)

    monkeypatch.setattr(world, "frame", broken)
    hand.move(view, "right")
    assert world.seated_in() == "right" and hand.rock == [None]


def test_the_feet_stay_put_in_a_real_swap():
    """A successful real swap on 2026-12-24: two overhead pictures, above the slot and fully inserted. The hand went down 2 cm and the base did not lift; no false alarm."""
    data = ROOT / "tests" / "data" / "slots"
    before, after = (cv2.imread(str(data / f"top_{k}.jpg")) for k in ("above", "inside"))
    assert base_shift(before, after, Table.load(data / "table_20261224.json").camera) == 0.0


def test_never_stands_still_on_the_way(swap_bench, slots_task):
    """Real arm 2026-12-24: it stood still about two seconds above the box and again after feeling. Apart from opening and closing the fingers, the arm must not stand still."""
    world, robot = swap_bench()
    hand, arm, tick, log = Swapper(robot, slots_task), robot.arm, world.tick, []
    view = hand.look()[1]
    busy = [False]
    grip, idle = arm.grip, arm.idle

    def during(f):
        def wrapped(*a, **k):
            busy[0] = True
            try:
                return f(*a, **k)
            finally:
                busy[0] = False
        return wrapped

    def watched():
        tick()
        log.append((world.now(), busy[0], *world.read()[:5]))

    arm.grip, arm.idle, world.tick = during(grip), during(idle), watched
    hand.move(view, "right")
    t, q = np.array([r[0] for r in log]), np.array([r[2:] for r in log])
    still = longest = 0.0
    for k in range(10, len(t)):
        still = still + t[k] - t[k - 1] if np.ptp(q[k - 10:k + 1], axis=0).max() < 0.2 and not any(r[1] for r in log[k - 10:k + 1]) else 0.0
        longest = max(longest, still)
    assert world.seated_in() == "right" and longest < 0.95, longest


def test_notices_a_bar_that_slipped_out(swap_bench, slots_task, monkeypatch):
    world, robot = swap_bench()
    hand = Swapper(robot, slots_task)

    slide = Swapper._slide

    def vanish(self, *a, **k):
        there = slide(self, *a, **k)
        world.set_box(*world.box, "left")       # the bar is suddenly no longer in the hand
        return there

    monkeypatch.setattr(Swapper, "_slide", vanish)
    with pytest.raises(SkillError) as e:
        hand.move(hand.look()[1], "right")
    assert e.value.code == "dropped" and not robot.holding


def test_tells_the_user_how_to_turn_the_box(swap_bench, slots_task):
    """When the wrist cannot turn enough, say which way and how much to turn the box; after doing so it can swap."""
    world, robot = swap_bench(box=(225.0, 0.0, 14.0))
    hand = Swapper(robot, {**slots_task, "wrist_sides": [1]})
    view = hand.look()[1]
    with pytest.raises(SkillError, match="degrees clockwise") as e:
        hand.move(view, "right")
    turn = float(re.search(r"turn the slot box about (\d+) degrees", str(e.value)).group(1))
    world.set_box(225.0, 0.0, 14.0 - turn, "left")
    hand.move(hand.look()[1], "right")
    assert world.seated_in() == "right"


def test_refuses_a_box_so_close_that_the_wrist_camera_would_hit_the_base(swap_bench, slots_task):
    """With the wrist at +90 degrees the camera is on the inner side; with the box too close to the base, lowering the hand jams the camera on the base (happened in task 3 on the real arm, 2026-12-26). The simulated camera has no body and cannot collide, so it has to be computed."""
    _, robot = swap_bench()

    def view(far, bearing=-40.0):
        a = np.radians(bearing)
        return BoxView(None, np.array([PAN_AXIS_X + far * np.cos(a), far * np.sin(a)]), bearing, bearing, "left")

    hand = Swapper(robot, {**slots_task, "wrist_sides": [1]})
    with pytest.raises(SkillError, match="move it out") as e:
        hand.plan(view(132), "right")
    assert e.value.code == "too_close"
    hand.plan(view(155), "right")
    Swapper(robot, {**slots_task, "wrist_sides": [-1]}).plan(view(132), "right")           # wrist turned the other way, camera outside: closer is fine


def test_corrects_a_joint_that_stopped_short_on_the_way_down(swap_bench, slots_task, monkeypatch):
    """The base joint often stops a degree short from friction, offsetting the hand 3-4 mm sideways (measured on the real arm). Correct it on the way down so the fingers do not land on the bar."""
    world, robot = swap_bench()
    hand, go, off = Swapper(robot, slots_task), robot._go, []

    def short(path, *a, **k):                                       # once above the box, nudge the base joint 1.2 degrees off, command unchanged
        out = go(path, *a, **k)
        if not off and not robot.holding:
            off.append(1)
            world.data.qpos[world._adr[0]] += np.radians(1.2)
        return out

    monkeypatch.setattr(robot, "_go", short)
    view = hand.look()[1]
    off.clear()
    room = at_closing(robot, world)
    hand.move(view, "right")
    assert world.seated_in() == "right" and off and abs(room[0] - 5) < 2.5, room


def test_uses_the_other_wrist_side_when_allowed(swap_bench, slots_task):
    """With the box turned far counterclockwise, turning the wrist the other way reaches it."""
    world, robot = swap_bench(box=(225.0, 0.0, 40.0))
    hand, rolls = Swapper(robot, slots_task), []
    draw = hand._draw
    hand._draw = lambda *a: (rolls.append(hand._q()[4]), draw(*a))[1]
    hand.move(hand.look()[1], "right")
    assert world.seated_in() == "right" and max(rolls) < -30


@pytest.mark.parametrize("wider", [-0.6, 0.6])
def test_distance_between_the_slots_may_be_a_little_off(swap_bench, slots_task, wider):
    """With the slot spacing measured 0.6 mm wrong, a little search around the rim still gets it in."""
    wrong = copy.deepcopy(slots_task)
    wrong["slot"]["wall_mm"] += wider
    wrong["box"]["width_mm"] += 2
    world, robot = swap_bench()
    hand = Swapper(robot, wrong)
    hand.move(hand.look()[1], "right")
    assert world.seated_in() == "right"


# ---- the job loop ----
def test_job_runs_and_is_recorded(swap_bench, slots_task, tmp_path):
    world, robot = swap_bench()
    run = SwapRunner(robot, LocalSwapBrain(), slots_task, tmp_path, **QUIET)
    assert run.run() == "done" and world.seated_in() == "right"
    logs = [json.loads(p.read_text()) for p in sorted(tmp_path.glob("*.json"))]
    assert [e["action"] for e in logs] == ["move", "done"] and logs[0]["detail"]["to"] == "right" and logs[1]["local_check"]
    assert logs[0]["sunk_mm"] and logs[0]["seen_mm"] and logs[0]["rock_px"] == [None]                  # box straight ahead, the base feet are not visible
    assert len(list(tmp_path.glob("*.jpg"))) == 2


@pytest.mark.parametrize("wrist", [True, False])
@pytest.mark.parametrize("by", [9.0, -9.0])
def test_finds_the_box_again_when_someone_moved_it_after_the_photo(swap_bench, slots_task, tmp_path, monkeypatch, by, wrist):
    """Someone bumps the box 9 mm after the photo. The wrist camera sees it before gripping; without that, stop when a finger lands on the bar, lift, take a new photo and finish the swap by itself."""
    world, robot = swap_bench(loose_base=2.7)
    if not wrist:
        monkeypatch.setattr(Swapper, "_sight", lambda self, view: None)
    run = SwapRunner(robot, LocalSwapBrain(), slots_task, tmp_path, **QUIET)
    move, moved, rocked = run.hand.move, [], tilts(monkeypatch, world)

    def bumped(view, to):
        if not moved:
            x, y, yaw = world.box
            a = np.radians(yaw)
            world.set_box(x - by * np.sin(a), y + by * np.cos(a), yaw, view.bar)
            moved.append(1)
        return move(view, to)

    monkeypatch.setattr(run.hand, "move", bumped)
    assert run.run() == "done" and world.seated_in() == "right" and max(rocked) < 0.4
    logs = [json.loads(p.read_text()) for p in sorted(tmp_path.glob("*_move.json"))]
    if wrist:
        assert [e["ok"] for e in logs] == [True] and np.hypot(*logs[0]["photo_off"][:2]) > 5
    else:
        assert logs[-1]["ok"] and (len(logs) == 1 or "fingers stopped" in logs[0]["result"])


@pytest.mark.parametrize("answer, to", [(("right", "move", "left"), "other"), (("unclear", "ask_human", "none"), "other"), (("left", "move", "right"), "left"),
                                        (("left", "done", "none"), "other")])
def test_does_not_move_when_the_model_is_wrong(swap_bench, slots_task, answer, to):
    """The bar is really in the left slot. A model that misreads, asks a person, wants the wrong slot or claims done without swapping must not move the arm."""
    world, robot = swap_bench()
    run = SwapRunner(robot, Says(answer), {**slots_task, "to": to}, **QUIET)
    run.hand.move = lambda *_: pytest.fail("it should not move")
    assert run.step() == "stopped" and world.seated_in() == "left"


def test_false_success_is_caught_by_the_photo(swap_bench, slots_task):
    world, robot = swap_bench()
    run = SwapRunner(robot, LocalSwapBrain(), slots_task, **QUIET)
    run.hand.move = lambda view, to: {"to": to}         # claims it is inserted but did nothing
    assert run.run() == "stopped" and not run.history[0]["ok"] and world.seated_in() == "left"


@pytest.mark.parametrize("to", ["other", "right"])
@pytest.mark.parametrize("code", ["not_seated", "dropped"])
def test_an_unconfirmed_bar_is_never_called_done(swap_bench, slots_task, to, code):
    """The hand feels the bar is not fully in while the photo looks inserted: do not report done, do not move it to the original slot."""
    world, robot = swap_bench()
    run, moves = SwapRunner(robot, LocalSwapBrain(), {**slots_task, "to": to}, **QUIET), []

    def looks_fine(view, side):
        moves.append(side)
        world.set_box(*world.box, "right")
        raise SkillError(code, "the bar in the right slot is not fully in")

    run.hand.move = looks_fine
    assert run.run() == "stopped" and moves == ["right"] and not run.history[0]["ok"]


def test_the_goal_stays_the_same_until_the_next_job(swap_bench, slots_task):
    """The destination slot is fixed by the first photo. After failing and putting it back, it still goes to the same slot."""
    world, robot = swap_bench()
    run, moves = SwapRunner(robot, LocalSwapBrain(), slots_task, **QUIET), []

    def second_time_lucky(view, side):
        moves.append(side)
        if len(moves) == 1:
            raise SkillError("not_in", "put it back into the left slot")
        world.set_box(*world.box, side)
        return {"to": side}

    run.hand.move = second_time_lucky
    assert run.run() == "done" and moves == ["right", "right"]
    run.again()
    assert run.run() == "done" and moves[2:] == ["left"]


def test_dragging_the_box_does_not_count(swap_bench, slots_task):
    world, robot = swap_bench()
    run = SwapRunner(robot, LocalSwapBrain(), slots_task, **QUIET)
    run.hand.move = lambda view, to: world.set_box(225.0, 45.0, -6.0, to) or {"to": to}
    run.step()
    run.step()
    assert not run.history[0]["ok"] and "dragged" in run.history[0]["result"]


def test_operator_can_refuse(swap_bench, slots_task):
    world, robot = swap_bench()
    asked = []
    run = SwapRunner(robot, LocalSwapBrain(), slots_task, confirm=lambda text: asked.append(text), **QUIET)
    assert run.step() == "stopped" and world.seated_in() == "left" and "from the left slot to the right slot" in asked[0]


def test_model_answers_are_checked():
    good = {"seen": "x", "bar_slot": "left", "action": "move", "to_slot": "right", "reason": "y"}
    assert parse_swap("```json\n" + json.dumps(good) + "\n```").to_slot == "right"
    for change in ({"to_slot": "left"}, {"to_slot": "none"}, {"action": "throw"}, {"bar_slot": "middle"}):
        with pytest.raises(BrainError):
            parse_swap(json.dumps({**good, **change}))
    with pytest.raises(BrainError):
        parse_swap("the bar is on the left")


def test_gemini_gets_the_close_up_and_the_history(fake_api, slots_task):       # noqa: F811
    fake_api.reply = json.dumps({"seen": "x", "bar_slot": "right", "action": "done", "to_slot": "none", "reason": "y"})
    brain = GeminiSwapBrain(GeminiBrain(base_url=fake_api.url, key="k"))
    past = [{"from": "left", "to": "right", "ok": True, "result": "fully seated"}]
    assert brain.decide(np.full((768, 768, 3), 90, np.uint8), None, slots_task, past).action == "done"
    body = fake_api.requests[0][2]
    text = body["input"][0]["content"][1]["text"]
    assert slots_task["instruction"] in text and "from left to right: ok" in text and "slot" in body["system_instruction"]
    assert set(body["response_format"]["schema"]["required"]) == {"seen", "bar_slot", "action", "to_slot", "reason"}


# ---- gates before the real arm, and remote calls ----
class RealArm:
    """Pretends to be the real-arm service, only to check the gates before using the real arm."""

    def info(self):
        return {"motion": True, "real": True}


def test_real_arm_refuses_unmeasured_sizes(monkeypatch, slots_task):
    import run as entry
    monkeypatch.setattr(entry, "load_yaml", lambda _: {**slots_task, "measured": False})
    monkeypatch.setattr("gso101.service.RemoteArm", RealArm)
    monkeypatch.setattr(sys, "argv", ["run.py", "--task", "slot_swap"])
    with pytest.raises(SystemExit, match="calipers"):
        entry.main()


@pytest.mark.parametrize("checked, sides", [(False, [1]), (True, [1, -1])])
def test_real_arm_uses_the_unproven_wrist_side_only_after_a_check(monkeypatch, slots_task, checked, sides):
    import run as entry
    task = {**slots_task, "measured": True, "wrist_checked": checked, "wrist_sides": [1, -1]}
    monkeypatch.setattr(entry, "load_yaml", lambda _: task)
    monkeypatch.setattr(entry, "table_path", lambda *_: ROOT / "no_such_table.json")
    monkeypatch.setattr("gso101.service.RemoteArm", RealArm)
    monkeypatch.setattr(sys, "argv", ["run.py", "--task", "slot_swap"])
    with pytest.raises(SystemExit, match="not calibrated yet"):
        entry.main()
    assert task["wrist_sides"] == sides


def test_swap_through_the_arm_service(rig, slots_task, sock):
    """On the real arm motions go through the background service; run once through the same communication here."""
    from gso101.service import RemoteArm, Service
    from sim.rehearse import ZERO_ERROR
    world = SlotWorld(slots_task, box=(225.0, 70.0, 5.0), bar="right", offset_deg=ZERO_ERROR)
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
    assert SwapRunner(robot, LocalSwapBrain(), slots_task, **QUIET).run() == "done"
    assert world.seated_in() == "left"
    arm.close()
    service._quit.set()
    server.join(5)


def test_browser_view_shows_the_swap():
    screen = watch.Screen()
    screen.speed, screen.viewers = 8.0, 1
    watch.play_swap(screen, *watch.start_swap(screen), times=1)
    assert screen.good == screen.tries == 1 and screen.photos >= 2, screen.log
