"""Taking hold of things with the hand leaning far out. On the real arm on 2027-01-01 the flat ring was missed seven times in a row: the tips went right over its middle by the joints, 3 to 8 mm short
of that in truth, and being round at the end they caught it by its near half and squeezed it away, from 28 to 42 cm out."""
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gso101.config import NOMINAL_CALIBRATION, ROOT, joint_limits, load_yaml          # import this first, it sets MUJOCO_GL
import cv2          # noqa: E402

from gso101 import skills
from gso101.fetch import at
from gso101.kinematics import PAN_AXIS_X, TIP_Z, grasp_point
from gso101.skills import FARTHER_MM, FARTHEST_MM, PAST_MM, ROUND_END, Robot, SkillError
from gso101.slot_eye import SlotEye
from gso101.slots import Slots
from gso101.stack import Stacker
from gso101.swap_keep import Keeper
from gso101.table import TableCamera
from gso101.wrist import WristCam
from sim import anywhere, stack, swap
from sim.world import fingers


def holds(beyond: float, lean: float, tip: float, top: float) -> float:
    """Over how many mm of its height a finger touches the widest line of a round thing, if its tip stands so many mm beyond the middle."""
    a, h = np.radians(lean), np.linspace(0.3, top - 0.3, 400)
    up = beyond * np.sin(a) + (h - tip) * np.cos(a)
    across = -beyond * np.cos(a) + (h - tip) * np.sin(a)
    return float(((up > 0) & (up < 11) & (np.abs(across) < np.interp(up, *zip(*ROUND_END)))).mean() * (top - 0.6))


@pytest.mark.parametrize("lean", [15, 30, 45, 60, 70])
def test_the_aim_is_in_the_middle_of_what_holds(lean):
    """From the shape of a real finger: with the tips right over the middle of a flat ring there is next to nothing to spare towards the arm."""
    fine = [d for d in np.arange(-12.0, 20.0, 0.25) if holds(d, lean, 6.0, 12.0) > 2.5]
    aim = PAST_MM * np.sin(np.radians(lean))
    assert min(fine) > -2.5 and fine[0] + 3.0 < aim < fine[-1] - 3.0, (fine[0], aim, fine[-1])


@pytest.mark.parametrize("skew", [0.0, 25.0, -25.0])
def test_beyond_the_middle_but_still_between_the_fingers(skew):
    """A cube that is turned is taken with the fingers closing askew. What is aimed beyond its middle has to go along the finger faces: straight outwards instead, one finger came 2 mm nearer and landed on
    top of the cube, 38 cm out (2027-01-01, simulation)."""
    world, robot = stack.bench(load_yaml("config/tasks/ring_stack.yaml"), seed=1, far_mm=anywhere.FAR)
    try:
        xy, local = np.array([230.0, 290.0]), grasp_point(28.0, 8.0)
        straight = np.degrees(np.arctan2(xy[1], xy[0] - PAN_AXIS_X)) + 90.0
        down, more = (lambda f: (f[1][-1], f[4]))(robot._posture(xy, 12.0, local, [straight + skew], 45.0, 44.0, False, 28.0, around=True, past=5.0))
        beyond, closing = robot.kin.point(down, local + [more, 0.0, 0.0])[:2] - xy, np.radians(straight + skew)
        assert abs(np.hypot(*beyond) - 5.0) < 0.6 and abs(beyond @ [np.cos(closing), np.sin(closing)]) < 0.6, beyond          # as far as asked, and as far from one finger as from the other
    finally:
        world.close()


def _ring(arm: str, xy, seed=1):
    task = load_yaml("config/tasks/ring_stack.yaml")
    world, robot = stack.bench(task, drift=0.0, seed=seed, far_mm=anywhere.FAR, friction=0.3, desk=0.45, density=600, grip_friction=0.3, **anywhere.ARMS[arm])
    robot = anywhere.calibrated(robot, arm)
    hand, tips = Stacker(robot, task), []
    world.lay(**{n: tuple(robot.cam.from_robot(np.array(p, float))) for n, p in (("peg", (240.0, 150.0)), ("flat", xy), ("tall", (230.0, -140.0)))})
    grip, d, part = robot.arm.grip, world.data, world.model.body("gripper").id

    def watched(pct, *a):
        if pct == 0.0:                          # closing: where are the tips really, and where is the ring?
            turn, at = d.xmat[part].reshape(3, 3), d.xpos[part] * 1000
            tip, ring = at + turn @ [-8.9, 0.0, TIP_Z], d.body("flat").xpos * 1000
            out = tip[:2] + 25 * turn[:2, 0] - [PAN_AXIS_X, 0.0]
            tips.append((float((tip[:2] - ring[:2]) @ out / np.hypot(*out)), float(np.degrees(np.arccos(turn[2, 2])))))
        return grip(pct, *a)
    robot.arm.grip = watched
    robot.start()
    return world, robot, hand, tips


@pytest.mark.parametrize("xy", [(313.8, -31.5), (387.6, 7.7), (430.1, 105.4)])
def test_the_tips_end_where_the_ring_is_held(xy):
    """Three of the seven places, with an arm like the real one whose hand has been looked at. The first is where the upright hand's reach ends: the hand leans 15 degrees there, and nothing was added."""
    world, robot, hand, tips = _ring("real", xy)
    try:
        hand._put_nearer(hand.look()[1], "flat")
        beyond, lean = tips[0]
        assert lean > 13 and holds(beyond - 2.0, lean, 6.0, 12.0) > 2.5 and holds(beyond + 2.0, lean, 6.0, 12.0) > 2.5, tips          # 2 mm to spare either way
        assert np.hypot(*(world.data.body("flat").xpos[:2] * 1000 - [PAN_AXIS_X, 0.0])) < 275
    finally:
        world.close()


def test_a_miss_is_not_repeated(monkeypatch):
    """With the old aim, right over the middle, and a hand that was never looked at, as on the real arm: it misses, sees the ring farther out than before, and reaches farther."""
    monkeypatch.setattr(skills, "PAST_MM", 0.0)
    world, robot, hand, tips = _ring("real-unseen", (412.5, 52.6))
    try:
        with pytest.raises(SkillError, match="missed"):
            hand._put_nearer(hand.look()[1], "flat")
        assert robot.farther == 0.0
        for _ in range(3):
            try:
                hand._put_nearer(hand.look()[1], "flat")
                break
            except SkillError as exc:
                assert exc.code == "missed", exc
        else:
            raise AssertionError(tips)
        assert robot.farther >= FARTHER_MM, tips
    finally:
        world.close()


def test_what_a_miss_teaches():
    robot = SimpleNamespace(farther=0.0, _missed=None)
    learn, here = lambda *a: Robot._learn(robot, *a), np.array([PAN_AXIS_X + 340.0, 0.0])

    def miss(moved, name="ring", seen="ring"):
        robot._missed = name, here
        learn(seen, here + [moved, 3.0])
        return robot.farther
    assert miss(12.0) == FARTHER_MM                             # squeezed away: the hand was short
    assert miss(2.0) == FARTHER_MM                              # it did not move: says nothing
    assert miss(30.0, seen="cube") == FARTHER_MM                # something else
    assert miss(200.0) == FARTHER_MM                            # somebody took it
    assert [miss(15.0), miss(15.0), miss(15.0)] == [2 * FARTHER_MM, FARTHEST_MM, FARTHEST_MM]
    assert miss(-10.0) == FARTHEST_MM - FARTHER_MM              # squeezed towards the arm: too far out
    learn("ring", here + [50.0, 0.0])                           # no miss before: nothing
    assert robot.farther == FARTHEST_MM - FARTHER_MM


def test_a_hand_that_leans_nearer_than_28_cm_is_short_as_well():
    camera = TableCamera(np.eye(3), np.zeros(4), np.eye(3), np.zeros(3), (1280, 720), reach=[[280.0, 5.0, 0.0], [5.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    at = lambda r: np.array([PAN_AXIS_X + r, 0.0])
    assert np.allclose(camera.still_short(at(275.0), 0.0), 0.0)                                    # upright it is not
    assert np.allclose(camera.still_short(at(275.0), 15.0), [2.5, -0.5])
    assert np.allclose(camera.still_short(at(275.0), 45.0), [5.0, -1.0])
    assert np.allclose(camera.still_short(at(300.0), 45.0), 0.0)                                   # there the photo already has it
    camera.reach = None
    assert np.allclose(camera.still_short(at(275.0), 45.0), 0.0)                                   # never measured


# ---- the slot box ----
def _box(place, high=0.0, tall=30.0, slippery=None):
    """The hand of task 2 and a box far out. high: how much higher the hand really is out there than it reads; tall: how high the box really is, the program goes by 30 mm; slippery: the friction between
    fingers and box, else 0.5."""
    task = load_yaml("config/tasks/slot_swap.yaml")
    task["wrist_sides"] = [1, -1]
    geo = Slots.from_task(task)
    world, robot = swap.bench(task, replace(geo, box=(*geo.box[:2], tall)), seed=3, far_mm=anywhere.FAR, box=(620.0, 0.0, 0.0), **anywhere.ARMS["real"])
    robot = anywhere.calibrated(robot, "real")
    robot.table.far_surface = [robot.table.far_surface[0] + high, robot.table.far_surface[1]]
    robot = Robot(robot.arm, robot.rig, joint_limits(NOMINAL_CALIBRATION, robot.rig["arm"]["plan_margin_deg"]), robot.table)
    if slippery:
        m = world.model
        for g in [*fingers(m), *(i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name in ("slots", "bar"))]:
            m.geom_friction[g, 0] = slippery
    world.set_box(*place)
    said = []
    hand = Keeper(robot, task, said.append)
    robot.start()
    return world, hand, said


TONIGHT = (376.1, -208.7, 32.0, "right")         # where the box stood on the real arm on 2027-01-01 when the fingers closed above the bar five times in a row
SLIPPED = (367.5, -236.7, 24.0, "left")          # and that morning, when the box itself was taken and slipped out from between them
ON_ITS_DIAGONAL = (405.3, 133.4, 68.0, "right")  # turned so that the fingers would close on two opposite corners
HANDS = pytest.mark.parametrize("high, tall", [(5.0, 28.0), (0.0, 30.0), (-3.0, 30.0)], ids=["hand too high and box lower", "as it reads", "hand too low"])


def _bring(world, hand, tries: int) -> dict:
    """Up to so many goes, a new photo before each, like the run does it, until the box is clearly nearer; the bar must still be in its slot. What the last go came to."""
    away = lambda: float(np.hypot(world.box[0] - PAN_AXIS_X, world.box[1]))
    before, slot, done = away(), world.seated_in(), None
    for _ in range(tries):
        try:
            done = hand.fetch.bring(hand.look()[1])
        except SkillError as exc:
            assert exc.code == "missed", exc
        if away() < before - 40:
            break
    assert done and away() < before - 40 and world.seated_in() == slot, (done, before, away())
    return done


@HANDS
def test_far_out_the_box_itself_is_taken(high, tall):
    """The bar sticks out of the box by 10.5 mm, and far out the height of the hand is known to 5 mm only: on the real arm the fingers closed above it. The box is 28 mm high and is held wherever they
    come down beside it. At the first go."""
    world, hand, said = _box(TONIGHT, high, tall)
    try:
        assert _bring(world, hand, 1)["held_by"] == "box", said
    finally:
        world.close()


@pytest.mark.parametrize("short", [0.0, 4.0])
def test_a_slanting_box_does_not_slip_round_the_fingertip(short):
    """Real arm, 2027-01-01, 41 cm away: the left fingertip just got to the near corner, and as the fingers closed the box went round it and shot out. In simulation it was held, because the fingers were not
    the real ones: theirs touch with the last 10 mm only and stand open by 30 degrees on something 5 cm wide. Now they come down 1 cm farther out. Here the hand is where the real one was, short mm less far
    out, and everything is slippery."""
    world, hand, said = _box(SLIPPED, -3.0, 28.0, slippery=0.2)
    try:
        view = hand.look()[1]
        out = np.asarray(view.xy_mm) - [PAN_AXIS_X, 0.0]
        done = hand.fetch.bring(replace(view, xy_mm=np.asarray(view.xy_mm) - short * out / np.hypot(*out)))
        assert done["held_by"] == "box" and world.seated_in() == "left" and np.hypot(world.box[0] - PAN_AXIS_X, world.box[1]) < 365, (done, said)
        assert abs(hand.fetch.closed_to - 47.2) < 2.0                   # what the program took from the real gripper's reading on this box, 32.5 %
    finally:
        world.close()


@HANDS
def test_the_fingers_come_down_as_far_as_the_box(high, tall):
    """On its diagonal the box would slip out: the bar is taken. The fingers are sent lower than the top of the box; and if they close on nothing or on the side of the box they go lower or higher the next time."""
    world, hand, said = _box(ON_ITS_DIAGONAL, high, tall)
    try:
        _bring(world, hand, 3 if high > 0 else 2)
        assert "by the bar" in said[0], said                       # a try in vain may turn the box so that it can be held itself the next time
    finally:
        world.close()


@pytest.mark.parametrize("maybe", ["left", "right"])
def test_the_hand_looks_which_slot_the_bar_is_in(maybe):
    """From above both slots of a white box look white that far out, so it was a guess. The hand sees it from above the box, before it goes down."""
    world, hand, said = _box(ON_ITS_DIAGONAL)
    try:
        view = replace(hand.look()[1], bar=None, maybe=maybe)
        try:
            hand.fetch.bring(view)
        except SkillError:                                          # what it has seen counts for the next try as well
            _bring(world, hand, 1)
        assert hand.fetch.misses == 0 and world.seated_in() == "right" and sum("other slot" in s for s in said) == (maybe == "left"), said
    finally:
        world.close()


@pytest.mark.parametrize("r, turn", [(380, 63), (412, 80), (412, -20)])
def test_wide_open_it_reaches_as_far_and_level(r, turn):
    """The point between wide open fingers is 26 mm beside the plane of the arm, and the hand can only lean in that plane. Made to lean straight towards the box it tilted sideways by 3 degrees, and farther
    out than 407 mm there was no posture (2027-01-01); looking for one took 5 s, with the arm standing still."""
    task = load_yaml("config/tasks/slot_swap.yaml")
    world, robot = swap.bench(task, seed=1, far_mm=anywhere.FAR, box=(620.0, 0.0, 0.0))
    try:
        hand, ways = Keeper(robot, task, lambda *_: None), []
        robot.start()
        hand.fetch.take = lambda way, *a: ways.append(way) or (_ for _ in ()).throw(SkillError("enough", "only the way there"))
        with pytest.raises(SkillError, match="only the way there"):
            hand.fetch.haul(SimpleNamespace(xy_mm=at(r, -32.0), yaw_deg=-32.0 + turn))
        across = robot.kin.pose(ways[0].down[-1])[1][:, 0]                    # the direction in which the fingers close
        assert abs(np.degrees(np.arcsin(across[2]))) < 1.0, across
    finally:
        world.close()


def test_a_box_that_slipped_away_is_taken_by_the_bar_next(monkeypatch):
    """And the photo from before is not used for that: it may have moved."""
    world, hand, said = _box(TONIGHT)
    try:
        view, tried = hand.look()[1], []
        monkeypatch.setattr(hand.fetch, "take", lambda way, *a: tried.append(way.handle.width) or (_ for _ in ()).throw(SkillError("missed", "nothing between them")))
        for _ in range(3):
            with pytest.raises(SkillError):
                hand.fetch.bring(view)
        assert tried == [50, 8, 50], tried
    finally:
        world.close()


def test_the_slot_is_told_apart_in_real_pictures():
    """Wrist pictures from the real arm (2027-01-01), the hand leaning 45 to 60 degrees over the box: the bar is in the right slot, in the last one only that one shows, and no wall between them."""
    data = ROOT / "tests" / "data" / "far_box"
    geo = Slots.from_task(load_yaml("config/tasks/slot_swap.yaml"))
    eye = SlotEye(WristCam(json.loads((data / "wrist_camera.json").read_text())), geo)
    shots = json.loads((data / "shots.json").read_text())
    told = []
    for name, s in shots.items():
        r, along = np.array(s["turn"]), np.array([np.cos(np.radians(s["yaw"])), np.sin(np.radians(s["yaw"]))])
        sign = float(np.sign(r[:2, 1] @ along)) or 1.0
        y = eye.full_slot(eye.paint(cv2.imread(str(data / name))), r, np.array(s["at"]), s["top"], np.arctan2(*(sign * along)[::-1]), geo.y("left") * sign)
        told.append(None if y is None else "left" if y * sign * geo.y("left") > 0 else "right")
    assert told == [s["bar"] for s in shots.values()]
