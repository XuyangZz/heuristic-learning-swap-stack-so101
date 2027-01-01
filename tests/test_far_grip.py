"""Taking hold of things with the hand leaning far out. On the real arm on 2027-01-01 the flat ring was missed seven times in a row: the tips went right over its middle by the joints, 3 to 8 mm short
of that in truth, and being round at the end they caught it by its near half and squeezed it away, from 28 to 42 cm out."""
from types import SimpleNamespace

import numpy as np
import pytest

from gso101.config import load_yaml
from gso101.kinematics import PAN_AXIS_X, TIP_Z
from gso101.skills import FARTHER_MM, FARTHEST_MM, PAST_MM, Robot, SkillError
from gso101.stack import Stacker
from gso101.table import TableCamera
from sim import anywhere, stack

FLAT = [0.0, 0.7, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 11.0], [1.0, 1.7, 2.45, 2.7, 3.4, 4.0, 4.35, 4.7, 5.2, 5.6, 5.7]       # the flat inner face of a real finger: mm up from the tip, half its width there


def holds(beyond: float, lean: float, tip: float, top: float) -> float:
    """Over how many mm of its height a finger touches the widest line of a round thing, if its tip stands so many mm beyond the middle."""
    a, h = np.radians(lean), np.linspace(0.3, top - 0.3, 400)
    up = beyond * np.sin(a) + (h - tip) * np.cos(a)
    across = -beyond * np.cos(a) + (h - tip) * np.sin(a)
    return float(((up > 0) & (up < 11) & (np.abs(across) < np.interp(up, *FLAT))).mean() * (top - 0.6))


@pytest.mark.parametrize("lean", [15, 30, 45, 60, 70])
def test_the_aim_is_in_the_middle_of_what_holds(lean):
    """From the shape of a real finger: with the tips right over the middle of a flat ring there is next to nothing to spare towards the arm."""
    fine = [d for d in np.arange(-12.0, 20.0, 0.25) if holds(d, lean, 6.0, 12.0) > 2.5]
    aim = PAST_MM * np.sin(np.radians(lean))
    assert min(fine) > -2.5 and fine[0] + 3.0 < aim < fine[-1] - 3.0, (fine[0], aim, fine[-1])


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


def test_a_miss_is_not_repeated():
    """The hand was never looked at and is 10 mm short out there. It misses, sees the ring farther out than before, and reaches farther."""
    world, robot, hand, tips = _ring("real-unseen", (430.1, 105.4))
    try:
        with pytest.raises(SkillError, match="missed"):
            hand._put_nearer(hand.look()[1], "flat")
        was = robot.farther
        for _ in range(3):
            try:
                hand._put_nearer(hand.look()[1], "flat")
                break
            except SkillError as exc:
                assert exc.code == "missed", exc
        else:
            raise AssertionError(tips)
        assert was == 0.0 and robot.farther >= FARTHER_MM, tips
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
