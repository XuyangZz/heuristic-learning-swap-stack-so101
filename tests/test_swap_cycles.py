"""Task 2: swap again and again with nobody there. A crooked box is dragged straight, a crooked bar levelled and reinserted; if all else fails put it down, fold and stop."""
import builtins
import copy
import dataclasses
import json

import cv2
import numpy as np
import pytest

from gso101.config import ROOT, load_yaml
from gso101.skills import SkillError
from gso101.slots import Slots, look_at_box
from gso101.swap_cycles import Night, run_cycles
from gso101.swap_keep import Keeper, others
from gso101.swap_task import LocalSwapBrain, SwapRunner
from gso101.table import Table
from gso101.vision import Scene
from sim.slots import STACK
from sim.swap import bench
from test_swap import SIZES

TONIGHT = (227.3, 88.5, 29.7)           # the layout on the real table on the evening of 2026-12-27: slots a few degrees counterclockwise, where the usual grip turns the wrist to its end
RINGS = [(255.0, -95.0, STACK)]         # a finished stack of task 3 stood on the right then


@pytest.fixture
def desk(monkeypatch):
    """The arm folded, the box and other things set out. Waiting for a person anywhere counts as a failure: nobody is there."""
    made = []

    def nobody(*_):
        raise AssertionError("nobody is there; cannot wait for Enter")

    monkeypatch.setattr(builtins, "input", nobody)

    def make(box=TONIGHT, bar="left", things=RINGS, sides=(1,), **kw):
        task = {**load_yaml("config/tasks/slot_swap.yaml"), **copy.deepcopy(SIZES), "wrist_sides": list(sides)}
        world, robot = bench(task, box=box, bar=bar, things=things, loose_base=2.7, **kw)
        made.append(world)
        robot.start()
        return world, robot, task

    yield make
    for world in made:
        world.close()


def leaning(world) -> float:
    """Degrees the bar is off vertical."""
    return float(np.degrees(np.arccos(np.clip(abs(world.data.body("bar").xmat[8]), -1, 1))))


def test_goes_there_and_back_from_the_real_layout(desk, tmp_path):
    """The real layout could not be gripped before. Now it turns the box straight itself, swaps there and back without touching the ring stack, and folds at the end."""
    world, robot, task = desk()
    assert run_cycles(robot, task, tmp_path, 1, False, say=lambda *_: None) == (1, 1)
    row = json.loads((tmp_path / "cycles.jsonl").read_text(encoding="utf-8"))
    assert row["complete"] and [(s["from"], s["to"], s["ok"]) for s in row["swaps"]] == [("left", "right", True), ("right", "left", True)]
    assert row["swaps"][0]["fixed"] == ["box dragged straight"] and not row["swaps"][1]["fixed"]
    assert world.seated_in() == "left" and world.disturbed() < 0.5 and robot.at_rest() and not robot.holding
    names = sorted(p.name.split("_", 1)[1] for p in (tmp_path / "01").glob("*.json"))
    assert names == ["check.json", "check.json", "drag.json", "move.json", "move.json"] and len(list((tmp_path / "01").glob("*.jpg"))) == 5


@pytest.mark.parametrize("box, sides", [((205.0, -100.0, 22.0), (1, -1)), ((262.0, 60.0, -30.0), (1,))])
def test_drags_the_box_to_a_good_place_with_the_bar_as_a_handle(desk, box, sides):
    """Slots far off and far away are dragged back too. The bar stays in its slot throughout."""
    world, robot, task = desk(box, "right", [], sides)
    hand = Keeper(robot, task)
    for drags in range(3):                              # if the usual wrist side cannot reach, first turn it a bit with the other side, then switch back and drag again
        view = hand.look()[1]
        if not hand.awkward(view):                      # the look that says so counts; the next one may put it half a degree to the other side of the limit
            break
        assert drags < 2, view
        hand.drag(view)
        assert world.seated_in() == "right"


@pytest.mark.parametrize("once", [True, False])
def test_for_a_single_swap_it_is_dragged_no_farther_than_that_needs(desk, once):
    """Trial 3 of 2026-12-31: the box stood a little too far out. It was dragged to where it would also have room to drift, and turned by 37 degrees for that, which a single swap does not need."""
    world, robot, task = desk((274.6, 66.2, 32.0), "left", [], (1, -1))
    hand = Keeper(robot, task)
    view = hand.look()[1]
    assert "reach" in hand.misplaced(view)
    done = hand.drag(view, once=once)
    after = hand.look()[1]
    assert world.seated_in() == "left" and not hand.misplaced(after)
    if once:
        moved = float(np.hypot(*np.subtract(done["to_mm"], view.xy_mm)))
        assert abs(done["turn_deg"]) < 0.1 and moved < 40 and abs((after.yaw_deg - view.yaw_deg + 90) % 180 - 90) < 12, (done, moved, after.yaw_deg - view.yaw_deg)
    else:
        assert abs(done["turn_deg"]) > 20 and not hand.awkward(after), "swapping on and on it still goes where there is most room"


@pytest.mark.parametrize("blind", [False, True])
def test_levels_a_twisted_bar_and_puts_it_in(desk, blind):
    """The bar caught on a slot wall and twisted in the fingers: stand it on the table nearby to level it, regrip and reinsert. Works even if the wrist camera cannot see."""
    world, robot, task = desk((205.0, 95.0, 5.0), "left", grip_friction=0.35, grip_torque=0.35)         # slippery fingers with less force let it twist, as on the real arm
    hand = Keeper(robot, task)
    if blind:
        hand.eye = None
    view = hand.look()[1]
    hand._grasp(view, "right")
    home = hand._draw(view)
    seat = dataclasses.replace(home, xy=home.xy - home.across * hand.geo.pitch)
    hand.seats = {"left": home, "right": seat}
    for off, deep in ((-7, -8), (7, -10), (-8, -12), (8, -14)):              # press until it really is crooked
        if leaning(world) < 8:
            hand._slide(seat.yaw_deg, (seat.xy + seat.along * off, 5.0), (seat.xy + seat.along * off, deep))
    assert leaning(world) > 8
    done = hand.rescue("right")
    assert world.seated_in() == "right" and done["levelled"] == 1 and not robot.holding and world.disturbed() < 0.5


def test_feels_the_bar_before_calling_it_done(desk, monkeypatch):
    """The bar rests crooked on the other slot and looks inserted in the photo: it counts only after feeling it by hand; if found crooked, grab it and reinsert."""
    world, robot, task = desk((205.0, 95.0, 5.0), "left")
    night, move = Night(robot, task, lambda *_: None), Keeper.move

    def clumsy(self, view, to):
        monkeypatch.setattr(Keeper, "move", move)
        world.set_box(*world.box, to)
        i, a, t = world.model.jnt_qposadr[world.model.body("bar").jntadr[0]], np.radians(world.box[2]) / 2, np.radians(35.0) / 2
        world.data.qpos[i + 3:i + 7] = [np.cos(a) * np.cos(t), -np.sin(a) * np.sin(t), np.cos(a) * np.sin(t), np.sin(a) * np.cos(t)]
        world.data.qpos[i:i + 3] += [0.005 * np.cos(2 * a), 0.005 * np.sin(2 * a), 0.02]
        self.arm.idle(1.0)
        assert world.seated_in() is None
        raise SkillError("lost", "no idea what state the bar is in")

    monkeypatch.setattr(Keeper, "move", clumsy)
    night.run = SwapRunner(robot, LocalSwapBrain(), task, None, None, night.say)
    out = night.swap()
    assert out["ok"] and "levelled and reinserted" in out["fixed"] and world.seated_in() == "right"


def test_picks_the_bar_up_when_it_stands_on_the_desk(desk):
    world, robot, task = desk((205.0, 95.0, 5.0), "left")
    Keeper(robot, task).aside()
    world._put("bar", 225.0, 15.0, 15.2, 20.0)
    night = Night(robot, task, lambda *_: None)
    night.cycle(None)
    assert world.seated_in() and not robot.holding


def test_puts_the_bar_down_and_folds_when_nothing_works(desk, monkeypatch, tmp_path):
    """Both slots plugged, it cannot go in: do not keep holding it; stand the bar on the table, fold the arm and stop."""
    world, robot, task = desk((205.0, 95.0, 5.0), "left")
    draw = Keeper._draw

    def jam(self, *a):
        out = draw(self, *a)
        world.plug("left", "right")
        return out

    monkeypatch.setattr(Keeper, "_draw", jam)
    said = []
    assert run_cycles(robot, task, tmp_path, 5, False, say=said.append) == (1, 0)
    assert not robot.holding and robot.at_rest() and leaning(world) < 5 and any("stopping" in s for s in said)
    assert not json.loads((tmp_path / "cycles.jsonl").read_text(encoding="utf-8"))["ready"]


def test_stops_when_asked(desk, tmp_path):
    world, robot, task = desk()
    (tmp_path / "STOP").touch()
    assert run_cycles(robot, task, tmp_path, 3, False, say=lambda *_: None) == (0, 0) and robot.at_rest()


def test_a_dead_camera_does_not_leave_the_arm_hanging(desk, tmp_path):
    world, robot, task = desk((205.0, 95.0, 5.0), "left")
    snap, n = robot.snap, [0]

    def flaky(*a):
        n[0] += 1
        if n[0] > 2:
            raise SkillError("camera", "cannot get a new overhead picture")
        return snap(*a)

    robot.snap = flaky
    assert run_cycles(robot, task, tmp_path, 3, False, say=lambda *_: None)[1] == 0
    assert not robot.holding and robot.at_rest() and world.seated_in()


def test_turns_away_to_the_side_where_nothing_stands(desk):
    """With rings on the left the arm moves aside to the right, not sweeping over them."""
    world, robot, task = desk((205.0, -95.0, -45.0), "left", [(150.0, 105.0, STACK)])
    hand = Keeper(robot, task)
    _, view = hand.look()
    assert hand.away == -60 and view.bar == "left"
    hand.move(view, "right")
    assert world.seated_in() == "right" and world.disturbed() < 0.5


def test_goes_over_the_rings_when_they_stand_in_between(desk):
    """The box is at the far right with the ring stack between it and the free table: pass over it high, without touching."""
    world, robot, task = desk((180.0, -120.0, -62.0), "left")
    hand = Keeper(robot, task)
    view = hand.look()[1]
    hand._grasp(view, "right")
    home = hand._draw(view)
    hand.seats = {"left": home, "right": dataclasses.replace(home, xy=home.xy - home.across * hand.geo.pitch)}
    hand.rescue("right")
    assert world.seated_in() == "right" and world.disturbed() < 0.5


def test_keeps_its_own_height_after_another_task_used_the_robot(desk):
    """Task 3 raised the travel height to 78 mm. Task 2 reusing the same robot must use its own height, or it cannot grab a farther box."""
    world, robot, task = desk((222.0, 88.0, 0.0), "left")
    robot.travel = 78.0
    hand = Keeper(robot, task)
    assert robot.travel == hand.travel < 62 and not hand.awkward(hand.look()[1])


def test_looks_at_the_box_with_the_desk_calibration(desk):
    """The wrist camera uses table.wrist to look at the box on the table, but still the rig's values for the bar in the hand. Without a measured table.wrist the rig's are used for both."""
    world, robot, task = desk()
    plain = Keeper(robot, task).eye
    robot.table.wrist = {"at_mm": [9.2, 68.3, -14.9], "turn": [-2.6768, 0.0017, 0.0375]}
    eye = Keeper(robot, task).eye
    r, p = np.eye(3), np.array([0.0, 0.0, 130.0])
    assert plain.desk is plain.cam and np.allclose(eye.held(33.0)[1], plain.held(33.0)[1])
    assert np.linalg.norm(eye.box(r, p, [0.0, 60.0, 30.0], 1.5)[1] - plain.box(r, p, [0.0, 60.0, 30.0], 1.5)[1]) > 1.0


def test_finds_what_else_is_on_the_real_desk(rig):
    """A real photo from the evening of 2026-12-27: avoid the ring stack on the right; the slot box, the arm and shadows do not count."""
    task, cam = load_yaml("config/tasks/slot_swap.yaml"), Table.load(ROOT / "tests/data/real_table.json").camera
    scene = Scene(cv2.imread(str(ROOT / "tests/data/slots/desk_with_rings.jpg")), cam, rig)
    view = look_at_box(scene, task)
    assert view.bar == "left" and np.hypot(*(view.xy_mm - [227, 88])) < 12
    points = others(scene, view, Slots.from_task(task))
    assert len(points) > 40 and np.hypot(*(points - [250, -110]).T).max() < 50
