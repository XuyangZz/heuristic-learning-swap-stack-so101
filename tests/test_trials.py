"""The scored trials: layouts the arm can do, a plan that is followed, every trial on record."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from gso101.config import load_yaml
from tools import trials


@pytest.mark.parametrize("name", list(trials.CRITERIA))
def test_layouts_are_drawn_from_the_seed_and_apart(name):
    robot, table = trials.planning_robot(sim=True)
    task = load_yaml(f"config/tasks/{name}.yaml")
    layouts = trials.draw_layouts(name, 3, 5, robot, task)
    assert table is None and layouts == trials.draw_layouts(name, 3, 5, robot, task)
    assert layouts != trials.draw_layouts(name, 3, 6, robot, task)
    for lay in layouts:
        spots = [np.array(v) for k, v in lay.items() if k in ("cube", "plate", "box", "peg", "flat", "tall")]
        assert all(np.hypot(*(a - b)) > 50 for i, a in enumerate(spots) for b in spots[:i])


@pytest.mark.parametrize("name", list(trials.CRITERIA))
def test_as_many_layouts_on_the_left_as_on_the_right(name):
    """Ten layouts drawn freely for the arm on 2026-12-31 all had the box on its right."""
    robot, _ = trials.planning_robot(sim=True)
    task = trials.as_on_the_arm(name, load_yaml(f"config/tasks/{name}.yaml"))
    left = [lay[trials.MAIN[name]][1] > 0 for lay in trials.draw_layouts(name, 4, 11, robot, task)]
    assert sum(left) == 2
    orders = {tuple(trials.sides(np.random.default_rng(s), 10)) for s in range(20)}
    assert all(sum(o) == 0 for o in orders) and len(orders) > 15 and abs(sum(trials.sides(np.random.default_rng(1), 5))) == 1


def test_a_wrong_layout_is_refused_with_how_to_move_it():
    planned = {"cube": [200.0, 50.0], "yaw": 0.0, "plate": [200.0, -100.0]}
    seen = {"cube": [230.0, 40.0], "yaw": 40.0, "plate": None}
    said = trials.differences("cube_plate", planned, seen)
    assert said[0] == "the cube is 32 mm off: move it 30 mm towards the base and 10 mm to the arm's left"
    assert "the plate is not seen" in said and "turn the cube as drawn" in said
    assert trials.differences("cube_plate", planned, {"cube": [205.0, 55.0], "yaw": 89.0, "plate": [195.0, -96.0]}) == []
    assert trials.differences("ring_stack", {"peg": [200, 0], "flat": [180, 80], "tall": [180, -80]},
                              {"peg": [200, 0], "flat": [180, 80], "tall": [180, -80], "on": ["flat"]}) == ["take the rings off the post"]


def test_the_report_counts_every_trial_and_marks_the_first_try(tmp_path):
    plan = {"task": "cube_plate", "n": 3, "seed": 1, "created": "t", "commit": "abc", "criterion": "c", "decisions": "rules"}
    folder = tmp_path / "20260101_000000_cube_plate"
    folder.mkdir()
    (folder / "plan.json").write_text(json.dumps(plan))
    trials.write_rows(folder, "sim", [{"trial": i, "success": True} for i in (1, 2, 3)])
    trials.write_rows(folder, "real", [{"trial": 1, "success": True, "program": "done"},
                                       {"trial": 2, "success": False, "program": "done", "note": "cube on the rim", "error": None},
                                       {"trial": 3, "success": None, "program": "done"}])
    text = trials.report_text(folder, plan)
    assert "**1 of 2 (50 %)**, 1 trials still to run" in text and "3 of 3 (100 %)" in text
    assert "cube on the rim" in text and "first try of this version" in text


def test_a_trial_in_simulation_is_recorded(tmp_path):
    folder = tmp_path / "plan"
    folder.mkdir()
    robot, _ = trials.planning_robot(sim=True)
    plan = {"task": "cube_plate", "n": 1, "commit": None,
            "layouts": trials.draw_layouts("cube_plate", 1, 7, robot, load_yaml("config/tasks/cube_plate.yaml"))}
    (folder / "plan.json").write_text(json.dumps(plan))
    trials.run_sim(SimpleNamespace(folder=str(folder), allow_changes=True))
    line = trials.rows(folder, "sim")[0]
    assert line["success"] and line["check_would_refuse"] == [] and line["judged_by"] == "simulator"
    assert json.loads((folder / "sim_01" / "run.json").read_text())["brain"] == "local"
    with pytest.raises(SystemExit, match="not the version in the plan"):
        trials.check_frozen({"commit": "0" * 40})


def test_box_layouts_suit_the_real_arm():
    """Seen past the folded gripper, not swept when the hand lifts, and reachable with the wrist turning the one way the
    real arm may turn it."""
    from gso101.slots import BoxView, other
    from gso101.swap import Swapper

    robot, _ = trials.planning_robot(sim=True)
    task = trials.as_on_the_arm("slot_swap", load_yaml("config/tasks/slot_swap.yaml"))
    assert task["wrist_sides"] == [1]
    hand = Swapper(robot, task)
    for lay in trials.draw_layouts("slot_swap", 8, 2, robot, task):
        (x, y), yaw, bar = lay["box"], lay["yaw"], lay["bar"]
        assert trials.in_view_from_rest(hand, x, y, yaw, bar)
        for dx, dy, turn in ((0, 0, 0), (12, 0, 0), (0, -12, 0), (0, 0, 10), (0, 0, -10)):        # put a little off, still fine
            at = np.array([x + dx, y + dy])
            hand.plan(BoxView(None, at, yaw + turn, yaw + turn, bar), other(bar))          # raises if the arm cannot


def test_a_box_trial_in_simulation_starts_from_the_folded_arm(tmp_path):
    folder = tmp_path / "plan"
    folder.mkdir()
    robot, _ = trials.planning_robot(sim=True)
    task = load_yaml("config/tasks/slot_swap.yaml")
    plan = {"task": "slot_swap", "n": 1, "commit": None, "layouts": trials.draw_layouts("slot_swap", 1, 3, robot, task)}
    (folder / "plan.json").write_text(json.dumps(plan))
    trials.run_sim(SimpleNamespace(folder=str(folder), allow_changes=True))
    line = trials.rows(folder, "sim")[0]
    assert line["success"] and line["check_would_refuse"] == [], line


def test_ring_layouts_leave_room_to_fold_afterwards():
    """On 2026-12-30 three of 32 layouts ended with the finished stack straight ahead: the arm stayed out and the next trial could not have started."""
    from gso101.rings import PartsView
    from gso101.stack import Stacker

    robot, _ = trials.planning_robot(sim=True)
    task = load_yaml("config/tasks/ring_stack.yaml")
    hand = Stacker(robot, task)
    for lay in trials.draw_layouts("ring_stack", 6, 4, robot, task):
        for shift in ((0, 0), (12, 0), (-12, 0), (0, 12), (0, -12)):
            assert not hand._in_the_way(PartsView(np.array(lay["peg"]) + shift, hand.parts.order, {}))


def test_says_beforehand_what_could_spoil_the_trials(monkeypatch):
    robot, _ = trials.planning_robot(sim=True)
    image = np.full((720, 1280, 3), (105, 115, 60), np.uint8)
    layouts = [{"box": [220.0, 90.0], "yaw": 0.0, "bar": "left"}, {"box": [190.0, -110.0], "yaw": 0.0, "bar": "left"}]
    monkeypatch.setattr(trials.os, "getloadavg", lambda: (1.0, 1.0, 1.0))
    monkeypatch.setattr(trials.os, "cpu_count", lambda: 32)
    assert trials.warnings(robot, layouts, image) == []
    dark = image.copy()
    dark[:, :660] = (45, 50, 28)                              # the left of the picture is the arm's left
    said = trials.warnings(robot, layouts, dark)
    assert len(said) == 1 and "box of trial 1" in said[0]
    monkeypatch.setattr(trials.os, "getloadavg", lambda: (30.0, 20.0, 10.0))
    assert "busy" in trials.warnings(robot, layouts, image)[0]


def test_a_trial_does_not_care_whether_anyone_is_listening():
    class Gone:
        def write(self, text):
            raise BrokenPipeError(32, "Broken pipe")
        flush = lambda self: self.write("")

    out = trials._Mute(Gone())
    print("recording started", file=out, flush=True)          # would have ended the trial
