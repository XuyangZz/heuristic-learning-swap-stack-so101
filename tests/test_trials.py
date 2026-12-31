"""The scored trials: layouts the arm can do, a plan that is followed, every trial on record."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from gso101 import reach
from gso101.config import ROOT, load_yaml
from gso101.slots import Slots
from gso101.table import Table
from sim import anywhere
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


@pytest.fixture(scope="module")
def leaning():
    return trials.planning_robot(sim=True, far_mm=420.0)[0]


@pytest.mark.parametrize("name", list(trials.CRITERIA))
def test_with_the_far_reach_the_layouts_cover_all_of_it(leaning, name):
    """The user, 2026-12-31: ten layouts within 25 cm test only part of what the arm can do; spread them over all of it, near and far, left and right, large and small angles."""
    task = load_yaml(f"config/tasks/{name}.yaml")
    layouts = trials.draw_layouts(name, 10, 3, leaning, task)
    assert layouts == trials.draw_layouts(name, 10, 3, leaning, task) != trials.draw_layouts(name, 10, 4, leaning, task)
    geo = Slots.from_task(load_yaml("config/tasks/slot_swap.yaml"))
    things = {"cube_plate": {"cube": (29 / 2 ** 0.5, 29.0), "plate": (70.0, 14.0)}, "slot_swap": {"box": (np.hypot(*geo.box[:2]) / 2, geo.box[2] + geo.proud)},
              "ring_stack": dict.fromkeys(("peg", "flat", "tall"), (20.0, 55.0))}[name]
    for thing, (half, high) in things.items():
        spots = np.array([lay[thing] for lay in layouts])
        r, b = np.array([trials.distance(p) for p in spots]).T
        cells = [(k, *trials.at(*c[:2])) for k, piece in enumerate(trials.pieces(trials.places(leaning, half, high), 10)) for c in piece]
        nearest = [cells[int(np.argmin([np.hypot(*(p - c[1:])) for c in cells]))][0] for p in spots]
        assert len(set(nearest)) >= 9, nearest                  # one in each piece; at a border the nearest cell may be the neighbour's
        assert min(np.hypot(*(p - q)) for i, p in enumerate(spots) for q in spots[:i]) > (60 if thing == "plate" else 70)
        for side in (1, -1):
            assert (r[b * side > 25] > 320).any() and (r[b * side > 0] < 310).any(), (r, b)
        assert all(anywhere.free(leaning, p + np.array(o) * trials.NEAR_MM, half, high) for p in spots for o in trials.AROUND)
    if name == "slot_swap":
        turn = np.array([(lay["yaw"] - trials.distance(lay["box"])[1] + 180) % 360 - 180 for lay in layouts])
        assert (np.histogram(turn, np.linspace(-90, 90, 11))[0] == 1).all(), turn
        for part in (b > 0, b < 0, r > 315, r < 315):
            assert (np.abs(turn[part]) > 45).any() and (np.abs(turn[part]) < 45).any(), (turn, part)
        assert sorted(lay["bar"] for lay in layouts) == ["left"] * 5 + ["right"] * 5
    elif name == "cube_plate":
        turn = np.array([(lay["yaw"] - trials.distance(lay["cube"])[1] + 45) % 90 - 45 for lay in layouts])
        assert (np.histogram(turn, np.linspace(-45, 45, 11))[0] == 1).all() and all(-45 <= lay["yaw"] <= 45 for lay in layouts), turn
        assert all(np.hypot(*np.subtract(lay["cube"], lay["plate"])) >= 124.8 for lay in layouts), "room for the open fingers between cube and rim"
    else:
        assert all(np.hypot(*np.subtract(lay[p], lay[q])) > 80 for lay in layouts for p, q in (("peg", "flat"), ("peg", "tall"), ("flat", "tall")))


def test_a_plan_for_the_real_desk_is_tried_under_its_camera():
    """The real camera hangs differently from the simulated one: a box it just sees whole could be cut off in the simulation."""
    task = load_yaml("config/tasks/slot_swap.yaml")
    hung = reach.moved(Table.load(ROOT / "tests" / "data" / "real_table.json").camera, 20.0, 15.0, 80.0)
    camera = {k: v for k, v in hung.to_dict().items() if k in ("K", "dist", "R", "t", "size")}
    world, robot = trials.open_sim("slot_swap", task, {"far_mm": 420.0, "camera": camera})
    robot.start()
    for r, b, turn in ((330.0, 86.0, 20.0), (400.0, -80.0, -60.0), (240.0, 62.0, 80.0)):
        lay = {"box": trials.at(r, b), "yaw": b + turn, "bar": "left"}
        assert anywhere.free(robot, lay["box"], 45.0, 41.0)
        trials.put(world, robot, "slot_swap", lay)
        seen = trials.observe(robot, "slot_swap", task, robot.snap(robot.rig["arm_shadow_mm"]), lay)
        assert trials.differences("slot_swap", lay, seen) == [] and np.hypot(*np.subtract(seen["box"], lay["box"])) < 3.0, (lay, seen)


def test_a_slot_that_cannot_be_told_from_afar_does_not_hold_up_the_trial():
    """At the far corners the top of the bar covers just the white wall beside its slot, and the empty slot then looked as white (2026-12-31, simulation: once in 80 layouts the wrong slot was
    read, and the trial could not have been started). Near the arm the photo has to show it."""
    task = load_yaml("config/tasks/slot_swap.yaml")
    world, robot = trials.open_sim("slot_swap", task, {"far_mm": 420.0})
    robot.start()
    told = []
    for r, b, turn, bar in ((349.0, -77.0, 20.0, "right"), (324.0, -79.0, 10.0, "right"), (308.0, -76.0, 20.0, "left"), (388.0, -71.0, 68.0, "right"), (240.0, 40.0, 30.0, "left")):
        lay = {"box": trials.at(r, b), "yaw": b + turn, "bar": bar}
        trials.put(world, robot, "slot_swap", lay)
        seen = trials.observe(robot, "slot_swap", task, robot.snap(robot.rig["arm_shadow_mm"]), lay)
        assert trials.differences("slot_swap", lay, seen) == [], (lay, seen)
        told.append(seen["bar"])
    assert None in told[:4] and told[4] == "left", told
    assert "stand the bar" in trials.differences("slot_swap", lay, {**seen, "bar": None})[0]


@pytest.mark.parametrize("name", list(trials.CRITERIA))
def test_all_layouts_in_one_picture(leaning, name, tmp_path, monkeypatch):
    task, grey = load_yaml(f"config/tasks/{name}.yaml"), np.full((720, 1280, 3), 90, np.uint8)
    for robot in (leaning, *([trials.planning_robot(sim=True)[0]] if name == "cube_plate" else [])):         # without the farther reach there are no pieces to show
        layouts = trials.draw_layouts(name, 5, 3, robot, task)
        drawn = trials.overview(robot, name, task, layouts, grey)
        assert (grey == 90).all() and drawn.shape == grey.shape
        for spot in (lay[k] for lay in layouts for k in lay if k not in ("yaw", "bar")):
            u, v = np.round(robot.cam.project([[*robot.cam.from_robot(spot), 0.0]])[0]).astype(int)
            here = drawn[max(v - 80, 0):v + 80, max(u - 80, 0):u + 80]
            assert (here.max(-1) > 200).any() and (here.max(-1) < 40).any(), "an outline there, light with a dark edge"
    # a plan made on another desk can be looked at without one of one's own, and with one: through the camera it names
    drawn_for, own = trials.planning_robot, []
    monkeypatch.setattr(trials, "planning_robot", lambda sim, far_mm=0.0: drawn_for(True, far_mm) if sim or own else (_ for _ in ()).throw(trials.MissingSetting("no rig here")))
    plan = {"task": name, "n": 5, "far_mm": 420.0, "drawn_for": "real desk", "layouts": trials.draw_layouts(name, 5, 3, leaning, task),
            "camera": {k: v for k, v in Table.load(ROOT / "tests" / "data" / "slots" / "table_20261230.json").camera.to_dict().items() if k in ("K", "dist", "R", "t", "size")}}
    for own[:] in ([], [True]):
        robot, image = trials.desk(plan)
        assert abs(robot.cam.centre[2] - 557) < 2 and np.hypot(*(robot.cam.centre - leaning.cam.centre)[:2]) > 30 and image.shape == (720, 1280, 3)
    assert trials.draw_all(tmp_path, plan).stat().st_size > 20000


def test_without_a_camera_the_desk_is_drawn_plain(leaning, monkeypatch, capsys):
    from gso101.real import HardwareProblem
    from tools import calibrate

    def busy(rig):
        raise HardwareProblem("the top camera is in use by process [1]")

    monkeypatch.setattr(calibrate, "Frames", busy)
    image = calibrate.desk_photo(leaning.rig, leaning.cam)
    assert image.shape == (720, 1280, 3) and "in use" in capsys.readouterr().out
    u, v = np.round(leaning.cam.project([[*leaning.cam.from_robot((120.0, 0.0)), 0.0]])[0]).astype(int)
    assert (image[v, u] == 170).all() and image[50, 50].tolist() == [104, 116, 62], "the folded arm grey, the mat green"


def test_plan_draws_its_picture(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(trials, "RESULTS", tmp_path / "results")
    trials.make_plan(SimpleNamespace(task="cube_plate", n=4, seed=8, sim=True, far=420.0, allow_changes=True))
    folder = next((tmp_path / "results").iterdir())
    plan = json.loads((folder / "plan.json").read_text())
    assert plan["seed"] == 8 and "likewise for the plate" in plan["drawing"] and (folder / "layouts.jpg").exists() and "layouts.jpg" in capsys.readouterr().out
    trials.show(SimpleNamespace(folder=str(folder), photo=str(folder / "layouts.jpg")))
    said = capsys.readouterr().out
    assert said.count(" cm at ") == 8 and said.count("clockwise") == 4, "cube and plate of four layouts, in words"
    assert trials.described("slot_swap", {"box": trials.at(300, -24).tolist(), "yaw": -44.0, "bar": "left"}) == "box 30 cm at 24° right, turned 20° clockwise, bar in its left slot"
    with pytest.raises(SystemExit, match="drawn for the simulated desk"):
        trials.for_this_desk(plan, real=True)                   # its camera hangs elsewhere
    trials.for_this_desk(plan, real=False)
    with pytest.raises(SystemExit, match="not a picture of"):
        trials.show(SimpleNamespace(folder=str(folder), photo="docs/range.jpg"))
    assert trials.open_sim("cube_plate", load_yaml("config/tasks/cube_plate.yaml"), plan)[1].env.far == 420.0, "the simulated arm may lean out as well"


def test_far_trials_need_the_far_calibration(tmp_path, monkeypatch, leaning):
    plan = {"task": "ring_stack", "n": 1, "seed": 1, "created": "t", "commit": "abc", "criterion": "c", "far_mm": 420.0, "layouts": [{}]}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    monkeypatch.setattr(trials, "check_frozen", lambda plan: None)
    monkeypatch.setattr(trials.record, "committed", lambda path: True)
    monkeypatch.setattr(trials, "real_robot", lambda: (leaning, None, True))
    with pytest.raises(SystemExit, match="tools/calibrate.py far"):
        trials.go(SimpleNamespace(folder=str(tmp_path)))
    monkeypatch.setattr(trials, "real_robot", lambda: (trials.planning_robot(sim=True)[0], None, True))
    with pytest.raises(SystemExit, match="drawn for workspace.far_mm 420"):
        trials.go(SimpleNamespace(folder=str(tmp_path)))
    assert not (tmp_path / "real.jsonl").exists()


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


def test_the_harder_simulation_is_recorded_on_its_own(tmp_path, monkeypatch):
    """What counts as harder is applied to each task's bench, differently for each layout and the same every time."""
    built = {}
    monkeypatch.setattr(trials, "_bench", lambda name, task, far_mm, **how: built.setdefault(name, []).append(how) or (None, SimpleNamespace(rig={"cameras": {"wrist": {"hand_eye": {"turn": [0.1, 0.0, 0.0]}}}})))
    for name in trials.CRITERIA:
        for seed in (1, 1, 2):
            _, robot = trials.open_sim(name, {}, {"far_mm": 420.0}, np.random.default_rng(seed))
            assert (robot.rig["cameras"]["wrist"]["hand_eye"]["turn"] == [0.1, 0.0, 0.0]) == (name == "cube_plate")
        trials.open_sim(name, {}, {"far_mm": 420.0})
        first, again, other, plain = built[name]
        assert first == again != other and plain == {} and all(first[k] == v for k, v in trials.HARDER.items()) and len(first) > len(trials.HARDER) + 1
    plan = {"task": "cube_plate", "n": 2, "seed": 1, "created": "t", "commit": "abc", "criterion": "c", "decisions": "rules", "layouts": [{"cube": [300.0, 0.0], "yaw": 0.0, "plate": [250.0, 200.0]}] * 2}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    monkeypatch.setattr(trials, "check_frozen", lambda *_: None)
    monkeypatch.setattr(trials, "sim_trial", lambda folder, plan, i, harder: {"trial": i, "success": not harder or i == 1, "seconds": 30 + i, "error": None if not harder or i == 1 else "SkillError: missed"})
    for harder in (False, True):
        trials.run_sim(SimpleNamespace(folder=str(tmp_path), allow_changes=True, harder=harder))
    text = trials.report_text(tmp_path, plan)
    assert "same layouts: 2 of 2" in text and "stickier joints): 1 of 2" in text and "| yes, 32 s | **no**, 32 s | – |" in text and "harder: SkillError: missed" in text


def test_a_trial_in_simulation_is_recorded(tmp_path, monkeypatch):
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
    monkeypatch.setattr(trials, "sim_trial", lambda *_: pytest.fail("that layout has been done"))
    trials.run_sim(SimpleNamespace(folder=str(folder), allow_changes=True))
    assert trials.rows(folder, "sim") == [line]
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
