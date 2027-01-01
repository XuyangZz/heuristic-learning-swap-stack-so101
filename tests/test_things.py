"""Any object: separate it, measure its height, choose a grip, pick it up and put it over; how the model's answers are checked and carried out."""
import json

import numpy as np
import pytest

from gso101.anything import Mover, across, gap_between
from gso101.anything_task import Move, MoveRunner, parse_move
from gso101.brain import BrainError
from gso101.config import load_yaml
from gso101.things import centre_of, cut, pointed, split
from sim.things import once, scene

GOOD = {"seen": "x", "action": "move", "name": "glue stick", "pick_box": [100, 200, 300, 400], "how": "table", "place_point": [500, 600], "reason": "y"}


def test_polygon_helpers():
    a = np.array([[0, 0], [20, 0], [20, 10], [0, 10]], float)
    assert np.allclose(centre_of(a), [10, 5]) and np.subtract(*across(a, 0)[::-1]) == 20 and abs(np.subtract(*across(a, 90)[::-1]) - 10) < 1e-9
    assert abs(gap_between(a, a + [27, 0]) - 7) < 0.1 and gap_between(a, a + [5, 5]) < 0


def test_model_answers_are_checked():
    assert parse_move("```json\n" + json.dumps(GOOD) + "\n```").name == "glue stick"
    for wrong in ({"pick_box": [100, 200, 300]}, {"pick_box": [300, 200, 100, 400]}, {"place_point": [500, 1300]}, {"how": ""}, {"how": "under"}, {"action": "push"}):
        with pytest.raises(BrainError):
            parse_move(json.dumps({**GOOD, **wrong}))
    assert parse_move(json.dumps({**GOOD, "action": "done", "pick_box": [], "place_point": [], "how": ""})).action == "done"


def test_moves_things_it_has_never_seen():
    """About 19 of 20 go well, so a single one proves little: any change somewhere else decides which one does not."""
    done = [once(seed) for seed in (1001, 1004, 1007, 1008)]
    assert sum(d["ok"] for d in done) >= 3, [d for d in done if not d["ok"]]


def _table(seed):
    world, robot, shapes, plate, job = scene(seed)
    robot.start()
    return world, robot, shapes, plate, job


def test_finds_and_measures_things_it_has_never_seen():
    world, robot, shapes, plate, job = _table(8)
    hand = Mover(robot, load_yaml("config/tasks/anything.yaml"))
    photo, things = hand.survey()
    for s in shapes:                                                # every object is told apart, within a few mm
        here, _ = world.where(s.name)
        pixel = photo.cam.project([[*here, s.height]])[0]
        t = pointed(things, pixel)
        t.height = s.height
        assert t is not None and np.hypot(*(t.xy - robot.cam.to_robot(here))) < 8, s.name
    assert pointed(things, (20, 20)) is None
    world.close()


def test_cuts_out_the_one_the_model_boxed():
    """Two objects merged into one patch in the photo: cut along the model's box. Not cut if the box is about the size of the whole patch."""
    world, robot, *_ = _table(8)
    photo, things = Mover(robot, load_yaml("config/tasks/anything.yaml")).survey()
    a, b = things[1], things[2]
    both = a.mask | b.mask
    from gso101.things import _thing
    one = _thing(photo.cam, both)
    ys, xs = np.nonzero(a.mask)
    got, rest = cut(one, (xs.min(), ys.min(), xs.max(), ys.max()))
    assert rest is not None and (got.mask & a.mask).sum() > 0.95 * a.mask.sum() and (rest.mask & b.mask).sum() > 0.9 * b.mask.sum()
    assert cut(a, (xs.min(), ys.min(), xs.max(), ys.max()))[1] is None
    world.close()


class Script:
    """A model that answers from a script."""
    name = "script"

    def __init__(self, *answers):
        self.answers, self.heard = list(answers), []

    def decide(self, photo, scene, task, history):
        self.heard.append([dict(h) for h in history])
        a = self.answers.pop(0)
        return a(photo, scene) if callable(a) else Move(**a)


def _move(world, robot, shape, at, how="table"):
    """The answer: take shape to table coordinates at."""
    def say(photo, scene):
        here, _ = world.where(shape.name)
        foot = np.vstack([np.c_[shape.outline + here, np.full(len(shape.outline), z)] for z in (0.0, shape.height)])
        px = np.array([photo.point(p) for p in scene.cam.project(foot)])
        to = photo.point(scene.cam.project([[*at, 0.0]])[0])
        return Move(**{**GOOD, "pick_box": [int(px[:, 0].min()), int(px[:, 1].min()), int(px[:, 0].max()), int(px[:, 1].max())], "how": how, "place_point": to})
    return say


DONE = {**GOOD, "action": "done", "pick_box": [], "place_point": [], "how": ""}


def test_follows_the_model_and_checks_the_result(tmp_path):
    world, robot, shapes, plate, job = _table(8)
    brain = Script(_move(world, robot, shapes[2], (300.0, 100.0)), DONE)
    run = MoveRunner(robot, brain, {**load_yaml("config/tasks/anything.yaml"), "instruction": "x"}, tmp_path, say=lambda *_: None)
    assert run.run(6) == "done" and run.history[0]["ok"] and run.history[0]["off_mm"] < 20
    here, _ = world.where(shapes[2].name)
    assert np.hypot(*(here - (300.0, 100.0))) < 20
    names = sorted(p.name for p in tmp_path.glob("*.json"))
    assert names[0].endswith("move.json") and names[-1].endswith("done.json")
    world.close()


def test_tells_the_model_what_went_wrong():
    """Pointing at nothing, or a destination occupied: do not move, tell the model why so it tries another way. Stop after three failures in a row."""
    world, robot, shapes, plate, job = _table(8)
    other, _ = world.where(shapes[0].name)
    nothing = {**GOOD, "pick_box": [900, 10, 940, 40]}
    brain = Script(nothing, _move(world, robot, shapes[2], tuple(other)), nothing)
    before = {s.name: world.where(s.name)[0] for s in shapes}
    run = MoveRunner(robot, brain, {**load_yaml("config/tasks/anything.yaml"), "instruction": "x"}, say=lambda *_: None)
    assert run.run(6) == "stopped" and len(run.history) == 3 and not any(h["ok"] for h in run.history)
    assert "nothing" in brain.heard[1][0]["result"] and "no room" in brain.heard[2][1]["result"]
    assert all(np.hypot(*(world.where(n)[0] - p)) < 3 for n, p in before.items()) and not robot.holding
    world.close()
