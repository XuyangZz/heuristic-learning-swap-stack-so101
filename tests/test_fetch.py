"""Things far out or far to the side (workspace.far_mm set): the slot box of task 2 and the post and rings of task 3 are brought nearer first, then handled as usual."""
import dataclasses

import numpy as np
import pytest

from gso101.config import load_yaml
from gso101.fetch import JUMP, Tow
from gso101.kinematics import Unreachable, grasp_point
from gso101.rings import look_at_parts
from gso101.safety import BESIDE, SafetyError, densify
from gso101.skills import BESIDE_DEG, ROUND_MM, SkillError
from gso101.slots import Slots, at, look_at_box, polar, turned
from gso101.stack import Stacker
from gso101.swap_keep import Keeper
from gso101.swap_task import LocalSwapBrain, SwapRunner
from hands import camera
from sim import anywhere, stack, swap


def ideal(world, robot, xy):
    """Where the calibrated camera puts a true position on the desk. The tests' calibration was made near the arm and is some mm off far out; that is not the recognition's doing."""
    return robot.cam.to_robot(robot.cam.to_table(camera(world).project([[*xy, 0.0]]))[0])


@pytest.fixture
def made():
    """Builds a bench of task 2 or 3 with the hand allowed to lean out; closes it afterwards."""
    worlds = []

    def make(kind, far=anywhere.FAR, **kw):
        task = load_yaml(f"config/tasks/{'slot_swap' if kind is swap else 'ring_stack'}.yaml")
        if kind is swap:
            task["wrist_sides"] = [1, -1]
        world, robot = kind.bench(task, far_mm=far, **kw)
        worlds.append(world)
        return world, robot, task

    yield make
    for world in worlds:
        world.close()


# ---- the slot box ----
@pytest.mark.parametrize("r, b, turn, bar", [
    (370, 20, 35, "left"),              # slanting: the closing fingers turn it square
    (320, -50, 78, "right"),            # lying nearly crosswise: turned on the spot first
    (240, 38, 90, "left"),              # exactly crosswise: from one photo to the next left and right were mixed up, so the bar went back where it came from and that counted as done
    (406, -37, -77, "left"),            # at the very end of the reach it takes two pulls (2026-12-31: gave up)
    (175, -78, -30, "right"),           # right beside the base
], ids=["slanting", "crosswise", "exactly crosswise", "farthest", "beside the base"])
def test_the_slot_box_may_stand_anywhere_at_any_angle(r, b, turn, bar):
    done = anywhere.swap_trial(3, 1.5, (*at(r, b), b + turn, bar))
    assert done["ok"] and done["moves"] >= 1, done["log"]


def test_a_box_lying_crosswise_does_not_fall_over(made):
    """2026-12-31: held by the two ends of the bar and pulled across its short side the box fell over on a desk with much friction. The bar then looked as if it stood in the other slot, and
    that was reported as done. Now the box is turned on the spot first; and nothing may lift it. (As the fingers close, the moving one pushes the bar over to the other: that tips a box as light
    as this by up to 12 degrees for a moment, wherever it stands. It would fall at 55.)"""
    world, robot, task = made(swap, box=(*at(289, 24), 24.0 + 87.0), bar="left", desk=0.6, box_g=24.0)
    hand = Keeper(robot, task)
    tick, tipped = world.tick, [0.0]

    def watched():
        tick()
        tipped[0] = max(tipped[0], float(np.degrees(np.arccos(np.clip(world.data.body("slots").xmat[8], -1, 1)))))
    world.tick = watched
    view = hand.look()[1]
    done = hand.fetch.bring(view)
    assert done["turned_from_deg"] > 80 and 25 < abs(turned(world.box[:2], world.box[2])) < 68, (done, world.box)
    after = hand.look()[1]
    assert after.bar == view.bar == world.seated_in() == "left"                 # turned, but the slots keep their names
    done = hand.fetch.bring(after)
    assert done["held_by"] == "sides" and polar(world.box[:2])[0] < 245 and world.seated_in() == "left" and tipped[0] < 15.0, (done, world.box, tipped)


@pytest.mark.parametrize("r, b", [(250, -49), (294, -49), (265, 30)])
def test_the_fingertips_come_down_in_front_of_a_crosswise_box_not_on_it(made, r, b):
    """2026-12-31, simulation: leaning, the hand comes down on an arc, up to 9 mm farther out at the height of the box than at the desk. The tips came down on its edge, six times in the same place, and the
    run ended there. Here the photo is 2 mm off as well."""
    turn = -89.0 if b < 0 else 89.0
    world, robot, task = made(swap, box=(*at(r, b), b + turn), bar="left")
    hand = Keeper(robot, task)
    view = hand.look()[1]
    hand.fetch.swivel(dataclasses.replace(view, xy_mm=at(polar(view.xy_mm)[0] + 2.0, polar(view.xy_mm)[1])))
    assert abs(turned(world.box[:2], world.box[2])) < 60, world.box


def test_a_box_lying_crosswise_very_far_out_is_carried_in_before_it_is_turned(made):
    """2026-12-31, simulation: turned on the spot at 40 cm it was pushed to 43-45 cm, out of reach, in 5 of 12 runs. The fingers take the box itself by its two ends and
    carry it just above the desk. Sliding it on the desk instead it reared up by 21-28 degrees: so wide open the fingers hold it by its upper edges only."""
    world, robot, task = made(swap, box=(*at(397.6, -27.3), -27.3 + 85.8), bar="right", desk=0.6, box_g=24.0)
    hand = Keeper(robot, task)
    tick, tipped = world.tick, [0.0]

    def watched():
        tick()
        tipped[0] = max(tipped[0], float(np.degrees(np.arccos(np.clip(world.data.body("slots").xmat[8], -1, 1)))))
    world.tick = watched
    done = hand.fetch.bring(hand.look()[1])
    assert done["held_by"] == "box" and 280 < polar(world.box[:2])[0] < 325 and world.seated_in() == "right" and tipped[0] < 12.0, (done, world.box, tipped)
    after = hand.look()[1]
    assert abs(turned(world.box[:2], world.box[2])) > 70 and after.bar in ("right", None)            # still crosswise, and the slots keep their names
    assert "turned_from_deg" in hand.fetch.bring(after)                                               # from here it is turned as before


@pytest.mark.parametrize("felt, says", [(False, "came out"), (True, "misread")])
def test_a_bar_that_changed_slots_on_the_way_is_not_done(made, monkeypatch, felt, says):
    """Dragging cannot move the bar to the other slot. If the photo says so, it has come out, or was misread from afar: the hand has to feel for it."""
    world, robot, task = made(swap, box=(*at(200, 28), 20.0), bar="right")
    said, run = [], SwapRunner(robot, LocalSwapBrain(), task, say=lambda text: said.append(text))
    run.stood, run.goal = "left", "right"                       # as if it had been seen in the left slot before the box was dragged here
    monkeypatch.setattr(run.hand, "touch", lambda view: felt)
    moved = []
    monkeypatch.setattr(run.hand, "move", lambda view, to: moved.append(to) or (_ for _ in ()).throw(SkillError("test", "enough")))
    assert run.step() == ("continue" if felt else "stopped") and any(says in line for line in said), said
    assert moved == (["left"] if felt else []), moved


def test_without_the_far_reach_a_far_box_is_left_alone(made):
    """The base may be standing loose on the desk: then the arm must not stretch out, but say what would help."""
    world, robot, task = made(swap, far=0.0, box=(*at(350, 40), 40.0), bar="left")
    said, before = [], world.box
    assert SwapRunner(robot, LocalSwapBrain(), task, say=said.append).run(3) == "stopped"
    assert "Reaching farther" in " ".join(said) and np.allclose(before, world.box, atol=0.3), said


def test_to_left_makes_no_sense_for_a_box_lying_crosswise(made):
    world, robot, task = made(swap, box=(*at(240, 38), 38.0 + 86.0), bar="left")
    said, before = [], world.box
    assert SwapRunner(robot, LocalSwapBrain(), {**task, "to": "right"}, say=said.append).step() == "stopped" and "crosswise" in said[-1]
    assert np.allclose(before, world.box, atol=0.3)


def test_a_missed_bar_is_tried_elsewhere(made, monkeypatch):
    """The fingers close beside the bar twice, as with a photo that is far off: then it aims for the other slot, and later farther out or nearer. It never says done, and lets go of nothing it does not have."""
    world, robot, task = made(swap, box=(*at(360, 30), 40.0), bar="left")
    hand, tried = Keeper(robot, task), []
    monkeypatch.setattr(hand.fetch, "take", lambda way, fits: tried.append((round(polar(way.handle.xy)[0]), way.handle.shift)) or (_ for _ in ()).throw(RuntimeError("missed")))
    view = hand.look()[1]
    for _ in range(4):
        with pytest.raises(RuntimeError):
            hand.fetch.bring(view)
    assert tried[0][0] != tried[1][0] and tried[0] == tried[2][:1] + (0.0,) and tried[2][1] > 0, tried
    assert world.seated_in() == "left"


def test_a_tow_may_start_with_the_arm_almost_straight(made):
    """2026-12-31, simulation: the fingers had closed on the bar 30 cm out with the arm almost straight. From there the first 5 mm inwards turn the elbow by 12.2 degrees; more than 12 counted as the elbow
    bending over to the other side, so there was no way on and the run ended."""
    world, robot, task = made(swap)
    tow, held, q = Keeper(robot, task).fetch, grasp_point(8.0), np.array([-40.1, 55.4, -62.3, 91.3, -90.8])
    start, up = robot.kin.point(q, held), robot.kin.pose(q)[1][:, 2]
    out = start[:2] - at(0.0, 0.0)
    lean, stops = -float(np.degrees(np.arcsin(up[:2] @ out / np.hypot(*out)))), [polar(start), (205.0, 36.0)]
    level = float(start[2] - robot.env.surface.z(*start[:2])) + 2.0
    with pytest.raises(Unreachable):
        tow.line(q, stops, level, lean, held)
    path = np.array([q, *tow.line(q, stops, level, lean, held, 3)])
    assert np.abs(np.diff(path, axis=0)).max() < JUMP and np.hypot(*(robot.kin.point(path[-1], held)[:2] - at(205.0, 36.0))) < 2.0


def test_when_there_is_no_way_on_with_it_in_the_hand_it_looks_again(made, monkeypatch):
    """Taking hold of the bar may turn the box by 45 degrees. If there is then no way to pull it in, let go and take a new photo, instead of ending the run."""
    world, robot, task = made(swap, box=(*at(320, 24), 24.0 + 40.0), bar="left")
    said, tow, tried = [], Tow.tow, []

    def no_way_once(self, way, stops, width):
        if tried:
            return tow(self, way, stops, width)
        tried.append(1)
        self.leave(grasp_point(width), robot.gripper.pct(way.handle.width + 2 * way.handle.room), way.lean)
        raise SkillError("no_way", "no path for bringing it nearer: no posture")
    monkeypatch.setattr(Tow, "tow", no_way_once)
    run = SwapRunner(robot, LocalSwapBrain(), task, None, None, said.append)
    assert run.run(10) == "done" and world.seated_in() == "right" and run.missed == 1, said


def test_the_box_is_found_wherever_it_stands_whole_in_the_picture(made):
    """Near the edge of the picture the outline got stuck a centimetre or two aside; beside the base nothing was looked at."""
    world, robot, task = made(swap)
    geo, rng = Slots.from_task(task), np.random.default_rng(4)
    for x, y, yaw, bar in [(*at(395, 72), 30.0, "left"), (*at(170, -80), -60.0, "right"), *(anywhere.box_anywhere(rng, robot, geo) for _ in range(12))]:
        world.set_box(x, y, yaw, bar)
        view, truth = look_at_box(robot.look(), task), world.box
        assert view is not None and np.hypot(*(view.xy_mm - ideal(world, robot, truth[:2]))) < 1.5 and abs((view.yaw_deg - yaw + 90) % 180 - 90) < 3, (x, y, yaw, view and (view.xy_mm, view.yaw_deg))


def test_a_box_cut_off_by_the_edge_of_the_picture_is_left_alone(made):
    """Its position would be a guess. The arm does not go there; a person is told what to do."""
    world, robot, task = made(swap)
    cut = next(b for b in range(60, 110) if not anywhere.free(robot, at(330, b), 26.0, 41.0))
    robot.start()
    world.set_box(*at(330, cut + 3.0), cut + 3.0, "left")
    said, before = [], robot.arm.state()["ref"]
    assert SwapRunner(robot, LocalSwapBrain(), task, say=said.append).run(2) == "stopped" and robot.arm.state()["ref"] == before
    assert "outside the picture" in said[-1], said


# ---- the post and the rings ----
@pytest.mark.parametrize("places", [
    {"peg": (395, 0), "flat": (215, -25), "tall": (346, 58)},
    {"peg": (343, -7), "flat": (308, 65), "tall": (188, -82)},          # a ring right beside the base (2026-12-31: gripped, but no way back past the base)
    {"peg": (175, 72), "flat": (260, -30), "tall": (390, 20)},
    {"peg": (258, -22), "flat": (286, -46), "tall": (274, -6)},         # the post just within reach for scooping, but not for coming in above it with a ring (2026-12-31)
], ids=["post far out", "ring beside the base", "post beside the base", "post at the edge"])
def test_the_post_and_the_rings_may_stand_anywhere(places):
    done = anywhere.stack_trial(5, 1.0, {n: at(*p) for n, p in places.items()})
    assert done["ok"] and done["moves"] >= 1, done["log"]


def test_the_parts_are_found_wherever_they_stand_whole_in_the_picture(made):
    world, robot, task = made(stack)
    hand, rng = Stacker(robot, task), np.random.default_rng(6)
    for _ in range(8):
        spots = anywhere.parts_anywhere(rng, robot, hand)
        world.lay(**{n: tuple(robot.cam.from_robot(p)) for n, p in spots.items()})
        view = look_at_parts(robot.look(), hand.parts)
        found = {"peg": view.peg, **view.rings}
        assert not view.note and all(np.hypot(*(np.asarray(found[n]) - ideal(world, robot, world.where(n)[:2]))) < 1.5 for n in spots), (view.note, spots, found)


def test_a_finished_stack_far_out_comes_nearer_before_it_is_taken_apart(made):
    """Repeated rounds start with whatever stands there. The upright hand cannot get at a stack 35 cm out."""
    from gso101.cycles import _bare
    world, robot, task = made(stack)
    world.lay(peg=tuple(robot.cam.from_robot(at(350, 30))), flat="peg", tall="peg")
    said = []
    assert world.stacked() == ["flat", "tall"]
    assert _bare(Stacker(robot, task), np.random.default_rng(3), said.append), said
    assert world.stacked() == [] and polar(world.where("peg")[:2])[0] < 270, said


# ---- getting there ----
def test_a_fingertip_a_hair_too_near_the_base_may_leave_but_not_get_nearer(made):
    """2026-12-31, simulation: with a ring beside the base in the hand the fingertip was 0.1 mm nearer to the base than allowed, and it was not even let go away from there."""
    _, robot, task = made(stack)
    hand, tip = Stacker(robot, task), grasp_point(0.0)
    limit = robot.rig["workspace"]["radius_mm"][0] + BESIDE
    path = lambda *radii: densify(np.vstack([hand._reach(at(r, -80.0), robot.travel, tip, turn=0.0) for r in radii]))
    robot.env.check(path(limit - 3.0, limit + 12.0), 0.0, moving=True)
    for bad in ((limit - 3.0, limit - 9.0), (limit - 14.0, limit + 12.0), (limit + 12.0, limit - 3.0)):
        with pytest.raises(SafetyError):
            robot.env.check(path(*bad), 0.0, moving=True)
    with pytest.raises(SafetyError):                    # nothing is planned that starts too near
        robot.env.check(path(limit - 3.0, limit + 12.0), 0.0)


def test_the_elbow_stays_up_all_the_way_in(made):
    """Stretched out nearly straight, every place can be reached with the elbow bent either way. Bent the wrong way it came to the elbow's limit after a few cm, with the bar already in
    the hand (2026-12-31, simulation)."""
    _, robot, _ = made(swap)
    kin, local = robot.kin, grasp_point(8.0)
    wrong = np.array([-59.0, 74.9, -92.0, 87.6, -89.6])
    right = kin._other_elbow(wrong)
    assert np.allclose(kin.point(wrong, local), kin.point(right, local), atol=0.4) and abs(kin.tilt_deg(wrong) - kin.tilt_deg(right)) < 0.1
    for lean, far in ((30.0, 352.0), (45.0, 396.0), (60.0, 420.0)):
        q = robot._solve(at(far, 55.0), 38.0, local, 145.0, seed_deg=(-55.0, 75.0, -90.0, 80.0, -85.0), near=True, lean_deg=lean, max_tilt_deg=3.0)
        for r in np.arange(far, 215.0, -5.0):
            q = robot._solve(at(r, 55.0), 38.0, local, 145.0, seed_deg=q, near=True, lean_deg=lean, max_tilt_deg=3.0)
        assert q[2] > 0


@pytest.mark.parametrize("b", [-82.0, 78.0])
def test_a_swing_from_beside_the_base_goes_round_it(made, b):
    """Turning the wrist on the way, a fingertip came nearer to the base than allowed. Now it goes straight out first. Without the far reach nothing changes."""
    _, robot, task = made(stack)
    hand = Stacker(robot, task)
    robot.start()
    hand.aside()
    local = grasp_point(36.0, 8.0)
    beside = hand._reach(at(188.0, b), robot.travel, local, turn=45.0 if b < 0 else -45.0)
    path = robot._sweep(beside, hand._reach(at(190.0, -7.0), robot.travel, local, turn=0.0), local)
    robot.env.check(densify(np.vstack([beside, *path])), 52.0)
    away = [polar(robot.kin.point(q, local)[:2]) for q in path]
    assert all(r > ROUND_MM - 8 for r, side in away[2:-2] if abs(side) > BESIDE_DEG) and max(r for r, _ in away) < ROUND_MM + 8, away
