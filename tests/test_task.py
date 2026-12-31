import json

import numpy as np
import pytest

from gso101 import arm_cal
from gso101.brain import BrainError, Decision, LocalBrain, pixel_to_point
from gso101.config import NOMINAL_CALIBRATION, ROOT, joint_limits
from gso101.kinematics import Kinematics
from gso101.motion import Executor
from gso101.skills import Robot, SkillError
from gso101.table import Table
from gso101.task import Runner
from sim.rehearse import ZERO_ERROR, build
from sim.world import SimWorld

QUIET = dict(say=lambda *_: None)


class Script:
    name = "script"

    def __init__(self, *steps):
        self.steps = list(steps)

    def decide(self, *_):
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def act(action, target="", point=()):
    return Decision(seen="", action=action, target=target, point=list(point), reason="test")


def at(robot, x, y):
    return pixel_to_point(robot.cam.project([[*robot.cam.from_robot((x, y)), 10]])[0], (1280, 720))


@pytest.mark.parametrize("cube, plate", [((250, 80, 20), (235, -100)), ((300, -40, -30), (230, 105)), ((190, 110, 40), (270, -60)), ((285, 60, 5), (210, -120))])
def test_cube_ends_up_on_the_plate(bench, task, tmp_path, cube, plate):
    world, robot = bench
    world.set_cube(*cube)
    world.set_plate(*plate)
    assert Runner(robot, LocalBrain(), task, tmp_path, **QUIET).run() == "done"
    x, y, z, _ = world.body_xy_yaw()
    assert np.hypot(x - plate[0], y - plate[1]) < 8 and z < 6
    logs = [json.loads(p.read_text()) for p in sorted(tmp_path.glob("*.json"))]
    assert [e["action"] for e in logs] == ["pick", "place", "done"] and len(list(tmp_path.glob("*.jpg"))) == 3


@pytest.mark.parametrize("colour", [(0.95, 0.95, 0.94), (0.15, 0.35, 0.85), (0.08, 0.08, 0.08), (0.95, 0.8, 0.15)], ids=["white", "blue", "black", "yellow"])
def test_the_colour_of_the_cube_does_not_matter(bench, task, colour):
    """Same settings, without telling the program the colour. A white cube into a white plate is hardest: one photo cannot tell them apart, so the photos before and after letting go are compared."""
    world, robot = bench
    world.model.geom("cube").rgba[:3] = colour
    said = []
    assert Runner(robot, LocalBrain(), task, say=said.append).run() == "done", said[-2:]
    x, y, *_ = world.body_xy_yaw()
    assert np.hypot(x - 235, y + 100) < 8


def test_a_cube_that_never_reached_the_plate_is_not_called_done(bench, task):
    """After letting go the cube is not in the plate (dropped on the way, or taken away): finishing the motion must not count as done."""
    world, robot = bench
    world.model.geom("cube").rgba[:3] = (0.95, 0.95, 0.94)
    place = robot.place

    def lost(*a, **k):
        out = place(*a, **k)
        world.set_cube(560, 250, 0)
        return out
    robot.place = lost
    assert Runner(robot, LocalBrain(), task, **QUIET).run() == "stopped"


def test_arm_does_not_drop_when_it_lets_go(bench, task):
    """The arm must not drop on release: the compensation used to keep pushing while at the table, and on release the fingertips slammed down nearly 10 mm."""
    world, robot = bench
    spec = task["objects"]["cube"]
    robot.pick("cube", spec, robot.look().find("cube", spec))

    def tip():
        b = world.data.body("gripper")
        return (b.xpos + b.xmat.reshape(3, 3) @ [-0.0089, 0, -0.103])[2] * 1000 - world.table_z

    low, grip, heights = robot._lower, robot.arm.grip, []

    def lower(*a):
        out = low(*a)
        heights.append(tip())
        return out

    def opened(*a):
        out = grip(*a)
        heights.append(tip())
        return out

    robot._lower, robot.arm.grip = lower, opened
    robot.place(np.array([285.0, 40.0]))
    assert abs(heights[1] - heights[0]) < 2.5, heights
    assert world.body_xy_yaw()[2] < 1


@pytest.mark.parametrize("seed, stickier", [(1, 1.0), (2, 1.3), (3, 0.7)])
def test_hand_goes_straight_down_and_up_without_stopping(rig, task, seed, stickier):
    """On the real arm on 2026-12-24 the hand stopped for two seconds half way down, then drifted 5.6 mm forward, and on lifting after release swept 9 mm back, knocking the cube askew."""
    world = SimWorld(cube=(262, 63, 0), plate=(290, -100), offset_deg=ZERO_ERROR, friction_scale=stickier, seed=seed)
    robot = Robot(Executor(world, rig, joint_limits(NOMINAL_CALIBRATION, 0.3)), rig, joint_limits(NOMINAL_CALIBRATION, 3.0), Table.load(ROOT / "tests/data/sim_table.json"))
    seen, tick, glide, moves = [], world.tick, robot._glide, []

    def where():
        b = world.data.body("gripper")
        return (b.xpos + b.xmat.reshape(3, 3) @ [0.0051, 0, -0.1044]) * 1000

    def recorded(*a):
        start = len(seen)
        out = glide(*a)
        moves.append(np.array(seen[start:]))
        return out
    world.tick, robot._glide = lambda: (tick(), seen.append(where())), recorded
    assert Runner(robot, LocalBrain(), task, **QUIET).run() == "done"
    assert len(moves) == 4                                   # pick: down, up; place: down, up
    for way in moves:
        low = way[way[:, 2] - world.table_z < 45]            # below this fingertip height a little drift can hit something
        assert np.ptp(low[:, :2], axis=0).max() < 8          # used to be about 12 mm
        speed = np.linalg.norm(np.diff(way, axis=0), axis=1) / 0.02
        moving = np.flatnonzero(speed > 8)
        assert np.median(speed[moving[0]:moving[-1]]) > 12 and longest(speed[moving[0]:moving[-1]] < 4) * 0.02 < 0.3
    x, y, *_ = world.body_xy_yaw()
    assert np.hypot(x - 290, y + 100) < 8
    world.close()


def longest(flags) -> int:
    """Length of the longest run of true values."""
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def test_something_in_the_way_when_placing_keeps_the_cube(bench, task):
    """The plate is much higher than expected (something under it): stop on contact, keep holding, and back up with the cube."""
    world, robot = bench
    spec = task["objects"]["cube"]
    robot.pick("cube", spec, robot.look().find("cube", spec))
    world.model.body("plate").pos[2] += 0.03
    with pytest.raises(SkillError, match="did not let go"):
        robot.place(np.array([235.0, -100.0]), 2.0, top_mm=14.0)
    assert robot.holding and world.body_xy_yaw()[2] > 35


def test_pointing_at_nothing_does_not_move_the_arm(bench, task):
    world, robot = bench
    before = robot.arm.now()
    run = Runner(robot, Script(act("pick", "cube", at(robot, 260, -20))), task, **QUIET)
    assert run.step() == "continue" and not run.history[0]["ok"] and robot.at_rest()
    assert robot.arm.now() - before < 1.0


def test_operator_can_refuse_a_step(bench, task):
    _, robot = bench
    run = Runner(robot, Script(act("pick", "cube", at(robot, 250, 80))), task, confirm=lambda text: False, **QUIET)
    assert run.step() == "stopped" and robot.at_rest()


def test_false_claim_of_success_is_caught(bench, task):
    _, robot = bench
    run = Runner(robot, Script(act("done"), act("done")), task, **QUIET)
    assert run.run() == "stopped" and all(not h["ok"] for h in run.history)


def test_object_out_of_reach_is_refused(bench, task):
    world, robot = bench
    world.set_cube(340, 150, 0)
    run = Runner(robot, Script(act("pick", "cube", at(robot, 340, 150))), task, **QUIET)
    run.step()
    assert "outside the workspace" in run.history[0]["result"] and robot.at_rest()


def test_drop_during_transport_is_noticed(bench, task):
    world, robot = bench
    run = Runner(robot, Script(act("pick", "cube", at(robot, 250, 80)), act("place", "plate", at(robot, 235, -100))), task, **QUIET)
    run.step()
    assert robot.holding
    world.set_cube(300, 150, 0)
    run.step()
    assert "fell" in run.history[1]["result"] and not robot.holding


def test_no_answer_from_the_model_stops_safely(bench, task):
    _, robot = bench
    assert Runner(robot, Script(BrainError("the network is down")), task, **QUIET).run() == "stopped" and robot.at_rest()


def fresh(rig, bench_robot, start, **kw):
    """The state right after power-on, arm not yet calibrated."""
    world = SimWorld(offset_deg=ZERO_ERROR, start_deg=start, start_pct=26, cube=(560, -250, 0), plate=(560, 250), joint_friction=0.05, **kw)
    limits = joint_limits(NOMINAL_CALIBRATION, 3.0)
    arm = Executor(world, rig, joint_limits(NOMINAL_CALIBRATION, 0.3))
    return world, Robot(arm, rig, limits, Table(bench_robot.cam)), limits


@pytest.mark.parametrize("start", [(3.1, -104.4, 93.3, 64.2, -0.2), (12.7, -104.6, 94.4, 75.4, 9.4)])
def test_starts_from_a_hand_folded_pose(bench, rig, start):
    """Both starting poses come from real-arm records. The uncalibrated model believes the fingertips touch or are below the table."""
    world, robot, limits = fresh(rig, bench[1], start)
    robot.start()
    assert robot.at_rest()
    assert len(arm_cal.collect_touches(robot, limits, plan=arm_cal.TOUCHES[:6], say=lambda *_: None)) == 6
    world.close()


def test_refuses_to_start_from_an_unknown_pose(bench, rig):
    world, robot, _ = fresh(rig, bench[1], (0, -30, 30, 40, 0))
    with pytest.raises(SkillError, match="fold it by hand"):
        robot.start()
    world.close()


@pytest.mark.parametrize("seed, zero", [(0, ZERO_ERROR), (1, (-0.8, 1.5, 2.0, -1.0, -2.0)), (2, (1.5, -2.5, -5.0, -4.0, 3.0))])
def test_full_calibration_recovers_the_arm_error(seed, zero):
    """A full calibration run (about 20 s): placement error under 3 mm and the gripper vertical."""
    world, robot, rig, _ = build(seed=seed, zero=zero)
    c = robot.table.report["correction"]
    assert c["after_mean_mm"] < 1.5 and c["after_max_mm"] < 3.5
    truth = Kinematics(robot.kin.limits, zero_deg=zero)
    for x, y in ((190, 90), (250, -40), (290, 20)):
        assert truth.tilt_deg(robot.kin.solve((x, y, 40), (5.1, 0, -104.4), 0)) < 1.2
    world.close()


def test_unreachable_spot_is_skipped_and_the_cube_is_put_down(bench, task):
    """On the real arm on 2026-12-24 the farthest point was out of reach and the program stopped still holding the cube. It must skip it, carry on, put the cube down at the end and keep the data measured so far."""
    world, robot = bench
    world.set_plate(560, -250)                       # the plate must not cover a placement point
    said, kept = [], []
    plan = [(185, -34, 0), (400, 0, 0), (185, 34, 0), (215, 0, 20), (235, 30, 20), (235, -30, -20), (240, 0, 0), (400, 0, 0)]
    out = arm_cal.collect_places(robot, "cube", task["objects"]["cube"], plan, said.append, kept)
    assert out is kept and len(kept) == 6 and sum("skipping" in s for s in said) == 2
    assert not robot.holding and world.body_xy_yaw()[2] < 2


def _reaching_far(monkeypatch, robot):
    monkeypatch.setitem(robot.rig["workspace"], "far_mm", 420.0)
    monkeypatch.setattr(robot.env, "far", 420.0)


@pytest.mark.parametrize("cube, plate", [((380, 40, 20), (220, -110)), ((230, 90, 10), (370, -40)), ((300, 210, 0), (320, -190))], ids=["cube far", "plate far", "both far"])
def test_leaning_the_hand_reaches_farther(bench, task, monkeypatch, cube, plate):
    """Upright, the hand stops about 28 cm from the arm (the authors' arm reaches 43). With workspace.far_mm set it leans out, takes the thing level and puts it down level."""
    world, robot = bench
    _reaching_far(monkeypatch, robot)
    world.set_cube(*cube)
    world.set_plate(*plate)
    said = []
    assert Runner(robot, LocalBrain(), task, say=said.append).run() == "done", said[-3:]
    x, y, z, _ = world.body_xy_yaw()
    assert np.hypot(x - plate[0], y - plate[1]) < 12 and z < 6


def test_without_far_reach_a_far_cube_is_left_alone(bench, task):
    world, robot = bench
    world.set_cube(380, 40, 20)
    world.set_plate(220, -110)
    said = []
    assert Runner(robot, LocalBrain(), task, say=said.append).run() == "stopped"
    x, y, *_ = world.body_xy_yaw()
    assert np.hypot(x - 380, y - 40) < 1 and any("outside the workspace" in line for line in said), said[-3:]


def _spot(r, bearing):
    """Table position r mm from the base's turning axis, bearing degrees to the left."""
    return float(38.8353 + r * np.cos(np.radians(bearing))), float(r * np.sin(np.radians(bearing)))


def _done_into_the_plate(bench, task, monkeypatch, cube, plate, yaw, within=35):
    world, robot = bench
    _reaching_far(monkeypatch, robot)
    world.set_cube(*cube, yaw)
    world.set_plate(*plate)
    said = []
    assert Runner(robot, LocalBrain(), task, say=said.append).run() == "done", said[-3:]
    x, y, z, _ = world.body_xy_yaw()
    assert np.hypot(x - plate[0], y - plate[1]) < within and z < 40        # within the plate's flat bottom


@pytest.mark.parametrize("cube, plate, yaw", [((395, 5), (152, -56), 37), ((384, 24), (190, -35), -30), ((380, -20), (321, 42), 10)], ids=["beside the arm", "near", "half way"])
def test_a_far_cube_lands_in_the_middle_of_a_nearer_plate(bench, task, monkeypatch, cube, plate, yaw):
    """Far out the hand leans a lot, near the arm hardly: the cube is let go tilted and settles flat in the plate. Pressed down as if it were level it was stood on its edge, fell to either
    side and lay up to 35 mm off the middle; lifted away by the shoulder alone near the arm, the finger took it along."""
    _done_into_the_plate(bench, task, monkeypatch, _spot(*cube), _spot(*plate), yaw, within=12)


def test_the_shoulder_alone_lifts_the_leaning_hand_only_far_out(bench, task, monkeypatch):
    """Near the arm that would carry the fingers 3 cm along the desk."""
    from gso101.kinematics import grasp_point
    _, robot = bench
    _reaching_far(monkeypatch, robot)
    local = grasp_point(29)
    for r, steps in ((170, True), (200, True), (300, False), (370, False)):
        lean = 30.0 if r < 340 else 45.0
        hover, down, *_ = robot._posture(np.array(_spot(r, 10)), 8.0, local, [], lean, 29.0)
        assert (len(down) > 1) == steps, r
        along = np.hypot(*(robot.kin.point(hover, local) - robot.kin.point(down[-1], local))[:2])
        assert along < (3 if steps else 22) and len(robot._up(down[-1], _spot(r, 10), local, 29.0, lean)) == len(down)


def test_far_out_a_turned_cube_is_taken_near_one_of_its_faces(bench, monkeypatch):
    """The slanting fingertips were taken to be lower than they are, so far out only straight across counted as possible, and a cube turned 45 degrees was held by its corners."""
    from gso101.kinematics import grasp_point
    _, robot = bench
    _reaching_far(monkeypatch, robot)
    for r, b, turned in ((330, 40, -40), (360, 0, 45), (385, -51, 36), (398, 60, -45), (398, 0, 20)):
        face = b + 90.0 + turned
        for lean in (30.0, 45.0, 60.0):
            found = robot._posture(np.array(_spot(r, b)), 9.0, grasp_point(29, 8.0), [face, face + 90], lean, 45.0, False, 29.0, around=True)
            if found:
                break
        hover, down, height, skew, more = found
        assert abs((skew - turned + 45) % 90 - 45) <= 20.5, (r, b, turned, skew)
        assert robot.env.heights(down[-1], 45.0 + 2 * more)[1] > 3.8 and abs(more - 7.0 * np.sin(np.radians(abs(skew)))) < 0.1


def test_a_box_is_put_down_at_nearly_the_lean_it_was_taken_with(bench, monkeypatch):
    _, robot = bench
    _reaching_far(monkeypatch, robot)
    assert robot._lean_order(45.0, drop=True)[:3] == [30.0, 45.0, 60.0] and robot._lean_order(0.0, drop=True)[:2] == [0.0, 15.0]
    assert set(robot._lean_order(45.0, drop=True)) == set(robot._leans()) and robot._lean_order(45.0, drop=False) == [15.0, 30.0, 45.0, 60.0, 70.0]


@pytest.mark.parametrize("off", [-40, 0, 25, 44], ids=lambda v: f"{v} degrees off straight")
def test_a_far_cube_is_taken_however_it_is_turned(bench, task, monkeypatch, off):
    """Far out the wrist cannot turn to every face of the cube: the fingers come in as close to one as they can and square it."""
    _done_into_the_plate(bench, task, monkeypatch, _spot(385, 51), _spot(230, -50), (51 + 90 + off) % 90)


def test_a_cube_the_folded_arm_hides_is_found_by_moving_aside(bench, task, monkeypatch):
    _done_into_the_plate(bench, task, monkeypatch, _spot(185, 1), _spot(331, -25), 69)


def test_a_plate_cut_off_by_the_edge_of_the_picture_still_takes_the_cube(bench, task, monkeypatch):
    _done_into_the_plate(bench, task, monkeypatch, _spot(239, 6), _spot(195, 69), 22)


def test_far_to_one_side_the_hand_gets_away_again_after_letting_go(bench, task, monkeypatch):
    """Straight up from where it let go cannot always be planned out there: it goes back the way it came down."""
    _done_into_the_plate(bench, task, monkeypatch, _spot(326, 30), _spot(295, 66), 30)


@pytest.mark.parametrize("x, y, yaw", [(58.0, -151.7, 13.4), (103.5, -138.7, -59.0), (96.5, 142.8, -16.0)])
def test_a_cube_right_beside_the_base_is_taken_the_way_that_keeps_clear_of_it(bench, task, monkeypatch, x, y, yaw):
    """At 15 cm and up to 83 degrees to the side, closing towards the base brings one finger too near to it. That posture was chosen all the same, then refused, twice, and the run ended (2026-12-31,
    simulation). The other way round it works."""
    world, robot = bench
    monkeypatch.setitem(robot.rig["workspace"], "far_mm", 420.0)
    monkeypatch.setattr(robot.env, "far", 420.0)
    world.set_plate(300.0, 170.0 * np.sign(y))
    world.set_cube(x, y, yaw)
    spec = task["objects"]["cube"]
    robot.pick("cube", spec, robot.look().find("cube", spec) or robot.look_aside(-np.sign(y)).find("cube", spec))
    assert robot.holding and world.body_xy_yaw("cube")[2] > 40


def test_a_photo_waits_for_the_overhead_camera_to_come_back(bench, task, monkeypatch):
    """A USB link that breaks for a few seconds must not end the run; one that stays broken is an error that says so."""
    world, robot = bench
    frame, start, gone = robot.arm.frame, world.now(), 4.0

    def away(name="top"):
        if world.now() - start < gone:
            raise RuntimeError("camera /dev/top stopped: 12 reads in a row failed")
        return frame(name)
    monkeypatch.setattr(robot.arm, "frame", away)
    assert robot.look().find("cube", task["objects"]["cube"]) is not None and world.now() - start >= gone
    gone = 1e9
    with pytest.raises(SkillError, match="12 reads in a row failed"):
        robot.look()
