import threading
import time

import numpy as np
import pytest

from gso101.config import NOMINAL_CALIBRATION, joint_limits, sim_rig
from gso101.kinematics import Kinematics
from gso101.motion import Executor, MotionFault
from gso101.safety import Envelope, SafetyError, Surface
from sim.world import SimWorld


class Plant:
    """A fake arm with first-order lag and sag under gravity. wall is a stop on one joint."""

    def __init__(self, droop=(0, 2, 4, 0, 0), wall=None):
        self.q, self.goal, self.t = np.array([0, -20, 30, 60, 0, 20.0]), None, 0.0
        self.droop, self.wall, self.goals = np.r_[droop, 0], wall, []

    def read(self):
        return self.q.copy()

    def write(self, goal):
        self.goal = np.array(goal)
        self.goals.append(self.goal.copy())

    def tick(self):
        self.q = self.q + (self.goal + self.droop - self.q) * 0.02 / 0.12
        if self.wall:
            self.q[self.wall[0]] = min(self.q[self.wall[0]], self.wall[1])
        self.t += 0.02

    def now(self):
        return self.t


def make(rig, **kw):
    plant = Plant(**kw)
    return plant, Executor(plant, rig, joint_limits(NOMINAL_CALIBRATION, 0.3))


def test_reaches_target_despite_droop_and_respects_limits(rig):
    plant, arm = make(rig)
    target = np.array([30, 10, -10, 80, 40.0])
    r = arm.follow(target)
    assert r.status == "done" and np.abs(np.array(r.measured_deg[:5]) - target).max() < 0.3
    goals = np.array(plant.goals)
    speed = np.abs(np.diff(goals[:, :5], axis=0)).max() / 0.02
    assert speed < rig["motion"]["max_speed_deg_s"] + rig["motion"]["droop_gain_per_s"] * 4 + 1


def test_first_goal_does_not_jump(rig):
    plant, arm = make(rig, droop=(0, 0, 0, 0, 0))
    arm.follow([1, -20, 30, 60, 0])
    assert np.abs(plant.goals[0] - [0, -20, 30, 60, 0, 20]).max() < 0.2


def test_blocked_joint_faults_and_stops_pushing(rig):
    plant, arm = make(rig, wall=(1, -5.0))
    with pytest.raises(MotionFault):
        arm.follow([0, 40, 30, 60, 0])
    arm.idle(0.2)                                # on the real arm the background thread would go on pulling the goal back
    assert plant.goal[1] < 3                     # it stopped near the obstacle and did not keep pushing towards 40 degrees


def test_gentle_contact_stops_early(rig):
    plant, arm = make(rig, wall=(1, -15.0))
    r = arm.follow([0, 0, 30, 60, 0], 0.25, contact=1.3)
    assert r.status == "contact"
    assert plant.goal[1] - plant.droop[1] < -15 + 4


def test_free_motion_is_not_mistaken_for_contact(rig):
    _, arm = make(rig, droop=(0, 5, 6, 3, 0))
    arm.follow([1, -20, 30, 60, 0])              # move once first to let the sag compensation settle
    for q in ([10, 20, -20, 90, 0], [-20, -30, 40, 50, 30]):
        assert arm.follow(q, 0.6, contact=3.0).status == "done"


def test_relax_clears_push(rig):
    plant, arm = make(rig, droop=(0, 0, 0, 0, 0), wall=(1, -25.0))
    arm.follow([0, -20, 30, 60, 0])
    assert plant.goal[1] > -14                   # pushing against the stop, the compensation built up
    arm.relax()
    arm.idle(1.0)
    assert np.abs(plant.goal[:5] - plant.q[:5]).max() < 0.2


def test_hold_interrupts_from_another_thread(rig):
    class Slow(Plant):
        def tick(self):
            super().tick()
            time.sleep(0.002)
    plant = Slow()
    arm = Executor(plant, rig, joint_limits(NOMINAL_CALIBRATION, 0.3), threaded=True)
    threading.Timer(0.05, arm.hold).start()
    r = arm.follow([90, -20, 30, 60, 0])
    arm.close()
    assert r.status == "held" and abs(plant.q[0]) < 80


def test_serial_failure_is_reported_not_ignored(rig):
    class Broken(Plant):
        def read(self):
            if self.t > 0.2:
                raise OSError("serial port disconnected")
            return super().read()
    arm = Executor(Broken(), rig, joint_limits(NOMINAL_CALIBRATION, 0.3), threaded=True)
    with pytest.raises(MotionFault):
        arm.follow([60, -20, 30, 60, 0])
    with pytest.raises(MotionFault):
        arm.follow([0, -20, 30, 60, 0])
    arm.close()


def test_envelope_rejects_bad_paths(bench, rig):
    _, robot = bench
    env = Envelope(robot.kin, rig, Surface(robot.table.surface))
    good = robot._solve((240, 0), 40, (6, 0, -104.4), 0)
    env.check([good])
    with pytest.raises(SafetyError, match="above the table"):
        env.check([robot._solve((240, 0), -4, (6, 0, -104.4), 0)])
    with pytest.raises(SafetyError, match="too sparse"):
        env.check([good, good + 20])
    with pytest.raises(SafetyError):
        env.check([[0, 120, 0, 0, 0]])
    with pytest.raises(SafetyError):
        env.check([[np.nan] * 5])


def test_stall_stops_only_on_real_resistance(rig):
    """Turning back and forth in the air gives no false alarm; it stops only when pushing on something. Friction reverses on changing direction, which would fool the contact check."""
    world = SimWorld()
    arm = Executor(world, rig, joint_limits(NOMINAL_CALIBRATION, 0.3))
    arm.follow([[0, -30, 60, 60, 0]])
    arm.comply()
    peaks = [arm.follow([[0, -30, 60, 60, r]], 0.06, gentle=True, tol_deg=5.0) for r in (3, -3, 0)]
    assert all(p.status == "done" and p.peak_deg < 1.3 for p in peaks)
    world.model.jnt_range[world.model.joint("wrist_roll").id] = np.radians([-2.0, 2.0])      # as if it hits something at 2 degrees
    world.model.jnt_limited[world.model.joint("wrist_roll").id] = 1
    hit = arm.follow([[0, -30, 60, 60, 8]], 0.06, gentle=True, tol_deg=5.0, stall_deg=1.6)
    assert hit.status == "contact" and hit.measured_deg[4] < 3.5
    world.close()


def test_comply_stops_pushing_sideways(rig):
    world = SimWorld()
    arm = Executor(world, rig, joint_limits(NOMINAL_CALIBRATION, 0.3))
    arm.follow([[20, -30, 60, 60, 30]])
    arm.droop[[0, 4]] = [0.8, -0.7]
    lift = arm.droop[1:4].copy()
    arm.comply()
    assert not arm.droop[[0, 4]].any() and np.allclose(arm.droop[1:4], lift) and np.allclose(arm.ref[:5], arm.measured[:5])
    world.close()


def test_settle_stops_precisely_on_sticky_joints(rig):
    """Real joints at rest stick a degree or two. Short pushes get within 0.2 degrees; slowly building force cannot."""
    from gso101.config import load_yaml
    from sim.slots import SlotWorld
    world = SlotWorld(load_yaml("config/tasks/slot_swap.yaml"), box=(560.0, 150.0, 0.0))
    arm = Executor(world, rig, joint_limits(NOMINAL_CALIBRATION, 0.3))
    middle = np.array([0, -45, 60, 60, 40.0])               # gripper down, some way above the table
    arm.follow([middle])
    rng, left = np.random.default_rng(3), []
    for _ in range(12):
        goal = middle + rng.uniform(-6, 6, 5)
        arm.follow([goal], 0.3, tol_deg=1.0)
        arm.settle(goal)
        left.append(np.abs(goal - arm.measured[:5]).max())
    assert np.median(left) < 0.16 and np.percentile(left, 90) < 0.45, np.round(left, 2)
    world.close()


def test_settle_gives_up_gently_when_blocked(rig):
    """Blocked, it pushes up to the limit and stops, returning stuck: never heavier and heavier, and no force left in the servos."""
    plant = Plant(droop=(0, 0, 0, 0, 0), wall=(1, -18.0))
    arm = Executor(plant, rig, joint_limits(NOMINAL_CALIBRATION, 0.3))
    plant.goals.clear()
    result = arm.settle([0, -10, 30, 60, 0], most_deg=3.0)
    pushed = np.array(plant.goals)[:, 1]
    assert result.status == "stuck" and pushed.max() <= -10 + 3.0 + 1e-6
    arm.tick()
    assert abs(plant.goals[-1][1] + 18) < 0.3


def test_settle_walks_to_a_goal_that_is_not_near(rig):
    """2026-12-31, real arm: the move before had stopped half way, settle gave the servos the remaining 25 degrees at once, and the stretched arm lashed out 16 cm in 0.3 s."""
    plant, arm = make(rig, droop=(0, 0, 0, 0, 0))
    arm.follow([[5, -20, 30, 60, 0]])
    plant.goals.clear()
    assert arm.settle([30, -10, 30, 60, 0], 0.3).status == "done"
    goals = np.array(plant.goals)[:, :5]
    assert np.abs(np.diff(goals, axis=0)).max() < 2.6 and np.abs(plant.q[:5] - [30, -10, 30, 60, 0]).max() < 0.4
    assert np.percentile(np.abs(np.diff(goals, axis=0)).max(1), 90) < 0.31                      # 15 degrees per second


def test_no_move_can_make_the_goal_jump(rig):
    from gso101.motion import _Settle
    plant, arm = make(rig, droop=(0, 0, 0, 0, 0))
    arm.follow([[0, -20, 30, 60, 0]])
    plant.goals.clear()
    broken = _Settle(np.array([30.0, -20, 30, 60, 0]), 0.3, 3.0, 5.0, arm.dt)
    broken.target = lambda ref: np.r_[30.0, ref[1:]]                                           # a move that asks for everything at once
    arm._run(broken)
    assert np.abs(np.diff(np.array(plant.goals)[:, 0])).max() < 60 * arm.dt + 5.1              # the last clamp: 60 degrees per second, and the short pushes of settle


def slot_world(**kw):
    from gso101.config import load_yaml
    from sim.slots import SlotWorld
    return SlotWorld(load_yaml("config/tasks/slot_swap.yaml"), box=(560.0, 150.0, 0.0), **kw)


@pytest.mark.parametrize("friction", [0.7, 1.0, 1.3])
def test_glide_is_smooth_on_joints_as_sticky_as_the_real_ones(rig, friction):
    """On the real arm on 2026-12-24, moving by little pushes made the hand and the box shake all the time. Smooth motion must not pause, go back and forth, or stray far from the path."""
    world = slot_world(friction_scale=friction, seed=2)
    arm = Executor(world, rig, joint_limits(NOMINAL_CALIBRATION, 0.3))
    middle = np.array([0, -45, 60, 60, 40.0])
    arm.follow([middle])
    names, seen, tick = [world.model.joint(n).qposadr[0] for n in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")], [], world.tick
    world.tick = lambda: (tick(), seen.append(np.degrees(world.data.qpos[names])))
    rng, back, off = np.random.default_rng(5), [], []
    for _ in range(8):
        start, goal = arm.ref[:5].copy(), middle + rng.uniform(-7, 7, 5)
        seen.clear()
        assert arm.glide([goal]).status == "done"
        way, q = goal - start, np.array(seen)
        steps = np.diff(q, axis=0) * np.sign(way)
        back.append(-steps[steps < 0].sum() / np.abs(way).sum())                         # share spent going backwards
        share = np.clip((q - seen[0]) @ way / (way @ way), 0, 1)
        off.append(np.abs(q - seen[0] - share[:, None] * way).max())                    # farthest off the straight line, degrees
    assert np.median(back) < 0.05 and max(back) < 0.15, np.round(back, 2)
    assert np.median(off) < 1.3 and max(off) < 2.5, np.round(off, 2)
    world.close()


def test_glide_stops_softly_when_blocked(rig):
    """Blocked, the push is capped and released after stopping, never pressing heavier."""
    plant = Plant(droop=(0, 0, 0, 0, 0), wall=(1, -18.0))
    arm = Executor(plant, rig, joint_limits(NOMINAL_CALIBRATION, 0.3))
    plant.goals.clear()
    result = arm.glide([[0, 0, 30, 60, 0]], firm=1.6)
    pushed = np.array(plant.goals)[:, 1]
    assert result.status == "stuck" and pushed.max() < -18 + 1.6 * rig["motion"]["friction_deg"][1] + 2.0       # 1.6 times the friction, plus the lag while waiting for it
    arm.idle(0.5)
    assert plant.goals[-1][1] < -17


@pytest.mark.parametrize("friction, limit", [(0.7, 1.0), (1.0, 1.0), (1.4, 2.5)])
def test_glide_stops_at_the_first_touch(rig, friction, limit):
    """Lowering something, stop on contact and stop pushing. Constant lag while moving smoothly is not contact. With very stiff joints stutter and contact look alike, so the threshold is loosened."""
    world = slot_world(friction_scale=friction, seed=4)
    arm, kin = Executor(world, rig, joint_limits(NOMINAL_CALIBRATION, 0.3)), Kinematics(joint_limits(NOMINAL_CALIBRATION, 3.0))
    tip = lambda q: float(kin.tip(q)[2]) - world.table_z                          # fingertip height above the table
    arm.follow([[0, -10, 20, 80, 0]])
    arm.grip(3.0)
    for goal, touches in ((25.0, False), (-12.0, True)):
        path, q = [], arm.ref[:5].copy()
        for h in np.linspace(tip(q), goal, 12)[1:]:
            q = kin.solve([210, 0, h + world.table_z], (-8.9, 0, -104.4), 0.0, seed_deg=q, near=True, max_tilt_deg=25)
            path.append(q)
        rise = [tip(q + d) - tip(q - d) for d in np.eye(5) / 2]
        result = arm.glide(path, 0.3, press=(rise, limit))
        assert (result.status != "done") == touches, (result.status, tip(arm.measured[:5]))
        assert abs(tip(arm.measured[:5]) - (0 if touches else goal)) < 3.0
    pushed = np.abs(arm.goal[:5] - arm.measured[:5] - arm.weight(arm.ref)).max()
    assert pushed < 2.5                                         # once stopped, only the force holding up the arm itself remains
    world.close()


def test_the_log_tells_what_was_asked_and_what_came_of_it(rig):
    plant, arm = make(rig)
    arm.follow([[10, -20, 30, 60, 0]])
    log = arm.log(0.0)
    assert log.shape[1] == 25 and np.allclose(np.diff(log[:, 0]), arm.dt, atol=1e-6)
    assert np.allclose(log[-1, 1:6], [10, -20, 30, 60, 0]) and np.allclose(log[-1, 7:12], plant.q[:5], atol=0.3) and (log[:, 24] == 1).sum() > 10
    assert len(arm.log(log[-10, 0])) == 10


def test_trail_remembers_the_way(rig):
    plant, arm = make(rig, droop=(0, 0, 0, 0, 0))
    arm.follow([5, -20, 30, 60, 0])
    since = arm.now()
    arm.follow([25, -20, 30, 60, 0])
    way = arm.trail(since)
    assert way.shape[1] == 6 and abs(len(way) - (arm.now() - since) / 0.02) <= 1
    assert way[0, 1] < 6 and abs(way[-1, 1] - 25) < 0.3 and (np.diff(way[:, 0]) > 0).all()
    assert arm.trail(arm.now() + 1).shape == (0, 6)


def test_the_simulated_gripper_tires_and_recovers_like_the_real_one():
    """Full force until it has pushed at its limit for 1.7 s, then a quarter; the goal a hair back towards open gives it back."""
    world = SimWorld(cube=(560, -250, 0), grip_torque=0.35, tires_after=1.7)
    most, rest = lambda: round(float(world.model.actuator("gripper").forcerange[1]), 2), world.read()[:5]

    def push(pct, seconds):
        for _ in range(int(seconds * 50)):
            world.write([*rest, pct])
            world.tick()

    held = world.model.joint("gripper").dofadr[0]
    world.data.qfrc_applied[held] = 2.0                 # something between the fingers that will not give way
    push(0.0, 1.0)
    assert most() == 1.5
    push(0.0, 1.5)
    assert most() == 0.35
    push(0.5, 0.1)
    assert most() == 1.5
    push(0.5, 2.5)
    assert most() == 0.35
    world.data.qfrc_applied[held] = 0.0
    push(30.0, 4.0)
    assert most() == 1.5, "standing open is no effort"
    world.close()


def test_grips_again_with_full_force_while_moving(monkeypatch):
    """The gripper servo eases off after holding a while: half way through a move its goal backs a hair towards open and pushes again at once, while the arm keeps moving. Not done with nothing held or when the simulated gripper does not tire."""
    rig = sim_rig()
    for tires, holding in ((True, True), (True, False), (False, True)):
        world = SimWorld(cube=(560, -250, 0))
        monkeypatch.setattr(world, "tires", tires, raising=False)
        arm = Executor(world, rig, joint_limits(NOMINAL_CALIBRATION, 0.3))
        arm.follow([[0, -40, 60, 50, 0]])
        if holding:                                                 # pretend something is between the fingers: they cannot close past 22%
            monkeypatch.setattr(world, "read", lambda old=world.read: np.r_[old()[:5], max(old()[5], 22.0)])
        arm.grip(0.0)
        tight, seen, write = arm.state()["ref"][5], [], world.write
        monkeypatch.setattr(world, "write", lambda goal: (seen.append(goal[5]), write(goal)))
        assert arm.glide([[20, -30, 60, 50, 0]], 0.5, 3.5, tight=(0.5,)).status == "done"
        eased = [round(v, 1) for v in seen if v > tight + 3]
        assert (0 < len(eased) <= 6 and max(eased) <= 22.6 if tires and holding else not eased) and abs(arm.state()["ref"][5] - tight) < 1e-6, (tires, holding, tight, eased)
        world.close()
