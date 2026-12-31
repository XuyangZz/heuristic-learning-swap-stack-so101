import json
import threading
import time

import numpy as np
import pytest

from gso101.config import NOMINAL_CALIBRATION, JOINTS, MissingSetting
from gso101.real import BAD, GRIPPER_SETTINGS, SERVO_SETTINGS, HardwareProblem, RealBackend, check_ports


class FakeBus:
    """A fake servo bus recording the order of all reads and writes."""

    def __init__(self, calibration=NOMINAL_CALIBRATION, temperature=35, settings=None):
        self.motors = {n: i for i, n in enumerate(JOINTS, 1)}
        self.cal, self.temperature, self.settings = calibration, temperature, settings or {}
        self.log, self.raw = [], {n: 2000 + 10 * i for n, i in self.motors.items()}
        self.goals, self.stale = {}, None

    def read(self, register, name, retries=2):
        c = self.cal[name]
        known = {"Homing_Offset": c["homing_offset"], "Min_Position_Limit": c["range_min"], "Max_Position_Limit": c["range_max"], **SERVO_SETTINGS, **GRIPPER_SETTINGS}
        return self.settings.get((name, register), known[register])

    def write(self, register, name, value, retries=2):
        self.log.append(("write", register, name, value))

    def read_all(self, register, retries=2):
        if register == "Goal_Position":
            return dict(self.stale or self.goals)       # stale: the goal just sent never arrived
        return {n: self.temperature if register == "Present_Temperature" else 120 for n in JOINTS}

    def positions(self, retries=2):
        return {n: 0.0 for n in JOINTS}

    def raw_positions(self, retries=2):
        return dict(self.raw)

    def set_goals(self, values):
        self.log.append(("goals", dict(values)))

    def set_raw_goals(self, values):
        self.log.append(("raw_goals", dict(values)))
        self.goals = dict(values)

    def set_torque(self, on, retries=5):
        self.log.append(("torque", on))

    def disconnect(self, disable_torque=False):
        self.log.append(("disconnect", disable_torque))


@pytest.fixture
def real_rig(rig, tmp_path):
    p = tmp_path / "my_follower.json"
    p.write_text(json.dumps(NOMINAL_CALIBRATION))
    return {**rig, "follower": {"calibration": str(p)}}      # the shared settings name no arm: that is each user's rig.local.yaml


def test_goal_is_set_to_present_position_before_torque(real_rig):
    bus = FakeBus()
    RealBackend(real_rig, allow_motion=True, bus=bus)
    kinds = [e[0] for e in bus.log]
    assert bus.log[0] == ("raw_goals", bus.raw)
    assert kinds.index("raw_goals") < kinds.index("torque") and bus.log[-1] == ("torque", True)


@pytest.mark.parametrize("turn", [4096, -4096])
def test_a_joint_that_reads_a_turn_off_is_not_powered(real_rig, turn):
    bus = FakeBus()
    bus.raw["elbow_flex"] += turn
    with pytest.raises(HardwareProblem, match="elbow_flex reads"):
        RealBackend(real_rig, allow_motion=True, bus=bus)
    assert bus.log == [("disconnect", False)]           # nothing written, torque untouched


def test_torque_stays_off_if_the_starting_goal_did_not_arrive(real_rig):
    bus = FakeBus()
    bus.stale = {n: v + 400 for n, v in bus.raw.items()}      # the servos still hold the goals of last time
    with pytest.raises(HardwareProblem, match="starting goal"):
        RealBackend(real_rig, allow_motion=True, bus=bus)
    assert ("torque", True) not in bus.log


def test_read_only_mode_never_writes(real_rig):
    bus = FakeBus()
    b = RealBackend(real_rig, allow_motion=False, bus=bus)
    b.write(np.zeros(6))
    b.read()
    b.close()
    assert bus.log == [("disconnect", False)]


@pytest.mark.parametrize("kw, why", [
    (dict(calibration={**NOMINAL_CALIBRATION, "elbow_flex": {**NOMINAL_CALIBRATION["elbow_flex"], "homing_offset": -1409, "range_min": 638, "range_max": 4110}}), "calibration file does not match"),
    (dict(temperature=66), "too hot"), (dict(settings={("shoulder_lift", "P_Coefficient"): 32}), "P_Coefficient")])
def test_refuses_to_power_on_when_something_is_off(real_rig, kw, why):
    bus = FakeBus(**kw)
    with pytest.raises(HardwareProblem, match=why):
        RealBackend(real_rig, allow_motion=True, bus=bus)
    assert bus.log == [("disconnect", False)]           # nothing written, torque untouched


def test_a_few_bad_packets_do_not_stop_the_arm(real_rig, monkeypatch):
    """Occasional bad packets on the serial port must be ridden out; only continuous ones count as disconnected."""
    bus, bad = FakeBus(), [0]
    good = bus.positions

    def noisy(*a, **kw):
        if bad[0]:
            bad[0] -= 1
            raise RuntimeError("motor 1: Parsing error")
        return good(*a, **kw)

    b = RealBackend(real_rig, allow_motion=True, bus=bus)
    monkeypatch.setattr(bus, "positions", noisy)
    bad[0] = BAD - 1
    assert b.read().shape == (6,) and not bad[0]
    bad[0] = 99
    with pytest.raises(RuntimeError, match="Parsing"):
        b.read()
    assert bad[0] == 99 - BAD


def test_unstable_device_names_are_refused(rig):
    with pytest.raises(HardwareProblem, match="by-id"):
        check_ports({**rig, "follower": {"port": "/dev/ttyACM0"}})


def test_a_missing_setting_says_where_to_put_it(rig):
    with pytest.raises(MissingSetting, match="rig.local.yaml"):
        check_ports(rig)
    with pytest.raises(MissingSetting, match="follower.calibration"):
        RealBackend(rig, bus=FakeBus())


def test_a_camera_being_opened_again_does_not_hold_up_the_other(real_rig, monkeypatch):
    """2026-12-31: the wrist camera dropped out six times. Opening it again takes seconds; meanwhile the overhead photo is what the arm goes by. And as long as it stays away, those who ask for
    its picture ten times a second must not wait each time."""
    import gso101.real as real

    class Cam:
        def latest(self):
            return np.zeros((4, 4, 3), np.uint8), 1.0

        def close(self):
            pass

    asked = []

    def slow(rig, name):
        if name == "wrist":
            asked.append(time.monotonic())
            time.sleep(0.6)
            raise real.HardwareProblem("wrist camera: not found")
        return Cam()
    monkeypatch.setattr(real, "open_camera", slow)
    backend = RealBackend(real_rig, bus=FakeBus())
    backend.frame("top")
    said = []

    def ask():
        for _ in range(5):
            try:
                backend.frame("wrist")
            except real.HardwareProblem as exc:
                said.append(str(exc))
    begin, other = time.monotonic(), threading.Thread(target=ask)
    other.start()
    time.sleep(0.1)
    for _ in range(20):
        backend.frame("top")
    assert time.monotonic() - begin < 0.4 and not said                 # the wrist camera is still being opened
    other.join(5)
    assert said == ["wrist camera: not found"] * 5 and len(asked) == 1 and time.monotonic() - begin < 1.2
    monkeypatch.setattr(real, "REOPEN_S", 0.0)                         # a few seconds later it is tried again, and there it is
    monkeypatch.setattr(real, "open_camera", lambda rig, name: Cam())
    assert backend.frame("wrist")[1] == 1.0


def test_a_lost_camera_is_opened_again(real_rig, monkeypatch):
    """A loose USB plug: the camera drops and comes back: close and reopen it and carry on. If it never opens, report the error rather than trying forever."""
    import gso101.real as real
    opened = []

    class Cam:
        def __init__(self, good):
            self.good = good

        def latest(self):
            if not self.good:
                raise RuntimeError("the background read failed")
            return np.zeros((4, 4, 3), np.uint8), 1.0

        def close(self):
            opened.append("close")

    monkeypatch.setattr(real, "open_camera", lambda rig, name: opened.append("open") or Cam(opened.count("open") == 2))
    backend = RealBackend(real_rig, bus=FakeBus())
    assert backend.frame("wrist")[1] == 1.0 and opened == ["open", "close", "open"]
    backend._cams["wrist"].good = False                             # dropped again right after reopening: report first, try again only a few seconds later
    with pytest.raises(RuntimeError):
        backend.frame("wrist")
