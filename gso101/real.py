"""Real-arm backend. Talks to the servos and cameras through gso101.hardware and owns the power-up sequence.

Everything must pass before torque is enabled: the port is not the leader arm, no other program holds it, and the
calibration file matches the servo registers one by one. If any check fails the arm is refused and nothing is
written to the servos.
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .config import JOINTS, load_calibration, setting
from .hardware import Camera, CameraError, MotorCalibration, ServoBus

# Servo settings that LeRobot writes. A mismatch means another program changed them: find out why before going on.
SERVO_SETTINGS = {"Operating_Mode": 0, "P_Coefficient": 16, "I_Coefficient": 0, "D_Coefficient": 32}
GRIPPER_SETTINGS = {"Max_Torque_Limit": 500, "Protection_Current": 250, "Overload_Torque": 25}
HOT_C = 60
WARM_HAND_C = 50              # at this temperature the gripper is no longer driven to full force again and again
REOPEN_S = 4.0                # after reopening a camera, wait this long before trying again
BAD = 8                     # this many bad packets in a row means the link is really gone
RANGE_SLACK = 170             # ticks (15 deg): a joint further than this outside its calibrated range is not where it reads
GOAL_SLACK = 30               # ticks (2.6 deg): how far the goal read back may be from the position just sent
SERIAL_LINKS = ("/dev/serial/by-id/", "/dev/serial/by-path/")      # names that stay the same across reboots
VIDEO_LINKS = ("/dev/v4l/by-id/", "/dev/v4l/by-path/")


class HardwareProblem(RuntimeError):
    pass


def in_use(path: str) -> list[int]:
    """Ids of the other processes using this device."""
    device = os.path.realpath(path)
    try:
        out = subprocess.run(["fuser", device], capture_output=True, text=True).stdout
        found = [int(p) for p in out.split() if p.strip().isdigit()]
    except FileNotFoundError:               # psmisc is not installed: look through /proc (sees only our own user's processes)
        found = []
        for fd in Path("/proc").glob("[0-9]*/fd/*"):
            try:
                if os.readlink(fd) == device:
                    found.append(int(fd.parts[2]))
            except OSError:
                pass
    return sorted(set(found) - {os.getpid()})


def check_ports(rig) -> None:
    port, leader = setting(rig, "follower.port"), rig.get("leader_port")
    if not port.startswith(SERIAL_LINKS):
        raise HardwareProblem("the follower port must be a /dev/serial/by-id/ (or by-path/) link: ttyACM numbers change")
    if not Path(port).exists():
        raise HardwareProblem(f"follower port {port} not found, check the USB cable")
    if leader and os.path.realpath(port) == os.path.realpath(leader):
        raise HardwareProblem("follower and leader point to the same device")
    busy = in_use(port)
    if busy:
        raise HardwareProblem(f"the follower serial port is in use by process {busy}, close that program first")


def compare_calibration(bus, calibration: dict) -> list[str]:
    """Compare the calibration stored in the servos with the file, register by register. Returns the differences. Read only."""
    diff = []
    for name in JOINTS:
        for register, key in (("Homing_Offset", "homing_offset"), ("Min_Position_Limit", "range_min"), ("Max_Position_Limit", "range_max")):
            stored = bus.read(register, name)
            if stored != calibration[name][key]:
                diff.append(f"{name}.{key}: the servo has {stored}, the file has {calibration[name][key]}")
    return diff


def compare_settings(bus) -> list[str]:
    diff = []
    for name in JOINTS:
        for register, want in {**SERVO_SETTINGS, **(GRIPPER_SETTINGS if name == "gripper" else {})}.items():
            got = bus.read(register, name)
            if got != want:
                diff.append(f"{name}.{register}: {got}, expected {want}")
    return diff


def outside_range(raw: dict, calibration: dict) -> list[str]:
    """Joints that read far outside their calibrated range. A servo turned past its encoder zero while powered reads a
    whole turn off, and would swing through that turn once the torque is on."""
    return [f"{n} reads {raw[n]}, calibrated {calibration[n]['range_min']} to {calibration[n]['range_max']}" for n in JOINTS
            if not calibration[n]["range_min"] - RANGE_SLACK <= raw[n] <= calibration[n]["range_max"] + RANGE_SLACK]


def open_camera(rig, name: str):
    path, c = setting(rig, f"cameras.{name}.path"), rig["cameras"][name]
    if not path.startswith(VIDEO_LINKS):
        raise HardwareProblem(f"the {name} camera must be a /dev/v4l/by-id/ (or by-path/) link: video numbers change")
    if not Path(path).exists():
        raise HardwareProblem(f"{name} camera {path} not found, check the USB cable and config/rig.local.yaml")
    busy = in_use(path)
    if busy:
        raise HardwareProblem(f"the {name} camera is in use by process {busy}")
    cam = Camera(path, c["width"], c["height"], c["fps"])
    try:
        cam.open()
    except CameraError as exc:
        raise HardwareProblem(f"{name} camera: {exc}") from exc
    return cam


class RealBackend:
    tires = True                    # the gripper servo cuts its own force when it holds for long, see motion.Executor.regrip

    def __init__(self, rig: dict, allow_motion: bool = False, bus=None):
        """allow_motion=False is read only: no torque, no register writes. Only tests pass bus."""
        self.rig, self.allow_motion = rig, allow_motion
        self.calibration = load_calibration(setting(rig, "follower.calibration"))
        self.period = 1.0 / rig["motion"]["control_hz"]
        self._lock, self._next = threading.RLock(), time.monotonic()
        self._cams, self._opening = {}, defaultdict(threading.Lock)          # a lock for each camera: while one is being opened again, which takes seconds, the other must not wait
        self._reads, self.warning = 0, None
        self.hot_hand = False                    # the gripper is hot: stop driving it to full force again and again, see motion.Executor.regrip
        self._tried, self._why = {}, {}          # for each camera that dropped out: when it was last opened again, and why that did not work
        self._torque = False
        if bus is None:
            check_ports(rig)
            bus = ServoBus(setting(rig, "follower.port"), {n: MotorCalibration(**self.calibration[n]) for n in JOINTS})
            try:
                bus.connect()
            except Exception as exc:         # no permission, no power, a servo not answering: one line, not a traceback
                raise HardwareProblem(f"could not connect to the servos: {exc}") from exc
        self.bus = bus
        try:
            diff = compare_calibration(bus, self.calibration)
            if diff:
                raise HardwareProblem("the calibration file does not match what the servos store, refusing to power the arm:\n  " + "\n  ".join(diff))
            diff = compare_settings(bus)
            if diff:
                raise HardwareProblem("servo settings differ from LeRobot's, refusing to power the arm:\n  " + "\n  ".join(diff))
            hot = {n: t for n, t in self.temperatures().items() if t >= HOT_C}
            if hot:
                raise HardwareProblem(f"servos too hot {hot}, switch the power off and let them cool")
            if allow_motion:
                # set the goal to the present position before enabling torque, or the servos jump to the goal left from last time
                present = bus.raw_positions()
                lost = outside_range(present, self.calibration)
                if lost:
                    raise HardwareProblem("joints outside their calibrated range, refusing to power the arm:\n  " + "\n  ".join(lost)
                                          + "\nIf one was turned by hand past its end, switch the servo power off and on; otherwise calibrate again with LeRobot.")
                bus.set_raw_goals(present)
                stored = bus.read_all("Goal_Position")          # a sync write gets no reply: make sure it arrived
                missed = [f"{n}: sent {present[n]}, the servo has {stored[n]}" for n in JOINTS if abs(stored[n] - present[n]) > GOAL_SLACK]
                if missed:
                    raise HardwareProblem("the servos did not take the starting goal, refusing to power the arm:\n  " + "\n  ".join(missed))
                for name in JOINTS:
                    bus.write("Acceleration", name, 254)      # volatile register, back to its default after a power cycle
                bus.set_torque(True, retries=2)
                self._torque = True
        except BaseException:
            bus.disconnect(disable_torque=False)
            raise

    # ---- backend interface used by the executor ----
    def _ask(self, question):
        """Ask the servos. While the arm moves, the serial line now and then returns a bad packet: wait until the other
        servos have finished answering and ask again; meanwhile the servos hold the last goal. Only BAD failures in a
        row count as a lost link."""
        for i in range(BAD):
            try:
                return question()
            except Exception as exc:
                print(f"{time.strftime('%F %T')} bad packet, attempt {i + 1}: {exc}", flush=True)
                if i == BAD - 1:
                    raise
                time.sleep(0.005 * (i + 1))

    def read(self):
        with self._lock:
            values = self._ask(self.bus.positions)
            self._reads += 1
            if self._reads % 100 == 0:           # check temperatures about every 2 s
                now = self.temperatures()
                hot = {n: t for n, t in now.items() if t >= HOT_C}
                self.warning, self.hot_hand = f"servos too hot {hot}" if hot else None, now["gripper"] >= WARM_HAND_C
        return np.array([values[n] for n in JOINTS], float)

    def write(self, goal):
        if not self.allow_motion:
            return
        with self._lock:
            self.bus.set_goals({n: float(v) for n, v in zip(JOINTS, goal)})

    def tick(self):
        self._next = max(self._next + self.period, time.monotonic() - self.period)
        time.sleep(max(0.0, self._next - time.monotonic()))

    def now(self):
        return time.perf_counter()               # same clock as the camera timestamps

    def frame(self, name="top"):
        """A BGR copy of the newest picture and when it was taken, half a second old at most. The USB link can drop for a moment and the camera re-enumerates (six times on 2026-12-31): then it is
        closed and opened again here, which may take a few seconds. If that does not work it is an error, and for the next REOPEN_S everyone who asks gets that error at once."""
        with self._opening[name]:                # photos and recording may ask at the same time
            for _ in range(2):
                lately = time.monotonic() - self._tried.get(name, -1e9) < REOPEN_S
                if name in self._cams:
                    try:
                        return self._cams[name].latest()
                    except Exception as exc:
                        if lately:
                            raise
                        print(f"{time.strftime('%F %T')} {name} camera lost, reopening: {str(exc)[:80]}", flush=True)
                        self._cams.pop(name).close()
                        self._tried[name] = time.monotonic()
                elif lately and name in self._why:
                    raise HardwareProblem(self._why[name])
                try:
                    self._cams[name] = open_camera(self.rig, name)
                    self._why.pop(name, None)
                except Exception as exc:
                    self._tried[name], self._why[name] = time.monotonic(), str(exc)
                    raise
            return self._cams[name].latest()

    # ---- status and shutdown ----
    def _all(self, register):
        return self._ask(lambda: self.bus.read_all(register))

    def temperatures(self) -> dict[str, int]:
        with self._lock:
            return self._all("Present_Temperature")

    def health(self) -> dict:
        with self._lock:
            return {"temperature_c": self._all("Present_Temperature"), "voltage_v": {n: v / 10 for n, v in self._all("Present_Voltage").items()},
                    "load": self._all("Present_Load"), "torque": self._all("Torque_Enable"), "warning": self.warning}

    def release(self):
        with self._lock:
            self.bus.set_torque(False)
            self._torque = False

    def close(self):
        """Close cameras and serial port. Torque is left as it is: releasing the servos takes an explicit release()."""
        for cam in self._cams.values():
            cam.close()
        self._cams.clear()
        with self._lock:
            self.bus.disconnect(disable_torque=False)
