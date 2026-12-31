"""The arm's STS3215 servos on one half-duplex serial bus, through rustypot."""

import logging
import math
import numbers
import operator
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)

BAUDRATE = 1_000_000
TIMEOUT = 0.05  # s per transaction

OVERLOAD = 0x20          # status bit: pushing hard for about 1.7 s, the servo cuts its own force. The gripper does so every time it holds something

# Listed here so that a typo fails before it reaches the bus. rustypot uses the lower case.
REGISTERS = (
    "Model_Number",
    # calibration, held by the servo itself
    "Homing_Offset", "Min_Position_Limit", "Max_Position_Limit",
    # behaviour and protection
    "Operating_Mode", "P_Coefficient", "I_Coefficient", "D_Coefficient",
    "Max_Torque_Limit", "Protection_Current", "Overload_Torque",
    # motion
    "Torque_Enable", "Lock", "Acceleration", "Goal_Position",
    # readings
    "Present_Position", "Present_Load", "Present_Voltage", "Present_Temperature",
)


@dataclass
class MotorCalibration:
    """One entry of a LeRobot calibration file."""

    id: int
    drive_mode: int
    homing_offset: int
    range_min: int
    range_max: int


class ServoBus:
    """Joints by name. Not thread safe: callers serialise their calls."""

    def __init__(self, port: str, motors: dict[str, MotorCalibration]) -> None:
        ids = [calibration.id for calibration in motors.values()]
        if len(set(ids)) != len(ids):
            raise ValueError(f"two joints share a servo id: {ids}")
        self.port = port
        self.motors = {name: calibration.id for name, calibration in motors.items()}
        self._calibration = dict(motors)
        self._bus: Any = None  # rustypot.Bus while connected
        self._definition: Any = None
        self._alarms: dict[str, int] = {}  # last status byte of each joint

    def connect(self) -> None:
        """Open the port and check that every servo is an STS3215. Writes nothing."""
        if self._bus is not None:
            raise RuntimeError(f"already connected to {self.port}")
        import rustypot  # lazy: the rest of the program can be imported without it

        model, definition = rustypot.find_model("sts3215")
        servos = dict.fromkeys(self.motors.values(), definition)
        self._bus = self._transact(
            f"opening {self.port}", rustypot.Bus, self.port, BAUDRATE, TIMEOUT, servos)
        self._definition = definition
        self._alarms.clear()
        try:
            problems = []  # all of them, so one run shows every loose cable
            for name, servo_id in self.motors.items():
                try:
                    found = self.read("Model_Number", name)
                except (ConnectionError, RuntimeError) as exc:
                    problems.append(str(exc))
                    continue
                if found != model:
                    problems.append(
                        f"{name} (id {servo_id}) is model {found}, not an STS3215 ({model})")
            if problems:
                raise ConnectionError(f"servo check on {self.port} failed: " + "; ".join(problems))
        except BaseException:
            self._release()
            raise

    def disconnect(self, disable_torque: bool = False) -> None:
        """Release the port. The torque stays unless asked: without it the arm drops."""
        if self._bus is None:
            return
        try:
            if disable_torque:
                try:
                    self.set_torque(False)
                except Exception as exc:
                    log.error("torque may still be on: %s", exc)
        finally:
            self._release()

    def read(self, register: str, name: str, retries: int = 2) -> int:
        bus = self._connected()
        key, servo_id = self._register(register), self._id(name)
        value, status = self._transact(
            f"reading {register} of {name} (id {servo_id})",
            bus.read_register_with_error, servo_id, key, retries)
        self._check_status(name, register, status)
        return int(value)

    def write(self, register: str, name: str, value: int, retries: int = 2) -> None:
        bus = self._connected()
        key, servo_id = self._register(register), self._id(name)
        status = self._transact(
            f"writing {register} of {name} (id {servo_id})",
            bus.write_register_with_error, servo_id, key, operator.index(value), retries)
        self._check_status(name, register, status)

    def read_all(self, register: str, retries: int = 2) -> dict[str, int]:
        bus = self._connected()
        key, ids = self._register(register), list(self.motors.values())
        replies = self._transact(
            f"reading {register} of all servos",
            bus.sync_read_register_with_error, ids, key, retries)
        if len(replies) != len(ids):
            raise ConnectionError(f"reading {register}: {len(replies)} of {len(ids)} servos replied")
        values = {}
        for name, (value, status) in zip(self.motors, replies):
            self._check_status(name, register, status)
            values[name] = int(value)
        return values

    def positions(self, retries: int = 2) -> dict[str, float]:
        """Degrees from the middle of each range; the gripper in percent open."""
        return {name: _to_units(name, self._calibration[name], ticks)
                for name, ticks in self.raw_positions(retries).items()}

    def raw_positions(self, retries: int = 2) -> dict[str, int]:
        return self.read_all("Present_Position", retries)

    def set_goals(self, values: dict[str, float]) -> None:
        """Goals in the units of `positions()`. Nothing is sent unless all of them are good."""
        self._connected()
        ticks = {}
        for name, value in values.items():
            self._id(name)
            _check_goal(name, value, numbers.Real)
            ticks[name] = _to_ticks(name, self._calibration[name], float(value))
        self.set_raw_goals(ticks)

    def set_raw_goals(self, values: dict[str, int]) -> None:
        bus = self._connected()
        ids, ticks = [], []
        for name, value in values.items():
            ids.append(self._id(name))
            _check_goal(name, value, numbers.Integral)
            ticks.append(int(value))
        if ids:
            self._transact(
                "writing Goal_Position", bus.sync_write_register, ids, "goal_position", ticks)

    def set_torque(self, enabled: bool, retries: int = 5) -> None:
        """All servos. rustypot moves each servo's EEPROM lock along with its torque."""
        bus = self._connected()
        what = f"torque {'on' if enabled else 'off'}"
        failed = self._transact(
            what, bus.set_torque, list(self.motors.values()), enabled, retries)
        if failed:
            details = ", ".join(f"{name} (id {servo_id}): {failed[servo_id]}"
                                for name, servo_id in self.motors.items() if servo_id in failed)
            raise ConnectionError(f"{what} failed for {details}")

    def _connected(self) -> Any:
        if self._bus is None:
            raise ConnectionError(f"not connected to {self.port}")
        return self._bus

    def _release(self) -> None:
        bus, self._bus = self._bus, None
        try:
            bus.close()
        except Exception:
            log.exception("could not close %s", self.port)

    def _id(self, name: str) -> int:
        if name not in self.motors:
            raise ValueError(f"unknown joint {name!r}")
        return self.motors[name]

    def _check_status(self, name: str, register: str, status: int) -> None:
        servo_id = self.motors[name]
        if self._definition.refuses(status):
            raise RuntimeError(
                f"{name} (id {servo_id}) refused {register}: status 0x{status:02x}")
        before = self._alarms.get(name, 0)
        if status == before:
            return  # only changes are news: the control loop reads 50 times a second
        self._alarms[name] = status
        if name == "gripper" and {status, before} == {0, OVERLOAD}:
            log.warning("gripper: %s", "has held something for a while, its overload protection now limits the force (normal)" if status
                        else "overload protection off again")
            return
        if status:
            log.warning("%s (id %d) reports an alarm: status 0x%02x (seen at %s)",
                        name, servo_id, status, register)
        else:
            log.warning("%s (id %d): alarm cleared", name, servo_id)      # as visible as the alarm was

    @staticmethod
    def _register(register: str) -> str:
        if register not in REGISTERS:
            raise ValueError(f"unknown register {register!r}")
        return register.lower()

    @staticmethod
    def _transact(what: str, call: Callable[..., Any], *args: object) -> Any:
        """Give every bus failure one exception type that says what was being done."""
        try:
            return call(*args)
        except (ValueError, TypeError, OverflowError):
            raise  # a bad argument, not the bus
        except Exception as exc:
            raise ConnectionError(f"{what} failed: {exc}") from exc


def _check_goal(name: str, value: object, kind: type) -> None:
    # bool passes as a number in Python, and True would be a goal of one tick
    if isinstance(value, bool) or not isinstance(value, kind) or not math.isfinite(value):
        wanted = "a whole number of ticks" if kind is numbers.Integral else "a finite number"
        raise ValueError(f"the goal of {name} must be {wanted}, not {value!r}")


def _span(name: str, calibration: MotorCalibration) -> tuple[int, int]:
    low, high = calibration.range_min, calibration.range_max
    if low >= high:
        raise ValueError(f"calibrate the arm again: {name} has range_min {low}, range_max {high}")
    return low, high


def _to_units(name: str, calibration: MotorCalibration, ticks: int) -> float:
    low, high = _span(name, calibration)
    if name == "gripper":
        percent = (min(max(ticks, low), high) - low) / (high - low) * 100
        return 100 - percent if calibration.drive_mode else percent
    return (ticks - (low + high) / 2) * 360 / 4095


def _to_ticks(name: str, calibration: MotorCalibration, value: float) -> int:
    # int() truncates, as the LeRobot tool does
    low, high = _span(name, calibration)
    if name == "gripper":
        percent = 100 - value if calibration.drive_mode else value
        # 1e-6: ticks read as percent and sent back must not come out one lower, or a held gripper creeps shut
        return int(min(max(percent, 0), 100) / 100 * (high - low) + low + 1e-6)
    return int(value * 4095 / 360 + (low + high) / 2)
