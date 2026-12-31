"""Tests with a fake rustypot and a fake cv2.VideoCapture: no port or camera is opened."""

import dataclasses
import logging
import sys
import threading
import time
import types

import cv2
import numpy as np
import pytest

from gso101.hardware import Camera, CameraError, MotorCalibration, ServoBus
from gso101.hardware import camera as camera_module
from gso101.hardware import motors as motors_module

try:
    import rustypot as real_rustypot  # only its tables are looked at, in one test
except ImportError:
    real_rustypot = None

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ALL_IDS = (1, 2, 3, 4, 5, 6)


class FakeDefinition:
    refused = 0  # status bits that mean "refused"

    def refuses(self, status):
        return bool(status & self.refused)


class FakeBus:
    def __init__(self, port, baudrate, timeout, servos):
        self.opened_with = (port, baudrate, timeout, servos)
        self.registers = {i: {"model_number": 777, "present_position": 2000} for i in servos}
        self.status = dict.fromkeys(servos, 0)
        self.silent = set()
        self.torque_errors = {}
        self.sent = []
        self.closed = False

    def _answer(self, servo_id):
        if servo_id in self.silent:
            raise RuntimeError("timed out")

    def read_register_with_error(self, servo_id, name, retries=0):
        self.sent.append(("read", servo_id, name, retries))
        self._answer(servo_id)
        return self.registers[servo_id].get(name, 0), self.status[servo_id]

    def write_register_with_error(self, servo_id, name, value, retries=0):
        self.sent.append(("write", servo_id, name, value, retries))
        self._answer(servo_id)
        return self.status[servo_id]

    def sync_read_register_with_error(self, ids, name, retries=0):
        self.sent.append(("sync_read", tuple(ids), name, retries))
        return [(self.registers[i].get(name, 0), self.status[i])
                for i in ids if i not in self.silent]

    def sync_write_register(self, ids, name, values, retries=0):
        self.sent.append(("sync_write", tuple(ids), name, tuple(values)))

    def set_torque(self, ids, enabled, retries=0):
        self.sent.append(("set_torque", tuple(ids), enabled, retries))
        return dict(self.torque_errors)

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def rusty(monkeypatch):
    """Stands in for rustypot. `prepare` may break the next bus before connect() sees it."""
    fake = types.SimpleNamespace(buses=[], prepare=lambda bus: None, definition=FakeDefinition())

    def open_bus(*args):
        bus = FakeBus(*args)
        fake.prepare(bus)
        fake.buses.append(bus)
        return bus

    module = types.ModuleType("rustypot")
    module.Bus = open_bus
    module.find_model = lambda name: {"sts3215": (777, fake.definition)}.get(name)
    monkeypatch.setitem(sys.modules, "rustypot", module)
    return fake


def calibration(**gripper):
    entries = {name: MotorCalibration(i, 0, 0, 1000, 3000) for i, name in enumerate(JOINTS, 1)}
    entries["gripper"] = dataclasses.replace(entries["gripper"], **gripper)
    return entries


@pytest.fixture
def arm(rusty):
    bus = ServoBus("fake-port", calibration())
    bus.connect()
    rusty.buses[-1].sent.clear()
    return bus, rusty.buses[-1]


# -- servo bus

def test_calibration_takes_a_lerobot_entry():
    entry = {"id": 6, "drive_mode": 0, "homing_offset": -12, "range_min": 1000, "range_max": 3000}
    assert [field.name for field in dataclasses.fields(MotorCalibration)] == list(entry)
    assert MotorCalibration(**entry).homing_offset == -12


def test_connect_only_reads(rusty):
    bus = ServoBus("fake-port", calibration())
    bus.connect()
    fake = rusty.buses[0]
    port, baudrate, timeout, servos = fake.opened_with
    assert (port, baudrate, timeout) == ("fake-port", 1_000_000, 0.05)
    assert tuple(servos) == ALL_IDS
    assert list(bus.motors.items()) == list(zip(JOINTS, ALL_IDS))
    assert fake.sent == [("read", i, "model_number", 2) for i in ALL_IDS]
    with pytest.raises(RuntimeError, match="already connected"):
        bus.connect()


def test_connect_reports_every_bad_servo_and_releases_the_port(rusty):
    def break_two(fake):
        fake.registers[3]["model_number"] = 1234
        fake.silent.add(5)

    rusty.prepare = break_two
    bus = ServoBus("fake-port", calibration())
    with pytest.raises(ConnectionError) as error:
        bus.connect()
    assert "elbow_flex (id 3) is model 1234" in str(error.value)
    assert "wrist_roll (id 5)" in str(error.value)
    assert rusty.buses[0].closed
    with pytest.raises(ConnectionError, match="not connected"):
        bus.positions()


def test_a_port_that_will_not_open_is_a_connection_error(monkeypatch):
    def busy(*args):
        raise OSError("port is in use")

    monkeypatch.setattr(sys.modules["rustypot"], "Bus", busy)
    bus = ServoBus("fake-port", calibration())
    with pytest.raises(ConnectionError, match="port is in use"):
        bus.connect()


@pytest.mark.parametrize("call", [
    lambda bus: bus.read("Lock", "gripper"),
    lambda bus: bus.write("Lock", "gripper", 1),
    lambda bus: bus.read_all("Present_Load"),
    lambda bus: bus.positions(),
    lambda bus: bus.raw_positions(),
    lambda bus: bus.set_goals({}),
    lambda bus: bus.set_raw_goals({}),
    lambda bus: bus.set_torque(True),
])
def test_calls_need_a_connection(call):
    with pytest.raises(ConnectionError, match="not connected"):
        call(ServoBus("fake-port", calibration()))


def test_two_joints_may_not_share_an_id():
    with pytest.raises(ValueError, match="share"):
        ServoBus("fake-port", calibration(id=1))


def test_degrees_both_ways(arm):
    bus, fake = arm
    fake.registers[3]["present_position"] = 2512
    assert bus.raw_positions()["elbow_flex"] == 2512
    assert bus.positions()["elbow_flex"] == pytest.approx(512 * 360 / 4095)
    assert bus.positions()["shoulder_pan"] == 0.0
    bus.set_goals({"elbow_flex": 45.0, "wrist_flex": np.float32(-45), "shoulder_pan": np.int64(0)})
    # 45 degrees is 511.875 ticks off the middle: truncated, not rounded
    assert fake.sent[-1] == ("sync_write", (3, 4, 1), "goal_position", (2511, 1488, 2000))


@pytest.mark.parametrize("drive_mode, percent", [(0, 25.0), (1, 75.0)])
def test_gripper_both_ways(rusty, drive_mode, percent):
    bus = ServoBus("fake-port", calibration(drive_mode=drive_mode))
    bus.connect()
    fake = rusty.buses[0]
    fake.registers[6]["present_position"] = 1500  # a quarter of the way up the range
    assert bus.positions()["gripper"] == percent
    bus.set_goals({"gripper": percent})
    assert fake.sent[-1][3] == (1500,)
    # beyond the range both directions clamp
    closed_ticks, open_ticks = (3000, 1000) if drive_mode else (1000, 3000)
    bus.set_goals({"gripper": 150})
    assert fake.sent[-1][3] == (open_ticks,)
    bus.set_goals({"gripper": -10})
    assert fake.sent[-1][3] == (closed_ticks,)
    fake.registers[6]["present_position"] = 500
    assert bus.positions()["gripper"] == (100.0 if drive_mode else 0.0)


@pytest.mark.parametrize("drive_mode", [0, 1])
def test_a_gripper_position_sent_back_does_not_creep(drive_mode):
    """Holding the gripper where it was read must send the same tick, for any calibrated range."""
    for low, span in ((1000, 1999), (2046, 1418), (1987, 1471), (500, 300)):
        entry = MotorCalibration(6, drive_mode, 0, low, low + span)
        for ticks in range(low, low + span + 1):
            assert motors_module._to_ticks("gripper", entry, motors_module._to_units("gripper", entry, ticks)) == ticks


@pytest.mark.parametrize("value", [float("nan"), float("inf"), np.float64("-inf"),
                                   "10", None, True, 1j])
def test_bad_goals_send_nothing(arm, value):
    bus, fake = arm
    with pytest.raises(ValueError, match="goal of wrist_flex"):
        bus.set_goals({"elbow_flex": 0.0, "wrist_flex": value})
    with pytest.raises(ValueError, match="goal of wrist_flex"):
        bus.set_raw_goals({"elbow_flex": 2000, "wrist_flex": value})
    assert fake.sent == []


def test_raw_goals_are_whole_ticks(arm):
    bus, fake = arm
    bus.set_raw_goals({"gripper": np.int64(1200)})
    assert fake.sent == [("sync_write", (6,), "goal_position", (1200,))]
    with pytest.raises(ValueError, match="whole number"):
        bus.set_raw_goals({"gripper": 1200.5})
    bus.set_raw_goals({})  # nothing to send
    assert len(fake.sent) == 1


@pytest.mark.parametrize("call", [
    lambda bus: bus.read("present_position", "gripper"),  # the spelling is capitalised
    lambda bus: bus.write("Torque_Limit", "gripper", 1),
    lambda bus: bus.read_all("Speed"),
    lambda bus: bus.read("Lock", "thumb"),
    lambda bus: bus.set_goals({"gripper": 1, "thumb": 1}),
    lambda bus: bus.set_raw_goals({"thumb": 1}),
])
def test_unknown_names_send_nothing(arm, call):
    bus, fake = arm
    with pytest.raises(ValueError, match="unknown"):
        call(bus)
    assert fake.sent == []


def test_an_empty_range_asks_for_a_new_calibration(rusty):
    bus = ServoBus("fake-port", calibration(range_min=2000, range_max=2000))
    bus.connect()
    with pytest.raises(ValueError, match="calibrate the arm again"):
        bus.positions()
    with pytest.raises(ValueError, match="calibrate the arm again"):
        bus.set_goals({"elbow_flex": 0, "gripper": 50})
    assert all(sent[0] != "sync_write" for sent in rusty.buses[0].sent)


def test_one_register(arm):
    bus, fake = arm
    fake.registers[6]["present_temperature"] = 31
    assert bus.read("Present_Temperature", "gripper") == 31
    bus.write("P_Coefficient", "gripper", np.int64(16), retries=4)
    assert fake.sent == [("read", 6, "present_temperature", 2),
                         ("write", 6, "p_coefficient", 16, 4)]
    assert bus.read_all("Present_Temperature")["gripper"] == 31


def test_a_refusal_raises(arm, rusty):
    bus, fake = arm
    rusty.definition.refused = 0x40
    fake.status[3] = 0x40
    with pytest.raises(RuntimeError, match=r"elbow_flex \(id 3\) refused Lock: status 0x40"):
        bus.write("Lock", "elbow_flex", 1)
    with pytest.raises(RuntimeError, match="refused Present_Position"):
        bus.positions()


def test_the_gripper_holding_something_is_not_reported_as_trouble(arm, caplog):
    """It happened nine times in ten scored runs on 2026-12-30 and looked like a fault."""
    bus, servos = arm
    for status in (0x20, 0x20, 0):
        servos.status[6] = status
        bus.positions()
    said = [r.getMessage() for r in caplog.records]
    assert len(said) == 2 and "normal" in said[0] and not any("alarm" in s for s in said), said


def test_an_alarm_is_logged_once_per_change(arm, caplog):
    bus, fake = arm
    caplog.set_level(logging.INFO, logger="gso101.hardware")
    for status, lines in ((0x20, 1), (0x20, 1), (0x24, 2), (0, 3), (0, 3), (0x20, 4)):
        fake.status[2] = status
        bus.positions()  # an alarm does not stop anything
        bus.read("Lock", "shoulder_lift")
        bus.write("Lock", "shoulder_lift", 1)
        assert len(caplog.records) == lines
    messages = [record.getMessage() for record in caplog.records]
    assert "shoulder_lift (id 2)" in messages[0] and "0x20" in messages[0]
    assert "0x24" in messages[1]
    assert "cleared" in messages[2]


def test_a_missing_reply_is_a_connection_error(arm):
    bus, fake = arm
    fake.silent.add(4)
    with pytest.raises(ConnectionError, match="5 of 6"):
        bus.positions()
    with pytest.raises(ConnectionError, match=r"wrist_flex \(id 4\).*timed out"):
        bus.read("Present_Load", "wrist_flex")


def test_a_torque_failure_names_every_failed_servo(arm):
    bus, fake = arm
    bus.set_torque(True)
    assert fake.sent == [("set_torque", ALL_IDS, True, 5)]
    fake.torque_errors = {2: "timed out", 5: "refused"}
    with pytest.raises(ConnectionError) as error:
        bus.set_torque(False)
    assert "shoulder_lift (id 2): timed out" in str(error.value)
    assert "wrist_roll (id 5): refused" in str(error.value)
    assert "elbow_flex" not in str(error.value)


def test_disconnect_keeps_the_torque_by_default(arm):
    bus, fake = arm
    bus.disconnect()
    assert fake.sent == [] and fake.closed
    bus.disconnect()  # again, and with nothing to switch off
    bus.disconnect(disable_torque=True)
    ServoBus("fake-port", calibration()).disconnect()  # never connected
    bus.connect()  # the same object can connect again


@pytest.mark.parametrize("failure", [None, "one servo", "the port"])
def test_disconnect_can_switch_the_torque_off(arm, caplog, failure):
    bus, fake = arm
    if failure == "one servo":
        fake.torque_errors = {6: "timed out"}
    elif failure == "the port":
        def gone(*args):
            raise OSError("device disconnected")

        fake.set_torque = gone
    bus.disconnect(disable_torque=True)
    assert fake.closed
    if failure is None:
        assert fake.sent == [("set_torque", ALL_IDS, False, 5)]
        assert not caplog.records
    else:
        assert "torque may still be on" in caplog.text


def test_the_installed_library_has_what_is_called():
    """Looks at the library's tables and class only: no port is opened."""
    if real_rustypot is None:
        pytest.skip("rustypot is not installed")
    model, definition = real_rustypot.find_model("sts3215")
    assert model == 777
    for name in motors_module.REGISTERS:
        assert definition.register(name.lower()) is not None, name
    for method in ("read_register_with_error", "write_register_with_error",
                   "sync_read_register_with_error", "sync_write_register", "set_torque", "close"):
        assert callable(getattr(real_rustypot.Bus, method))


# -- camera

class FakeCapture:
    """One webcam. `mode` says what read() does: deliver "frames", "fail" or "hang"."""

    def __init__(self, path, backend):
        self.path, self.backend = path, backend
        self.opened, self.accepts_mjpg, self.mode = True, True, "frames"
        self.props = {}
        self.reports = {}  # what get() says instead of what was set
        self.frame = None  # handed out by every read, if set
        self.fail_next, self.failed = 0, 0
        self.reads, self.hang_after = 0, float("inf")
        self.hanging, self.unhang = threading.Event(), threading.Event()
        self.released = threading.Event()
        self.released_by = None
        self.readers = set()

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        self.props[prop] = value
        return self.accepts_mjpg or prop != cv2.CAP_PROP_FOURCC

    def get(self, prop):
        return float(self.reports.get(prop, self.props.get(prop, 0)))

    def read(self):
        self.readers.add(threading.current_thread())
        time.sleep(0.002)
        self.reads += 1
        if self.mode == "hang" or self.reads > self.hang_after:
            self.hanging.set()
            self.unhang.wait()
        if self.mode == "fail" or self.fail_next:
            self.fail_next = max(self.fail_next - 1, 0)
            self.failed += 1
            return False, None
        if self.frame is not None:
            return True, self.frame
        height = int(self.props[cv2.CAP_PROP_FRAME_HEIGHT])
        width = int(self.props[cv2.CAP_PROP_FRAME_WIDTH])
        return True, np.zeros((height, width, 3), np.uint8)

    def release(self):
        self.released_by = threading.current_thread()
        self.released.set()


@pytest.fixture(autouse=True)
def webcams(monkeypatch):
    """Stands in for cv2.VideoCapture and shortens the waits."""
    fake = types.SimpleNamespace(made=[], prepare=lambda capture: None, thread_counts=[])

    def open_capture(path, backend):
        capture = FakeCapture(path, backend)
        fake.prepare(capture)
        fake.made.append(capture)
        return capture

    monkeypatch.setattr(cv2, "VideoCapture", open_capture)
    monkeypatch.setattr(cv2, "setNumThreads", fake.thread_counts.append)
    for name, seconds in (("_SETTLE_TIME", 0.02), ("_RETRY_PAUSE", 0.001), ("_STOP_TIMEOUT", 0.2)):
        monkeypatch.setattr(camera_module, name, seconds)
    yield fake
    for capture in fake.made:
        capture.unhang.set()  # let a stuck reader thread end


@pytest.fixture
def camera(webcams):
    cam = Camera("fake-camera", 64, 48, 30)
    cam.open()
    yield cam, webcams.made[-1]
    cam.close()


def wait_until(condition, timeout=2.0):
    deadline = time.perf_counter() + timeout
    while not condition():
        assert time.perf_counter() < deadline, "timed out"
        time.sleep(0.002)


def test_open_configures_the_webcam(camera, webcams):
    cam, capture = camera
    assert (capture.path, capture.backend) == ("fake-camera", camera_module._backend())
    assert capture.props == {cv2.CAP_PROP_FOURCC: cv2.VideoWriter_fourcc(*"MJPG"),
                             cv2.CAP_PROP_FRAME_WIDTH: 64, cv2.CAP_PROP_FRAME_HEIGHT: 48,
                             cv2.CAP_PROP_FPS: 30}
    assert list(capture.props)[0] == cv2.CAP_PROP_FOURCC  # the format before the size
    assert webcams.thread_counts == [1]
    assert all(thread.daemon for thread in capture.readers)
    assert threading.current_thread() not in capture.readers
    with pytest.raises(CameraError, match="already used"):
        cam.open()


@pytest.mark.parametrize("platform, backend", [
    ("linux", cv2.CAP_V4L2), ("darwin", cv2.CAP_AVFOUNDATION), ("win32", cv2.CAP_ANY)])
def test_the_backend_follows_the_platform(monkeypatch, platform, backend):
    monkeypatch.setattr(sys, "platform", platform)
    assert camera_module._backend() == backend


def test_latest_returns_a_copy_to_draw_on(camera):
    cam, capture = camera
    shared = np.full((48, 64, 3), 7, np.uint8)
    capture.frame = shared  # the same array on every read from now on
    wait_until(lambda: cam.latest()[0].max() == 7)
    before = time.perf_counter()
    wait_until(lambda: cam.latest()[1] > before)
    frame, stamp = cam.latest()
    assert before < stamp < time.perf_counter()
    assert frame.dtype == np.uint8 and np.array_equal(frame, shared)
    frame[:] = 255
    assert shared.max() == 7
    assert cam.latest()[0].max() == 7


def test_a_stale_frame_is_refused(camera):
    cam, capture = camera
    capture.mode = "hang"
    assert capture.hanging.wait(2)
    time.sleep(0.1)
    with pytest.raises(CameraError, match="old"):
        cam.latest(max_age=0.05)
    cam.latest(max_age=60)  # the caller says how old is too old


def test_twelve_failed_reads_stop_the_reader(camera):
    cam, capture = camera
    capture.mode = "fail"
    assert capture.released.wait(5)
    assert capture.failed == 12
    assert capture.released_by in capture.readers
    with pytest.raises(CameraError, match="12 reads in a row failed"):
        cam.latest(max_age=60)


def test_fewer_failed_reads_are_retried(camera):
    cam, capture = camera
    for _ in range(2):  # twice, so the count must start again after a good frame
        capture.fail_next = 11
        wait_until(lambda: capture.fail_next == 0)
        recovered = time.perf_counter()
        wait_until(lambda: cam.latest(max_age=60)[1] > recovered)
    assert capture.failed == 22 and not capture.released.is_set()


def test_a_frame_of_the_wrong_shape_stops_the_reader(camera):
    cam, capture = camera
    capture.frame = np.zeros((24, 32, 3), np.uint8)
    assert capture.released.wait(2)
    with pytest.raises(CameraError, match="shape"):
        cam.latest(max_age=60)


def test_an_exception_in_read_stops_the_reader(camera):
    cam, capture = camera

    def broken():
        raise cv2.error("decoder broke")

    capture.read = broken
    assert capture.released.wait(2)
    with pytest.raises(CameraError, match="decoder broke"):
        cam.latest(max_age=60)


def test_close_releases_from_the_reader_thread(camera):
    cam, capture = camera
    cam.close()
    assert capture.released.is_set() and capture.released_by in capture.readers
    with pytest.raises(CameraError, match="not open"):
        cam.latest()
    cam.close()
    with pytest.raises(CameraError, match="already used"):
        cam.open()


def test_close_leaves_a_stuck_read_to_its_thread(camera, caplog):
    cam, capture = camera
    capture.mode = "hang"
    assert capture.hanging.wait(2)
    start = time.perf_counter()
    cam.close()
    cam.close()
    assert time.perf_counter() - start < 1.5  # one wait of 0.2 s, never the read
    assert not capture.released.is_set()  # releasing under a running read() can crash
    assert "stuck" in caplog.text
    capture.unhang.set()
    assert capture.released.wait(2)
    assert capture.released_by in capture.readers


@pytest.mark.parametrize("fault, message", [
    (lambda c: setattr(c, "opened", False), "cannot open"),
    (lambda c: c.reports.update({cv2.CAP_PROP_FRAME_WIDTH: 640}), "width is 640"),
    (lambda c: c.reports.update({cv2.CAP_PROP_FRAME_HEIGHT: 480}), "height is 480"),
    (lambda c: c.reports.update({cv2.CAP_PROP_FPS: 15}), "fps is 15"),
    (lambda c: setattr(c, "mode", "fail"), "12 reads in a row"),
])
def test_a_failed_open_releases_the_device(webcams, fault, message):
    webcams.prepare = fault
    cam = Camera("fake-camera", 64, 48, 30)
    with pytest.raises(CameraError, match=message):
        cam.open()
    assert webcams.made[0].released.is_set()
    with pytest.raises(CameraError, match="not open"):
        cam.latest()
    cam.close()


def test_open_gives_up_on_a_camera_that_never_delivers(webcams, monkeypatch):
    monkeypatch.setattr(camera_module, "_FIRST_FRAME_TIMEOUT", 0.1)
    webcams.prepare = lambda c: setattr(c, "mode", "hang")
    with pytest.raises(CameraError, match="no frame"):
        Camera("fake-camera", 64, 48, 30).open()
    capture = webcams.made[0]
    assert not capture.released.is_set()  # its thread is still inside read()
    capture.unhang.set()
    assert capture.released.wait(2)


def test_open_wants_a_frame_after_settling(webcams, monkeypatch):
    """One frame and then silence is not a working camera."""
    monkeypatch.setattr(camera_module, "_FRESH_TIMEOUT", 0.1)
    webcams.prepare = lambda c: setattr(c, "hang_after", 1)
    with pytest.raises(CameraError, match="no frame"):
        Camera("fake-camera", 64, 48, 30).open()


def test_refused_mjpg_only_warns(webcams, caplog):
    webcams.prepare = lambda c: setattr(c, "accepts_mjpg", False)
    cam = Camera("fake-camera", 64, 48, 30)
    cam.open()
    assert "refused MJPG" in caplog.text
    cam.close()


def test_close_without_open_never_raises():
    cam = Camera("fake-camera", 64, 48, 30)
    cam.close()
    cam.close()
    with pytest.raises(CameraError, match="not open"):
        cam.latest()
