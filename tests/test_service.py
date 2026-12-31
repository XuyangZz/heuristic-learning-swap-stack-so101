import threading
import time

import cv2
import numpy as np
import pytest

from gso101.config import NOMINAL_CALIBRATION, joint_limits
from gso101.motion import MotionFault
from gso101.service import RemoteArm, Service
from sim.world import SimWorld


@pytest.fixture
def served(rig, sock):
    path = sock
    world = SimWorld()
    service = Service(rig, world, joint_limits(NOMINAL_CALIBRATION, 0.3), motion=True)
    t = threading.Thread(target=service.run, args=(path,), daemon=True)
    t.start()
    for _ in range(100):
        try:
            arm = RemoteArm(path)
            break
        except SystemExit:
            time.sleep(0.05)
    yield path, arm, service
    service._quit.set()
    t.join(5)


def test_remote_arm_moves_and_reports(served):
    _, arm, _ = served
    r = arm.follow([[0, -60, 60, 70, 0]])
    assert r.status == "done" and abs(r.measured_deg[1] + 60) < 0.4
    image, stamp = arm.frame("top")
    assert image.shape == (720, 1280, 3) and stamp <= arm.now()
    small, _ = arm.jpeg("top")                               # compressed picture used for recording
    assert cv2.imdecode(np.frombuffer(small, np.uint8), cv2.IMREAD_COLOR).shape == image.shape and len(small) < image.nbytes / 5
    with pytest.raises(RuntimeError, match="rest pose"):       # releasing the servos away from rest is not allowed
        arm.release()
    assert arm.grip(40).measured_deg[5] == pytest.approx(40, abs=2)


def test_feeling_for_contact_works_through_the_service(served):
    """What moving by feel needs (postures along the way, how far the hand moves per degree of each joint, ...) must pass through to the service. With nothing below, it runs to the end and returns the record."""
    _, arm, _ = served
    path = np.linspace([0, -60, 60, 70, 0], [0, -48, 60, 70, 0], 7)
    arm.follow(path[:1])
    pushes = np.tile([[0.0, -3.0, -3.0, -0.5, 0.0]] * 3, (7, 1, 1))
    r = arm.glide(path[1:], 0.4, 3.5, None, (path, pushes, np.full(7, 45.0), 1.0, (4.0, 1.5, 10.0), np.inf))
    assert r.status == "done" and r.felt_deg is None and abs(r.measured_deg[1] + 48) < 1.0 and r.trace[0][0] > 30 and abs(r.trace[-1][0]) < 1.0


def test_hold_from_a_second_terminal(served, rig):
    path, arm, service = served
    service.backend.realtime = True
    other = RemoteArm(path)
    threading.Timer(0.4, other.hold).start()
    r = arm.follow([[80, -60, 60, 70, 0]])
    assert r.status == "held" and r.measured_deg[0] < 70


def test_arm_keeps_holding_when_the_client_dies(served):
    path, arm, _ = served
    arm.follow([[10, -50, 50, 70, 0]])
    arm.close()
    time.sleep(0.3)
    again = RemoteArm(path)
    assert np.abs(np.array(again.state()["measured"][:5]) - [10, -50, 50, 70, 0]).max() < 0.6


def test_read_only_service_refuses_motion(rig):
    s = Service(rig, SimWorld(), joint_limits(NOMINAL_CALIBRATION, 0.3), motion=False)
    with pytest.raises(RuntimeError, match="read-only"):
        s.follow([[0, 0, 0, 0, 0]])
    assert len(s.state()["measured"]) == 6


def test_overheat_blocks_new_moves(rig):
    s = Service(rig, SimWorld(), joint_limits(NOMINAL_CALIBRATION, 0.3), motion=True)
    s.backend.warning = "servos too hot {'elbow_flex': 66}"
    with pytest.raises(MotionFault, match="too hot"):
        s.follow([[0, -60, 60, 70, 0]])
    s.arm.close()


def test_after_a_fault_the_service_keeps_what_the_joints_did(served, monkeypatch, tmp_path):
    """2026-12-31: a film showed that the arm lashed out, not why. The record of the last two minutes says what each joint was told and what it did."""
    from gso101 import service as module
    _, arm, service = served
    monkeypatch.setattr(module, "ROOT", tmp_path)
    (tmp_path / "runs").mkdir()
    arm.follow([[0, -60, 60, 70, 0]])
    monkeypatch.setattr(service.arm, "reach", lambda *a: (_ for _ in ()).throw(MotionFault("the real position is far from the goal")))
    with pytest.raises(MotionFault):
        arm.reach([[0, -40, 60, 70, 0]])
    kept = list((tmp_path / "runs").glob("fault_*.npy"))
    assert len(kept) == 1 and np.load(kept[0]).shape[1] == 25 and len(np.load(kept[0])) > 50
    assert arm.reach is not None and arm.log(arm.now() - 1.0).shape[1] == 25
