"""The wrist camera calibration, in simulation: mount the camera differently, let the arm photograph the sheet, and
recover a camera that sees the fingers where the true one does."""
import cv2
import numpy as np
import pytest

from gso101 import hand_eye
from gso101.camera_cal import PLACES
from gso101.kinematics import PAN_AXIS_X
from gso101.wrist import FACE_MM, FINGERS_MM, WristCam
from sim.rehearse import lay

# the second lens is like that of the authors' webcam: one distortion number cannot describe it
LENSES = [dict(focal_px=690.0, distortion=0.02), dict(focal_px=740.0, distortion=0.13, distortion2=-0.10)]


@pytest.mark.parametrize("lens", LENSES, ids=["mild", "two_numbers"])
def test_a_differently_mounted_camera_is_found(bench, lens):
    world, robot = bench
    true = dict(world._wrist)
    turn = cv2.Rodrigues(np.radians([8.0, -6.0, 12.0]))[0] @ cv2.Rodrigues(np.array(true["turn"], float))[0]
    true.update(lens, centre_px=[650.0, 372.0], turn=cv2.Rodrigues(turn)[0].ravel().tolist(),
                at_mm=(np.array(true["at_mm"]) + [6.0, -8.0, 4.0]).tolist())
    world._wrist = true
    world._map.pop("wrist", None)                       # its undistortion map is made from these on first use
    lay(world, np.add(PLACES["front"], (8.0, -6.0)), turn_deg=4.0)

    robot.start()
    views = hand_eye.record(robot, say=lambda text: None)
    eye, report = hand_eye.fit(views, robot.env.surface.z)

    # only different heights and leans tell the focal length from the distance: they must really have been taken
    high, lean = zip(*((p[2], np.degrees(np.arcsin(-(r[:2, 2] @ [np.cos(b), np.sin(b)])))) for p, r, *_ in views for b in [np.arctan2(p[1], p[0] - PAN_AXIS_X)]))
    assert np.ptp(high) > 35 and np.ptp(lean) > 15, (np.round(high), np.round(lean))
    assert report["error_px"] < 3.0
    assert abs(eye["focal_px"] / lens["focal_px"] - 1) < 0.03
    # focal length and mounting distance partly make up for each other, so also check what the tasks use: where points at
    # the fingers land in the picture (10 px there is about 1 mm)
    near = np.vstack([np.reshape(FINGERS_MM, (-1, 3)), FACE_MM])
    off = np.linalg.norm(WristCam(eye).project(near) - WristCam(true).project(near), axis=1)
    assert off.mean() < 10.0, f"off by {off.mean():.1f} px at the fingers"
