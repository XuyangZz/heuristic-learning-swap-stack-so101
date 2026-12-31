"""Calibration. First the camera with the web guide tools/guide.py, then tools/find_base.py to find the base, then here:

  check   draw the arm's coordinate grid and the area the resting arm hides on the picture, for a person to check
  arm     the arm touches the desk and places the cube by itself to calibrate its zeros (about 4 min; it moves)
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2          # noqa: E402
import numpy as np          # noqa: E402

from gso101 import arm_cal          # noqa: E402
from gso101.config import NOMINAL_CALIBRATION, ROOT, MissingSetting, joint_limits, load_calibration, load_rig, load_yaml, setting, table_path          # noqa: E402
from gso101.real import HardwareProblem          # noqa: E402
from gso101.table import CalibrationError, Table          # noqa: E402

class Frames:
    """Take pictures from the running arm service if there is one, otherwise open the camera directly."""

    def __init__(self, rig):
        from gso101.service import RemoteArm
        try:
            self.arm, self.cam = RemoteArm(), None
            self.real = self.arm.info()["real"]
        except SystemExit:
            from gso101.real import open_camera
            self.arm, self.cam, self.real = None, open_camera(rig, "top"), True

    def get(self):
        if self.arm:
            return self.arm.frame("top")[0]
        return self.cam.latest()[0]

    def close(self):
        self.arm.close() if self.arm else self.cam.close()


def save_camera(rig, cam, zero_deg=(0, 0, 0, 0, 0)):
    """Save the camera pose, optionally with a first guess of the joint zero errors. The old calibration is renamed, not overwritten."""
    path = ROOT / rig["files"]["table"]
    if path.exists():
        path.rename(path.with_suffix(f".{datetime.now():%Y%m%d_%H%M%S_%f}.json"))
    Table(cam, zero_deg).save(path)


def draw_grid(img, cam):
    """Draw the arm coordinate grid on the picture (50 mm squares)."""
    img = img.copy()
    for x in range(100, 401, 50):
        pts = cam.project([[*cam.from_robot((x, y)), 0] for y in range(-200, 201, 20)])
        cv2.polylines(img, [np.round(pts).astype(np.int32)], False, (0, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"x={x}", tuple(int(v) for v in pts[0] + [4, 4]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)
    for y in range(-200, 201, 50):                       # y = 0 is the centre line of the base: draw it thick, all the way to the base
        pts = cam.project([[*cam.from_robot((x, y)), 0] for x in range(100 if y else 30, 401, 10)])
        cv2.polylines(img, [np.round(pts).astype(np.int32)], False, (255, 180, 0) if y else (255, 90, 0), 1 if y else 5, cv2.LINE_AA)
        cv2.putText(img, f"y={y}", tuple(int(v) for v in pts[-1] + [-12, -6]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 0), 1, cv2.LINE_AA)
    return img


def draw_hidden(img, cam, polygon_mm):
    """Draw the table area that is ignored because the resting arm covers it (arm_shadow_mm): the arm should be inside."""
    xy = np.array(polygon_mm, float)
    ring = np.vstack([a + (b - a) * np.linspace(0, 1, 12, endpoint=False)[:, None] for a, b in zip(xy, np.roll(xy, -1, 0))])
    pts = np.round(cam.project(np.c_[ring, np.zeros(len(ring))])).astype(np.int32)
    cv2.polylines(img, [pts], True, (60, 60, 255), 2, cv2.LINE_AA)
    cv2.putText(img, "hidden by the arm", tuple(int(v) for v in pts.min(0) - [0, 8]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 255), 1, cv2.LINE_AA)
    return img


def check(rig):
    frames = Frames(rig)
    try:
        path = table_path(rig, frames.real)
        if not path.exists():
            raise SystemExit("not calibrated yet, run tools/guide.py first")
        table, img = Table.load(path), frames.get()
    finally:
        frames.close()
    img = draw_hidden(draw_grid(img, table.camera), table.camera, rig["arm_shadow_mm"])
    out = ROOT / rig["files"]["runs"] / f"{datetime.now():%Y%m%d_%H%M%S}_grid.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), img)
    print("grid picture:", out)


def arm(rig, task_name):
    from gso101.service import RemoteArm
    from gso101.skills import Robot
    remote = RemoteArm()
    info = remote.info()
    if not info["motion"]:
        raise SystemExit("the arm service is read-only, it cannot move")
    limits = joint_limits(load_calibration(setting(rig, "follower.calibration")) if info["real"] else NOMINAL_CALIBRATION, rig["arm"]["plan_margin_deg"])
    path = table_path(rig, info["real"])
    table, task = Table.load(path), load_yaml(f"config/tasks/{task_name}.yaml")
    name = task["goal"]["move"]
    print("step 1: the fingers touch the desk lightly. Keep only the cube on the desk, front left of the arm.")
    robot = Robot(remote, rig, limits, table)
    robot.start()
    touches = arm_cal.collect_touches(robot, limits)
    print("   error", arm_cal.apply_touches(table, limits, touches)["touch_error_mm"], "mm (mean, max)")
    robot = Robot(remote, rig, limits, table)
    robot.rest()
    print("step 2: put the cube down and look.")
    places, raw = [], ROOT / rig["files"]["runs"] / f"{datetime.now():%Y%m%d_%H%M%S}_arm_cal.json"
    raw.parent.mkdir(exist_ok=True)
    try:
        arm_cal.collect_places(robot, name, task["objects"][name], out=places)
    finally:                                        # save what has been measured even if it fails half way
        raw.write_text(json.dumps({"touches": touches, "places": places}, indent=1))
    result = arm_cal.apply_all(table, limits, touches, places)
    table.save(path)
    Robot(remote, rig, limits, table).rest()
    if not info["real"]:           # on a real desk you would now put the plate beside the cube; the simulator does it here
        remote.scene((250, 80, 20), (235, -100))
        print("simulation: the cube and the plate are on the desk, ready for run.py")
    print(json.dumps(result, ensure_ascii=False, indent=1))
    c = result["correction"]
    print("passed, you can run the tasks" if c["after_mean_mm"] <= 3 and c["after_max_mm"] <= 6 else "error too large: check the raw data before running tasks", "| raw data", raw.name)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["check", "arm"])
    p.add_argument("--task", default="cube_plate")
    a = p.parse_args()
    rig = load_rig()
    try:
        {"check": lambda: check(rig), "arm": lambda: arm(rig, a.task)}[a.what]()
    except CalibrationError as exc:
        raise SystemExit(f"calibration failed: {exc}")
    except (HardwareProblem, MissingSetting) as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    main()
