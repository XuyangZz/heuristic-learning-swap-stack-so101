"""Calibration. First the camera with the web guide tools/guide.py, then tools/find_base.py to find the base, then here:

  check   draw the arm's coordinate grid and the area the resting arm hides on the picture, for a person to check
  arm     the arm touches the desk and places the cube by itself to calibrate its zeros (about 4 min; it moves)
  far     only with workspace.far_mm set, after arm: the same all over the farther reach, the hand leaning out (about 13 min; it moves). First it holds its hand out
          and looks where it really is; with --hand only that (about 2 min, empty desk)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2          # noqa: E402
import numpy as np          # noqa: E402

from gso101 import arm_cal, far_cal          # noqa: E402
from gso101.config import LOCAL_RIG, NOMINAL_CALIBRATION, ROOT, MissingSetting, joint_limits, load_calibration, load_rig, load_yaml, setting, table_path          # noqa: E402
from gso101.kinematics import Unreachable          # noqa: E402
from gso101.motion import MotionFault          # noqa: E402
from gso101.real import HardwareProblem          # noqa: E402
from gso101.safety import SafetyError          # noqa: E402
from gso101.skills import SkillError          # noqa: E402
from gso101.table import CalibrationError, Table          # noqa: E402

GOOD_MM = 3.0           # far: a placement that was left out of the fit may be this far off on average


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


def desk_photo(rig, cam, take: bool = True) -> np.ndarray:
    """The desk as the overhead camera sees it now, to draw on. If there is no camera to be had (or take is False), a plain green one, grey where the folded arm is."""
    if take:
        try:
            frames = Frames(rig)
            try:
                return frames.get()
            finally:
                frames.close()
        except (Exception, SystemExit) as exc:
            print(f"note: no photo from the overhead camera ({exc}), so this is drawn on a plain desk. --photo x.jpg draws on a picture you have")
    image = np.full((cam.size[1], cam.size[0], 3), (104, 116, 62), np.uint8)
    arm = cam.project([[*cam.from_robot(p), 0.0] for p in rig["arm_shadow_mm"]])
    cv2.fillPoly(image, [np.round(arm).astype(np.int32)], (170, 170, 170), cv2.LINE_AA)
    return image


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
            raise SystemExit("not calibrated yet: run tools/self_calibrate.py, or tools/guide.py (README steps 5 and 6)")
        table, img = Table.load(path), frames.get()
    finally:
        frames.close()
    img = draw_hidden(draw_grid(img, table.camera), table.camera, rig["arm_shadow_mm"])
    if rig["workspace"].get("far_mm"):
        far_cal.draw_reach(img, table.camera, rig["workspace"]["far_mm"])
    out = ROOT / rig["files"]["runs"] / f"{datetime.now():%Y%m%d_%H%M%S}_grid.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), img)
    print("grid picture:", out)


def moving_arm(rig):
    """The arm service, if it may move; (arm, info, joint limits, where the calibration is kept)."""
    from gso101.service import RemoteArm
    remote = RemoteArm()
    info = remote.info()
    if not info["motion"]:
        raise SystemExit("the arm service is read-only, it cannot move")
    limits = joint_limits(load_calibration(setting(rig, "follower.calibration")) if info["real"] else NOMINAL_CALIBRATION, rig["arm"]["plan_margin_deg"])
    return remote, info, limits, table_path(rig, info["real"])


def raw_file(rig, what) -> Path:
    raw = ROOT / rig["files"]["runs"] / f"{datetime.now():%Y%m%d_%H%M%S}_{what}.json"
    raw.parent.mkdir(exist_ok=True)
    return raw


def arm(rig, task_name):
    from gso101.skills import Robot
    remote, info, limits, path = moving_arm(rig)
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
    places, raw = [], raw_file(rig, "arm_cal")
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


def far(rig, task_name, anyway=False, hand=False):
    """hand: only look again where the leaning hand really is, without the cube; the rest stays as measured."""
    from gso101.skills import Robot
    remote, info, limits, path = moving_arm(rig)
    if not info["real"]:                            # the simulated bench is clamped down
        rig["workspace"]["far_mm"] = rig["workspace"].get("far_mm") or 420.0
        remote.scene((560, 260, 0) if hand else (235, 70, 15), (560, -250))
    if (rig["workspace"].get("far_mm") or 0) < max(p[0] for p in far_cal.PLACES):
        raise SystemExit(f"this is for the farther reach: clamp the base down, then set workspace: far_mm: 420 in {LOCAL_RIG} (README, Reaching farther)")
    table, task = Table.load(path), load_yaml(f"config/tasks/{task_name}.yaml")
    if "correction" not in table.report:
        raise SystemExit("calibrate near the arm first: python tools/calibrate.py arm")
    if hand and ("far" not in table.report or table.camera.warp is not None):
        raise SystemExit("the hand alone is not enough here, measure everything: python tools/calibrate.py far")
    table.camera.reach = None                                       # an earlier one is measured afresh, not added to
    if not hand:
        table.camera.warp = table.far_surface = None
    name = None if hand else task["goal"]["move"]
    spec, robot, raw = task["objects"].get(name), Robot(remote, rig, limits, table), raw_file(rig, "far_hand" if hand else "far_cal")
    robot.start()
    try:
        scene, at, others = far_cal.in_the_way(robot, name, spec)
        if others:
            img = far_cal.draw_reach(scene.image.copy(), table.camera, rig["workspace"]["far_mm"], [])
            for t in others:
                cv2.polylines(img, [np.round(t.high_from[1]).astype(np.int32)], True, (0, 0, 255), 3, cv2.LINE_AA)
            cv2.imwrite(str(raw.with_suffix(".jpg")), img)
            what = "; ".join(f"one about {np.hypot(*(t.xy - [far_cal.PAN_AXIS_X, 0])) / 10:.0f} cm away, {abs(t.xy[1]) / 10:.0f} cm to the {'left' if t.xy[1] > 0 else 'right'}" for t in others)
            print(f"{f'besides the {name} ' if name else ''}there is something within reach: {what} (outlined in red in runs/{raw.with_suffix('.jpg').name})")
            if not anyway:
                raise SystemExit("the hand goes over the whole area inside the orange line: take these away and run this again. If they are only marks on the desk, add --anyway")
        print("step 1: the open hand leans out low over the desk and the overhead camera looks where it really is. It touches nothing.")
        hands, touches, places = far_cal.collect_hands(robot, None if hand else at, folder=raw.with_suffix("")), [], []
        try:
            short = far_cal.use_hands(table, hands, rig["workspace"]["radius_mm"][1])
            print(f"  seen clearly in {short['pictures']} of {short['of']} pictures. At 35 cm the leaning hand is {short['short_mm']['right']} mm short of where the photo puts things on the right, {short['short_mm']['ahead']} straight ahead "
                  f"and {short['short_mm']['left']} on the left (single pictures differ from that by {short['left_mm'][0]} mm on average); from now on it reaches that much farther")
            if "note" in short:
                print("  note:", short["note"])
            if not hand:
                print("step 2: the leaning hand touches the desk lightly, first near the arm, then far out.")
                touches = far_cal.collect_touches(robot, at)
                far_cal.fit_height(touches)             # enough of them?
                print("step 3: put the cube down all over the reach and look.")
                far_cal.collect_places(robot, name, spec, out=places)
        finally:
            raw.write_text(json.dumps({"hands": hands, "touches": touches, "places": places}, indent=1))
        if hand:
            robot.rest()
            result = {**table.report["far"], "hand": short}
            table.report["far"] = result
        else:
            result = far_cal.apply(table, limits, touches, places, hands, rig["workspace"]["radius_mm"][1])
    except (SkillError, SafetyError, Unreachable, MotionFault) as exc:
        try:
            far_cal.put_away(robot)
        except (SkillError, SafetyError, Unreachable, MotionFault) as again:
            print(f"THE ARM IS STILL STRETCHED OUT ({again}). Do not leave it like that, the shoulder overheats: run  python -m gso101.service rest  or hold it and switch off the power")
        raise SystemExit(f"stopped: {exc}. The calibration is unchanged") from exc
    print(json.dumps(result["hand"] if hand else result, ensure_ascii=False))
    before, after = result["before_mm"][0], result["after_mm"][0]
    if not hand and (after if result["corrected"] else before) > GOOD_MM:
        raise SystemExit(f"error too large, the calibration is unchanged. Look at the raw data: {raw.name}")
    old = path.with_suffix(f".{datetime.now():%Y%m%d_%H%M%S}_before_far.json")
    shutil.copy2(path, old)
    if result["corrected"]:
        table.report.get("wrist", {}).pop("offset_mm", None)          # measured against the old photo conversion
    table.save(path)
    if not info["real"]:
        remote.scene((250, 80, 20), (235, -100))
    if hand:
        return print(f"passed | the old calibration is kept as {old.name}, raw data {raw.name}")
    print(f"passed: photo and arm {'differed by' if result['corrected'] else 'differ by only'} {before} mm on average"
          + (f", now {after} mm" if result["corrected"] else ", nothing to correct") + f" | the old calibration is kept as {old.name}, raw data {raw.name}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["check", "arm", "far"])
    p.add_argument("--task", default="cube_plate")
    p.add_argument("--anyway", action="store_true", help="far: go on although the picture shows something besides the cube (marks on the desk)")
    p.add_argument("--hand", action="store_true", help="far: only look again where the leaning hand really is, about 2 min, without the cube; needs an earlier complete one")
    a = p.parse_args()
    rig = load_rig()
    try:
        {"check": lambda: check(rig), "arm": lambda: arm(rig, a.task), "far": lambda: far(rig, a.task, a.anyway, a.hand)}[a.what]()
    except CalibrationError as exc:
        raise SystemExit(f"calibration failed: {exc}")
    except (HardwareProblem, MissingSetting) as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    main()
