"""The arm calibrates the overhead camera by itself: no sheet, no cube, no tape measure.

  python -m gso101.service run --real --motion     in one terminal
  python tools/self_calibrate.py                   in another; the arm moves, stay next to the power switch

It moves through a dozen poses in the air while the overhead camera watches, and works out from the outline of the arm
where the camera is; then the open hand poses close to the bare desk, for the last few millimetres. The first time it
measures everything, the joint zeros and the height of the desk too, for which the closed fingers touch the desk lightly
in a few places (about 5 min); that replaces README steps 5 and 6. Later, after the camera or the base was moved, it only
finds the camera again (about 3 min, nothing is touched): the joints have not changed, and the calibration of the wrist
camera stays valid.

Before: the green mat under everything, nothing taller than 4 cm within 35 cm of the base, nobody's hands in the picture.
Lower things may stay; it goes down to the desk only where there is nothing, but it needs some free desk for that.

  --all          measure everything again: after the arm was repaired or calibrated again with LeRobot, or on another desk
  --check        does not move: is the calibration still right? Looks at the outline of the arm in one photo (a read-only
                 service is enough)
  --again DIR    work it out again from the pictures of an earlier run, without the arm
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gso101.config import ARM, NOMINAL_CALIBRATION, ROOT, MissingSetting, joint_limits, load_calibration, load_rig, setting, sim_rig, table_path          # noqa: E402   import this first, it sets MUJOCO_GL
import cv2          # noqa: E402
import numpy as np          # noqa: E402

from gso101 import outline, self_cal          # noqa: E402
from gso101.motion import MotionFault          # noqa: E402
from gso101.safety import SafetyError          # noqa: E402
from gso101.service import RemoteArm          # noqa: E402
from gso101.skills import SkillError          # noqa: E402
from gso101.table import Table          # noqa: E402

SHOTS = "shots.json"


def joints_changed(table: Table, calibration: dict) -> bool:
    """Whether LeRobot's calibration of the arm is another one than when the joint zeros were measured. Unknown counts as no."""
    then = table.report.get("follower")
    return then is not None and then != fingerprint(calibration)


def fingerprint(calibration: dict) -> list:
    return [[calibration[n][k] for k in ("homing_offset", "range_min", "range_max")] for n in ARM]


def keep(folder: Path, shots, touches, old: Path | None) -> None:
    """Everything needed to work it out again later."""
    folder.mkdir(parents=True, exist_ok=True)
    for i, image in enumerate(shots.images):
        cv2.imwrite(str(folder / f"{i:02d}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    (folder / SHOTS).write_text(json.dumps({"readings": np.round(shots.readings, 3).tolist(), "touches": touches, "old_table": old.name if old else None}, indent=1), encoding="utf-8")
    if old:
        (folder / "old_table.json").write_bytes(old.read_bytes())


def load(folder: Path):
    raw = json.loads((folder / SHOTS).read_text(encoding="utf-8"))
    readings = np.array(raw["readings"], float)
    images = [cv2.imread(str(folder / f"{i:02d}.jpg")) for i in range(len(readings))]
    old = folder / "old_table.json"
    return outline.Shots(images, readings[:, :5], readings[:, 5]), raw["touches"], Table.load(old) if old.exists() else None


def picture(result, folder: Path) -> Path:
    """Four of the pictures with the outline the program found, for a person to look at."""
    shape, n = outline.ArmShape(result.shots.size), len(result.shots)
    try:
        tiles = [cv2.resize(outline.draw(shape, result.shots, i, result.fit), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA) for i in np.linspace(0, n - 1, 4).astype(int)]
    finally:
        shape.close()
    path = folder / "outline.jpg"
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
    return path


def finish(result, folder: Path, path: Path | None) -> None:
    r, cam = result.report, result.table.camera
    (folder / "result.json").write_text(json.dumps({**r, "problem": result.problem, "camera_mm": np.round(cam.centre, 1).tolist(), "zero_deg": np.round(result.table.zero, 2).tolist()}, indent=1), encoding="utf-8")
    print(f"camera {cam.centre[2]:.0f} mm above the desk, {cam.centre[0]:.0f} mm forward and {cam.centre[1]:+.0f} mm left of the arm; outline {r['error_px']} px off, {r['matched']:.0%} of it on an edge")
    if r["touch_error_mm"]:
        print(f"light touches: {r['touch_error_mm'][0]} mm off on average, {r['touch_error_mm'][1]} at most")
    print(f"expected error of the fingers: {r['expected_mm'][0]} mm on average, {r['expected_mm'][1]} mm at most (from comparing two halves of the pictures)")
    drawn = picture(result, folder)
    print(f"look at {drawn.relative_to(ROOT) if drawn.is_relative_to(ROOT) else drawn}: the red line should run along the edges of the arm")
    if result.problem:
        raise SystemExit(f"NOT saved: {result.problem}")
    if result.note:
        print("note:", result.note)
    if path is None:
        result.table.save(folder / "table.json")
        print("passed. The calibration in use was not changed; this one is in table.json beside the pictures")
        return
    self_cal.save(result, path)
    print("passed, saved into the calibration file; the old one is kept")


def check(arm, rig, old) -> None:
    if old is None:
        raise SystemExit("not calibrated yet")
    state = arm.state()
    image, joints = arm.frame("top")[0], arm.state()["measured"]
    if np.abs(np.subtract(joints[:5], state["measured"][:5])).max() > 0.5:
        raise SystemExit("the arm is moving, try again when it stands still")
    g = rig["gripper"]
    seen = outline.moved(image, joints[:5], g["touch_deg"] + joints[5] / 100 * g["span_deg"], old)
    if not seen["clear"]:
        raise SystemExit(f"cannot tell: too little of the arm's outline shows in the photo ({seen['match']:.0%}). Fold the arm, clear away what covers it, and try again")
    if seen["moved"]:
        raise SystemExit(f"the calibration is out of date: the arm appears about {seen['mm']:.0f} mm from where it should ({seen['px']:.0f} px). The camera or the base was moved; run tools/self_calibrate.py")
    if "self" not in old.report:
        print(f"nothing has moved far: the arm appears {seen['mm']:.0f} mm from where it should. This calibration was made with the sheet, which leaves the arm up to 15 mm off up where it stands folded, "
              "so one photo cannot tell more. After tools/self_calibrate.py it can, to about 5 mm")
        return
    print(f"still right: the outline of the arm is where the calibration says ({seen['before']:.0%} of it on an edge)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--all", action="store_true", help="measure everything again, not only where the camera is")
    p.add_argument("--check", action="store_true", help="does not move: is the calibration still right?")
    p.add_argument("--again", type=Path, metavar="DIR", help="work it out again from an earlier run")
    p.add_argument("--yes", action="store_true", help="do not wait for Enter before moving")
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)          # whoever follows along in a log file sees every step at once
    if a.again:
        shots, touches, table = load(a.again)
        near = None
        if table is None and touches:
            near = self_cal.work_out(shots, [], None).fit
        return finish(self_cal.work_out(shots, touches, table, near=near), a.again, None)
    arm = RemoteArm()
    info = arm.info()
    rig = load_rig() if info["real"] else sim_rig()
    path = table_path(rig, info["real"])
    try:
        follower = load_calibration(setting(rig, "follower.calibration")) if info["real"] else NOMINAL_CALIBRATION
    except MissingSetting as exc:
        raise SystemExit(str(exc))
    limits = joint_limits(follower, rig["arm"]["plan_margin_deg"])
    old = Table.load(path) if path.exists() else None
    if a.check:
        return check(arm, rig, old)
    if not info["motion"]:
        raise SystemExit("the arm service is read-only; start it with --motion")
    done = old is not None and "correction" in old.report and not a.all
    if done and joints_changed(old, follower):
        print("LeRobot's calibration of the arm has changed since the last time: measuring everything again")
        done = False
    print("The arm will move by itself: about 1 min high above the desk, " + ("then 1.5 min close to it; it touches nothing." if done else "then it touches the desk lightly for about 1.5 min, then 1.5 min close to it."))
    if info["real"] and not a.yes:
        input("Nothing taller than 4 cm within 35 cm of the base, hands out of the picture, one of them at the power switch? Press Enter: the arm starts moving. ")
    folder = ROOT / rig["files"]["runs"] / f"{datetime.now():%Y%m%d_%H%M%S}_self_calibration"
    try:
        result = self_cal.calibrate(arm, rig, limits, old if done else None, seen=lambda shots, touches: keep(folder, shots, touches, path if done else None))
    except (SkillError, SafetyError, MotionFault) as exc:
        raise SystemExit(f"stopped: {exc}. The arm stays where it is; `python -m gso101.service rest` folds it")
    if not done:
        result.table.report["follower"] = fingerprint(follower)
    finish(result, folder, path)
    if done and result.table.wrist:
        print("the calibration of the wrist camera was kept")
    elif not done:
        print("next: README step 7 for the wrist camera (tasks 2, 3 and anything), or step 8 to run task 1")
    if rig["workspace"].get("far_mm"):
        print("before anything beyond 28 cm: tools/calibrate.py far" + (", because what was measured out there belongs to the old picture" if done else ""))
    if not info["real"] and hasattr(arm, "scene"):           # on a real desk you would now put the plate beside the cube; the simulator does it here
        arm.scene((250, 80, 20), (235, -100))
        print("simulation: the cube and the plate are on the desk, ready for run.py")


if __name__ == "__main__":
    main()
