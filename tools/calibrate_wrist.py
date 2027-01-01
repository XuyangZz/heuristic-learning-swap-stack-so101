"""Calibrate your wrist camera (lens, and place on the gripper) with the same A4 sheet as the overhead camera.

  python -m gso101.service run --real --motion     in one terminal
  python tools/calibrate_wrist.py                  in another; the arm moves, stay next to the power switch

Do this after tools/calibrate.py arm. Lay the sheet flat on the desk straight ahead, where the front sheet of
tools/guide.py went, in full view of the overhead camera. The arm hovers over it at many poses, turned and tilted, the
fingertips staying at least 55 mm above the desk, and photographs it (a few minutes); the result goes to
config/wrist_camera.json, which the tasks pick up. It is saved only if the wrist camera then puts the sheet where the
overhead camera sees it.

  python tools/calibrate_wrist.py --again runs/<time>_wrist_camera       solve again from the pictures of an earlier run

This moves nothing. It is for after the arm's joints were calibrated anew, as long as neither camera has moved since.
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

from gso101 import hand_eye          # noqa: E402
from gso101.config import LOCAL_RIG, ROOT, WRIST_CAMERA, MissingSetting, joint_limits, load_calibration, load_rig, load_yaml, setting, table_path          # noqa: E402
from gso101.kinematics import Kinematics          # noqa: E402
from gso101.outline import ANY_ANGLE          # noqa: E402
from gso101.safety import SafetyError, Surface          # noqa: E402
from gso101.service import RemoteArm          # noqa: E402
from gso101.skills import Robot, SkillError          # noqa: E402
from gso101.table import Table          # noqa: E402
from gso101.wrist import TRUE_FINGERS_MM, WristCam          # noqa: E402


def photograph(rig, table) -> tuple[list[tuple], np.ndarray]:
    """Let the arm photograph the sheet. Returns its views and the overhead camera's picture from before it moved."""
    arm = RemoteArm()
    info = arm.info()
    if not info["real"]:
        raise SystemExit("the running service is a simulation; this calibrates a real wrist camera")
    if not info["motion"]:
        raise SystemExit("the arm service is read-only; start it with --motion")
    try:
        limits = joint_limits(load_calibration(setting(rig, "follower.calibration")), rig["arm"]["plan_margin_deg"])
    except MissingSetting as exc:
        raise SystemExit(str(exc))
    robot = Robot(arm, rig, limits, table)
    input("Lay the A4 sheet flat on the desk straight ahead of the arm (text edge towards the arm), clear the space around it, then press Enter: the arm starts moving. ")
    top = arm.frame("top")[0]
    sheet_from_above(top, table)                # before anything moves
    try:
        robot.start()
        views = hand_eye.record(robot)
        robot.rest()
    except (SkillError, SafetyError) as exc:
        raise SystemExit(f"stopped: {exc}")
    return views, top


def sheet_from_above(top, table) -> tuple[float, float, float]:
    seen = hand_eye.from_above(top, table.camera)
    if seen is None:
        raise SystemExit("the overhead camera does not see the sheet well enough: it must lie flat and in full view, without glare, and the folded arm must not cover it")
    return seen


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--again", type=Path, metavar="FOLDER", help="solve again from the pictures kept by an earlier run; the arm does not move")
    again = p.parse_args().again
    rig = load_rig()
    path = table_path(rig, True)
    if not path.exists() or "correction" not in Table.load(path).report:
        raise SystemExit("calibrate the overhead camera and the arm first (tools/guide.py, tools/find_base.py, tools/calibrate.py arm)")
    table = Table.load(path)
    if again:
        folder, name = again, "_again"
        if not (folder / "views.json").exists():
            raise SystemExit(f"no pictures of an earlier run in {folder}: give a folder like runs/<time>_wrist_camera")
        views, top = hand_eye.kept(folder, Kinematics(ANY_ANGLE, zero_deg=table.zero))
        if top is None:
            raise SystemExit(f"that run kept no picture from the overhead camera ({folder / 'top.jpg'}) to check the result against: photograph the sheet again, without --again")
    else:
        views, top = photograph(rig, table)
        folder, name = ROOT / rig["files"]["runs"] / f"{datetime.now():%Y%m%d_%H%M%S}_wrist_camera", ""
        folder.mkdir(parents=True)
        hand_eye.keep(folder, views, top)
    seen = sheet_from_above(top, table)
    try:
        eye, report = hand_eye.fit(views, Surface(table.surface, table.far_surface).z)
    except SkillError as exc:
        raise SystemExit(f"not saved: {exc}. The pictures are in {folder}")
    report["sheet_from_above"] = [round(c, 1) for c in seen]

    long, short = report["sheet_percent"]
    print(f"{report['views']} views. The corners are {report['error_px']} px off; the joints and the pictures disagree by {report['joints_off_mm']} mm and {report['joints_off_deg']} deg; the arm leans {report['arm_leans_deg']} deg sideways")
    print(f"measured with the arm, the sheet is {long} % of its true length and {short} % of its true width: the print and the arm's own millimetres together. It is allowed for")
    print(f"the wrist camera puts the sheet {np.hypot(*np.subtract(report['sheet_mm_deg'], seen)[:2]):.1f} mm from where the overhead camera sees it")
    shown = next((view for view in views if view[5] == 0), views[0])[4].copy()
    cam = WristCam(eye)
    cv2.polylines(shown, [np.round(cam.project(f)).astype(np.int32) for f in TRUE_FINGERS_MM], True, (0, 140, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(folder / f"fingers{name}.jpg"), shown)
    (folder / f"result{name}.json").write_text(json.dumps({"hand_eye": eye, **report}, indent=1), encoding="utf-8")
    if wrong := hand_eye.doubts(report, seen):
        raise SystemExit(f"not saved: {wrong}. The pictures are in {folder}")

    (ROOT / WRIST_CAMERA).write_text(json.dumps({"hand_eye": eye, "time": datetime.now().isoformat(timespec="seconds"), **report}, indent=1), encoding="utf-8")
    if table.wrist:                  # the desk correction of tools/check_wrist.py belongs to the old mounting
        shutil.copy2(path, path.with_suffix(f".{datetime.now():%Y%m%d_%H%M%S}_before_wrist.json"))
        table.wrist, table.report = {}, {k: v for k, v in table.report.items() if k != "wrist"}
        table.save(path)
    print(f"saved to {WRIST_CAMERA}. Check {folder / f'fingers{name}.jpg'}: the orange shapes should lie on the two fingers.")
    if (ROOT / LOCAL_RIG).exists() and (load_yaml(LOCAL_RIG).get("cameras") or {}).get("wrist", {}).get("hand_eye"):
        print(f"note: {LOCAL_RIG} sets cameras.wrist.hand_eye, which overrides this result. Remove it to use the new one.")


if __name__ == "__main__":
    main()
