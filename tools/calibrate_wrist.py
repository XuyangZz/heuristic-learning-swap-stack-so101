"""Calibrate your wrist camera (lens, and place on the gripper) with the same A4 sheet as the overhead camera.

  python -m gso101.service run --real --motion     in one terminal
  python tools/calibrate_wrist.py                  in another; the arm moves, stay next to the power switch

Do this after tools/calibrate.py arm. Lay the sheet flat on the desk straight ahead, where the front sheet of
tools/guide.py went. The arm hovers over it at many poses, turned and tilted, the fingertips staying at least 55 mm above the desk,
and photographs it (a few minutes); the result goes to config/wrist_camera.json, which the tasks pick up.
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
from gso101.safety import SafetyError          # noqa: E402
from gso101.service import RemoteArm          # noqa: E402
from gso101.skills import Robot, SkillError          # noqa: E402
from gso101.table import Table          # noqa: E402
from gso101.wrist import WristCam          # noqa: E402

GOOD_PX = 4.0           # a larger error usually means the sheet moved or was not flat, or a calibration before this one is off


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.parse_args()
    rig, arm = load_rig(), RemoteArm()
    info = arm.info()
    if not info["real"]:
        raise SystemExit("the running service is a simulation; this calibrates a real wrist camera")
    if not info["motion"]:
        raise SystemExit("the arm service is read-only; start it with --motion")
    path = table_path(rig, True)
    if not path.exists() or "correction" not in Table.load(path).report:
        raise SystemExit("calibrate the overhead camera and the arm first (tools/guide.py, tools/find_base.py, tools/calibrate.py arm)")
    try:
        limits = joint_limits(load_calibration(setting(rig, "follower.calibration")), rig["arm"]["plan_margin_deg"])
    except MissingSetting as exc:
        raise SystemExit(str(exc))
    table = Table.load(path)
    robot = Robot(arm, rig, limits, table)
    input("Lay the A4 sheet flat on the desk straight ahead of the arm (text edge towards the arm), clear the space around it, then press Enter: the arm starts moving. ")
    try:
        robot.start()
        views = hand_eye.record(robot)
        robot.rest()
        eye, report = hand_eye.fit(views, robot.env.surface.z)
        straight = [view for view in views if view[5] == 0]
        if report["error_px"] > GOOD_PX and len(straight) >= hand_eye.MIN_VIEWS:
            print(f"all pictures together: error {report['error_px']} px. Turning the wrist probably pulls on the camera cable and "
                  "bends the camera a little; solving again from the pictures with the wrist straight")
            eye, report = hand_eye.fit(straight, robot.env.surface.z)
    except (SkillError, SafetyError) as exc:
        raise SystemExit(f"stopped: {exc}")
    print(f"{report['views']} views, error {report['error_px']} px (median {report['median_px']} px)")

    folder = ROOT / rig["files"]["runs"] / f"{datetime.now():%Y%m%d_%H%M%S}_wrist_camera"
    folder.mkdir(parents=True)
    for i, view in enumerate(views):
        cv2.imwrite(str(folder / f"view_{i:02d}.jpg"), view[4])
    raw = [{"at_mm": p.tolist(), "rotation": r.tolist(), "board_mm": board.tolist(), "px": px.tolist(), "turn_deg": turn}
           for p, r, board, px, _, turn in views]
    (folder / "views.json").write_text(json.dumps(raw), encoding="utf-8")      # with this it can be solved again without moving the arm
    shown = next((view for view in views if view[5] == 0), views[0])[4].copy()
    cam = WristCam(eye)
    cv2.polylines(shown, [np.round(f).astype(np.int32) for f in cam.fingers], True, (0, 140, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(folder / "fingers.jpg"), shown)
    (folder / "result.json").write_text(json.dumps({"hand_eye": eye, **report}, indent=1), encoding="utf-8")
    if report["error_px"] > GOOD_PX:
        raise SystemExit(f"error above {GOOD_PX} px, not saved. Check that the sheet lay flat and did not move; the pictures are in {folder}")

    (ROOT / WRIST_CAMERA).write_text(json.dumps({"hand_eye": eye, "time": datetime.now().isoformat(timespec="seconds"), **report}, indent=1), encoding="utf-8")
    if table.wrist:                  # the desk correction of tools/check_wrist.py belongs to the old mounting
        shutil.copy2(path, path.with_suffix(f".{datetime.now():%Y%m%d_%H%M%S}_before_wrist.json"))
        table.wrist, table.report = {}, {k: v for k, v in table.report.items() if k != "wrist"}
        table.save(path)
    print(f"saved to {WRIST_CAMERA}. Check {folder / 'fingers.jpg'}: the orange shapes should lie on the two fingers.")
    if (ROOT / LOCAL_RIG).exists() and (load_yaml(LOCAL_RIG).get("cameras") or {}).get("wrist", {}).get("hand_eye"):
        print(f"note: {LOCAL_RIG} sets cameras.wrist.hand_eye, which overrides this result. Remove it to use the new one.")


if __name__ == "__main__":
    main()
