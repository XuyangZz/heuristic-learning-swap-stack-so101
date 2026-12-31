"""Where on YOUR desk things may stand: drawn on a picture from your overhead camera, with what limits it. Nothing moves.

  python tools/range.py                 after the overhead camera is calibrated (README steps 5 and 6)
  python tools/range.py --photo x.jpg   draw on a stored picture instead of taking one
  python tools/range.py --sim           the simulated desk with the hand leaning out: no arm, camera or calibration needed

Green: the upright hand gets at it. Orange: only with the hand leaning out (workspace.far_mm). Red: the arm would reach it, but the
camera does not see a thing there whole, or the folded arm is in the way.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2          # noqa: E402

from gso101 import reach          # noqa: E402
from gso101.config import NOMINAL_CALIBRATION, ROOT, MissingSetting, joint_limits, load_calibration, load_rig, setting, table_path          # noqa: E402
from gso101.kinematics import PAN_AXIS_X          # noqa: E402
from gso101.table import Table          # noqa: E402


def report(cam, rig, turns_deg: float) -> list[str]:
    """The lines to print."""
    far, places = float(rig["workspace"].get("far_mm") or 0.0), reach.survey(cam, rig, turns_deg)
    near, end, left, right = reach.view_of(cam)
    all_, good = sum(p["cm2"] for p in places), sum(p["cm2"] for p in places if not p["why"])
    lost = Counter()
    for p in places:
        lost[p["why"]] += p["cm2"]
    out = [f"arm:     the base joint turns {turns_deg:.0f} degrees to each side; the hand gets at things to {reach.UPRIGHT / 10:.0f} cm upright" + (
               f", to {far / 10 - 1:.0f} cm leaning (workspace.far_mm)" if far else "; leaning farther out is off (README, Reaching farther)") + ", measured from the turning axis of the base",
           f"camera:  {cam.centre[2] / 10:.0f} cm above the desk, {(cam.centre[0] - PAN_AXIS_X) / 10:.0f} cm in front of the turning axis, {abs(cam.centre[1]) / 10:.0f} cm to the {'left' if cam.centre[1] >= 0 else 'right'}; "
           f"{cam.mm_per_px(*cam.to_table([[cam.size[0] / 2, cam.size[1] / 2]])[0]):.2f} mm per pixel",
           f"picture: shows the desk from {(near - PAN_AXIS_X) / 10:.0f} to {(end - PAN_AXIS_X) / 10:.0f} cm in front of the turning axis, {left / 10:.0f} cm to the left and {-right / 10:.0f} cm to the right"]
    rings = [r for r in (200.0, 300.0, 405.0) if r < max(far, reach.UPRIGHT)]
    out.append("sideways: " + "; ".join("{:.0f} cm out a thing is seen whole to {:.0f} degrees left and {:.0f} right".format(r / 10, *reach.sideways(places, r + 5.0)) for r in rings))
    out.append(f"usable:  {good:.0f} of the {all_:.0f} cm2 the arm reaches ({100 * good / all_:.0f} %)" + "".join(
        f"; {lost[k]:.0f} cm2 {text}" for k, text in (("picture", "outside the picture"), ("beside", "beside the base, looked at only with workspace.far_mm"), ("folded", "right in front of the folded hand"),
                                                      ("hidden", "hidden by the folded arm")) if lost[k] > 1))
    if lost["picture"] > 0.02 * all_:
        better = reach.better_place(cam, rig, turns_deg)
        if better:
            back, side, up = better
            how = [f"{up / 10:.0f} cm higher" if up else "", f"{abs(back) / 10:.0f} cm {'nearer to' if back > 0 else 'away from'} the arm" if back else "", f"{abs(side) / 10:.0f} cm to the {'left' if side > 0 else 'right'}" if side else ""]
            out.append(f"to see everything the arm reaches, hang the camera {', '.join(h for h in how if h)} (then calibrate again from step 5)")
        else:
            out.append("this lens does not show everything the arm reaches even 30 cm higher; a wider lens would")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--photo", help="draw on this picture instead of taking one")
    p.add_argument("--sim", action="store_true", help="the simulated desk, with the hand leaning out: nothing of yours is needed")
    a = p.parse_args()
    if a.sim:
        from tools.trials import desk
        robot, img = desk({"far_mm": 420.0})
        return draw(robot.rig, robot.cam, float(robot.kin.limits[0][1]), img)
    rig = load_rig()
    path = table_path(rig, True)
    if not path.exists():
        raise SystemExit("the overhead camera is not calibrated yet: tools/self_calibrate.py, or tools/guide.py (README steps 5 and 6)")
    cam = Table.load(path).camera
    try:
        turns = joint_limits(load_calibration(setting(rig, "follower.calibration")), rig["arm"]["plan_margin_deg"])[0]
    except (OSError, ValueError, MissingSetting):
        turns = joint_limits(NOMINAL_CALIBRATION, rig["arm"]["plan_margin_deg"])[0]
        print("note: your arm's calibration file was not found; assuming a usual SO-101 base joint")
    if a.photo:
        img = cv2.imread(a.photo)
        if img is None or (img.shape[1], img.shape[0]) != cam.size:
            raise SystemExit(f"{a.photo} is not a picture of {cam.size[0]}x{cam.size[1]} pixels")
    else:
        from tools.calibrate import desk_photo
        img = desk_photo(rig, cam)
    draw(rig, cam, float(turns[1]), img)


def draw(rig, cam, turns_deg: float, img) -> None:
    for line in report(cam, rig, turns_deg):
        print(line)
    out = ROOT / rig["files"]["runs"] / f"{datetime.now():%Y%m%d_%H%M%S}_range.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), reach.draw(img, cam, reach.survey(cam, rig, turns_deg), max(float(rig["workspace"].get("far_mm") or 0.0) - 10.0, reach.UPRIGHT)))
    print("drawn:  ", out)


if __name__ == "__main__":
    main()
