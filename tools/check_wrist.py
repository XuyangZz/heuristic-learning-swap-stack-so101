"""Check whether the wrist camera has moved, and recalibrate it if it has.

If grasps are always off to one side, or ring stacking keeps saying the peg is not in the ring, the wrist camera has
probably been bumped or pulled by its cable. Stand the task 3 peg and rings within reach, start the service with
motion allowed, then run:

  python tools/check_wrist.py            look around and report the average error, change nothing
  python tools/check_wrist.py --save     if the error is large, save the new calibration into config/table.json
                                         (the old file is renamed and kept)

It also prints how far the wrist camera sees things from where the overhead photo puts them. No mounting of the wrist
camera explains that part; if it is more than a few mm, run task 3's --practice aim afterwards.

The arm only moves high above the table, never down; about 1.5 min.
"""
import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gso101.config import NOMINAL_CALIBRATION, MissingSetting, joint_limits, load_calibration, load_rig, load_yaml, setting, sim_rig, table_path  # noqa: E402
from gso101.service import RemoteArm  # noqa: E402
from gso101.skills import Robot, SkillError  # noqa: E402
from gso101.stack import Stacker  # noqa: E402
from gso101.table import Table  # noqa: E402
from gso101.wrist_cal import fit, record  # noqa: E402

ENOUGH = 1.5            # below this average error (mm) nothing needs changing
APART = 3.0             # overhead photo and arm further apart than this (mm) can spoil a grip


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--save", action="store_true", help="save the new calibration if the error is large")
    a = p.parse_args()
    arm = RemoteArm()
    real = arm.info()["real"]                                   # a simulated service works too, with the simulation's own settings
    rig = load_rig() if real else sim_rig()
    if not rig["cameras"]["wrist"].get("hand_eye"):
        raise SystemExit("calibrate the wrist camera first: python tools/calibrate_wrist.py")
    path = table_path(rig, real)
    if not path.exists():
        raise SystemExit("calibrate the overhead camera and the arm first (README steps 5 and 6)")
    table = Table.load(path)
    try:
        calibration = load_calibration(setting(rig, "follower.calibration")) if real else NOMINAL_CALIBRATION
    except MissingSetting as exc:
        raise SystemExit(str(exc))
    robot = Robot(arm, rig, joint_limits(calibration, rig["arm"]["plan_margin_deg"]), table)
    hand = Stacker(robot, load_yaml("config/tasks/ring_stack.yaml"), print)
    robot.start()
    eye = {**rig["cameras"]["wrist"]["hand_eye"], **table.wrist}
    try:
        rows = record(hand)
        new, stats = fit(rows, eye)
    except SkillError as exc:                                   # not enough to see: say so, and fold the arm if it can
        hand.rest()
        raise SystemExit(str(exc))
    print(f"average error now {stats['before_mm']} mm; after recalibration {stats['after_mm']} mm ({stats['clear']}/{stats['views']} views were clear)")
    forward, left = stats["offset_mm"]
    print(f"on average the wrist camera sees things {forward:+.1f} mm forward and {left:+.1f} mm left of where the overhead photo puts them")
    if np.hypot(forward, left) > APART:
        print(f"more than {APART:.0f} mm: after this, run  python run.py --task ring_stack --practice aim")
    hand.rest()
    if stats["before_mm"] < ENOUGH or stats["after_mm"] > 0.6 * stats["before_mm"]:
        print("no change needed" if stats["before_mm"] < ENOUGH else "recalibrating does not help much, not changing. Check whether the camera or its lens is loose")
        return
    if not a.save:
        print("run again with --save to store it as the new calibration")
        return
    old = path.with_suffix(f".{datetime.now():%Y%m%d_%H%M%S}_before_wrist.json")
    shutil.copy2(path, old)
    table.wrist, table.report["wrist"] = new, {"time": datetime.now().isoformat(timespec="seconds"), **stats}
    table.save(path)
    learned = path.with_name("wrist_learned.json")                  # the left-right offset learned with the old calibration must not be reused
    if learned.exists():
        learned.unlink()
    print(f"saved; the old one is kept as {old.name}")


if __name__ == "__main__":
    main()
