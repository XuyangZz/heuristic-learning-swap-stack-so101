"""Checks before powering the arm, and what is still missing. Read only. With --servos it opens the follower serial port
and reads registers, still without writing anything or enabling torque.

  python tools/preflight.py                     what is set up, and the next step for task 1
  python tools/preflight.py --task ring_stack   the same for another task: slot_swap, ring_stack, anything
  python tools/preflight.py --servos            also read the servos (arm powered; it does not move)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gso101.brain import BrainError, load_key          # noqa: E402
from gso101.config import ARM, LOCAL_RIG, NOMINAL_CALIBRATION, ROOT, MissingSetting, joint_limits, load_calibration, load_rig, load_yaml, setting, sizes_measured          # noqa: E402
from gso101.real import HardwareProblem, RealBackend, check_ports, in_use, outside_range          # noqa: E402

TRAVEL_DEG = 12.0       # a joint whose calibrated travel differs from a usual SO-101 by more than this is pointed out
TASKS = ("cube_plate", "slot_swap", "ring_stack", "anything")
WRIST = ("slot_swap", "ring_stack", "anything")        # tasks that need the wrist camera
failed = 0


def report(ok, name, detail=""):
    global failed
    failed += ok is False
    print({True: "[ ok ]", False: "[ FAIL ]", None: "[ note ]"}[ok], name, f"— {detail}" if detail else "")


def odd_travel(cal) -> list[str]:
    """Joints whose calibrated travel is unusual: often a joint that was not moved to both ends while calibrating."""
    span = lambda c, n: (c[n]["range_max"] - c[n]["range_min"]) * 360 / 4095
    return [f"{n} {span(cal, n):.0f} deg (usually about {span(NOMINAL_CALIBRATION, n):.0f})" for n in (*ARM, "gripper")
            if abs(span(cal, n) - span(NOMINAL_CALIBRATION, n)) > TRAVEL_DEG]


def rest_outside(cal, rig) -> list[str]:
    limits = joint_limits(cal, rig["arm"]["plan_margin_deg"])
    return [f"{n} {v:g} is outside {low:.0f}..{high:.0f}" for n, v, (low, high) in zip(ARM, rig["arm"]["rest_deg"], limits) if not low <= v <= high]


def next_step(task: str, have: dict) -> str:
    """The first thing still missing for this task, as a README step. have: see gather and main."""
    steps = [(have["linux"], "the real arm needs Linux; on this computer only the simulation runs (README, Try it in simulation)"),
             (have["settings"], "README step 2 if LeRobot has not set up the arm yet, then step 3: fill in config/rig.local.yaml"),
             (have["arm_file"], "README steps 2 and 3: the follower port and the LeRobot calibration file"),
             (have["top"], "README step 3: the overhead camera's path"),
             (task not in WRIST or have["wrist"], "README step 3: the wrist camera's path (this task needs it)"),
             (have["measured"].get(task, True), f"README step 4: measure your objects, then set measured: true in config/tasks/{task}.yaml"),
             (have["overhead"], "README step 5: calibrate the overhead camera (tools/guide.py, then tools/find_base.py), or let the arm do steps 5 and 6 itself (tools/self_calibrate.py; it moves)"),
             (have["arm"], "README step 6: calibrate the arm (it moves)"),
             (task not in WRIST or have["eye"], "README step 7: calibrate the wrist camera (it moves)"),
             (task != "ring_stack" or have["desk"], "README step 8, task 3: tools/check_wrist.py --save with the post and rings on the desk (it moves)"),
             (have.get("far", True), "README, Reaching farther: tools/calibrate.py far (it moves), because workspace.far_mm is set")]
    return next((what for ok, what in steps if not ok), "README step 8: run it, starting with --brain local")


def gather(rig) -> dict:
    """What can be told from the files alone."""
    measured = {t: sizes_measured(t, load_yaml(f"config/tasks/{t}.yaml"), rig) for t in TASKS}
    path = ROOT / rig["files"]["table"]
    r = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return {"linux": sys.platform.startswith("linux"), "settings": (ROOT / LOCAL_RIG).exists(), "measured": measured, "table": r,
            "overhead": r is not None, "arm": bool(r and r["report"].get("correction")), "desk": bool(r and r.get("wrist")),
            "eye": bool(rig["cameras"]["wrist"].get("hand_eye")), "far": not rig["workspace"].get("far_mm") or bool(r and r["report"].get("far"))}


def check_arm(rig):
    try:
        check_ports(rig)
        port, leader = rig["follower"]["port"], rig.get("leader_port")
        other = "" if not leader else f"; leader is {os.path.realpath(leader) if Path(leader).exists() else 'not connected'}"
        report(True, "follower port", f"currently {os.path.realpath(port)}{other}")
    except (HardwareProblem, MissingSetting) as exc:
        report(False, "follower port", str(exc))
    try:
        cal = load_calibration(setting(rig, "follower.calibration"))
    except (OSError, ValueError, MissingSetting) as exc:
        report(False, "follower calibration file", str(exc))
        return
    report(True, "follower calibration file", str(rig["follower"]["calibration"]))
    odd = odd_travel(cal)
    report(None if odd else True, "calibrated travel", "; ".join(odd) + ": if a joint was not moved to both ends, calibrate again with LeRobot" if odd else "as usual for an SO-101")
    out = rest_outside(cal, rig)
    report(not out, "rest pose", "; ".join(out) + ": change arm.rest_deg in config/rig.local.yaml" if out else "within your arm's range")


def check_cameras(rig):
    for name, c in rig["cameras"].items():
        if name == "wrist" and not c.get("path"):
            report(None, "wrist camera", "not configured: only task 1 runs fully without it")
            continue
        try:
            path = setting(rig, f"cameras.{name}.path")
        except MissingSetting as exc:
            report(False, f"{name} camera", str(exc))
            continue
        if not Path(path).exists():
            report(False, f"{name} camera", f"{path} not found")
            continue
        busy = in_use(path)
        try:
            modes = subprocess.run(["v4l2-ctl", "-d", path, "--list-formats-ext"], capture_output=True, text=True).stdout
            size = "" if f"{c['width']}x{c['height']}" in modes else f", does not support {c['width']}x{c['height']}"
        except FileNotFoundError:
            size = ""
            report(None, f"{name} camera resolution", "not checked: install v4l-utils to check it")
        report(not size and not busy, f"{name} camera", f"currently {os.path.realpath(path)}" + (f", in use by process {busy}" if busy else "") + size)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--servos", action="store_true")
    p.add_argument("--task", choices=TASKS, default="cube_plate")
    a = p.parse_args()
    rig = load_rig()
    have = gather(rig)
    if not have["linux"]:
        report(None, "computer", f"{sys.platform}: the real arm needs Linux (/dev/serial/by-id, /dev/v4l); only the simulation runs here")
    report(have["settings"], "your settings", LOCAL_RIG if have["settings"] else f"no {LOCAL_RIG}: copy config/rig.example.yaml there and fill it in")
    try:
        import rustypot          # noqa: F401
        report(True, "servo driver", "rustypot is installed")
    except ImportError as exc:
        report(False, "servo driver", f"{exc}; run `uv sync`")
    before = failed
    check_arm(rig)
    have["arm_file"], before = failed == before, failed
    check_cameras(rig)
    for name in ("top", "wrist"):
        path = rig["cameras"][name].get("path")
        have[name] = bool(path) and Path(path).exists()
    for t, done in have["measured"].items():
        if t != "anything":
            report(done or None, f"object sizes, {t}", "measured" if done else "not measured yet: the real arm refuses this task")
    r = have["table"]
    if r:
        report(have["arm"] or None, "overhead camera and arm calibration",
               f"{r['camera']['meta'].get('time', '?')}, {r['report'].get('correction', 'arm not calibrated yet (tools/calibrate.py arm)')}")
    else:
        report(None, "overhead camera and arm calibration", "not done yet (tools/guide.py, or tools/self_calibrate.py)")
    if rig["workspace"].get("far_mm"):
        far = r and r["report"].get("far")
        report(True if far else None, f"reach out to {rig['workspace']['far_mm']:.0f} mm", f"calibrated, {(far['after_mm'] if far['corrected'] else far['before_mm'])[0]} mm off on average" if far
               else "set, but not calibrated that far (tools/calibrate.py far)")
    eye = have["eye"]
    report(True if eye else None, "wrist camera calibration", "found" if eye else "none: the tasks run without wrist checks (tools/calibrate_wrist.py)")
    report(have["desk"] or None, "wrist camera's view of the desk", "calibrated" if have["desk"] else "not calibrated (tools/check_wrist.py --save): needed for task 3")
    try:
        load_key()
        report(True, "Gemini key", "configured")
    except BrainError as exc:
        report(None, "Gemini key", str(exc))
    if a.servos:
        try:
            b = RealBackend(rig, allow_motion=False)
            h = b.health()
            report(True, "servo registers", "calibration and settings match one by one")
            report(None if any(h["torque"].values()) else True, "servo torque", "some servos have torque on: " + str(h["torque"]) if any(h["torque"].values()) else "no servo has torque")
            report(True, "temperature / voltage", f"{h['temperature_c']} / {h['voltage_v']}")
            report(True, "joint readings", str([round(float(v), 1) for v in b.read()]))
            lost = outside_range(b.bus.raw_positions(), b.calibration)
            report(not lost, "joints within their calibrated range", "; ".join(lost) or "yes")
            b.close()
        except Exception as exc:
            report(False, "servo registers", f"{type(exc).__name__}: {exc}")
    print(f"\n{'all passed' if not failed else f'{failed} check(s) failed, fix them before going on'}")
    print(f"next for {a.task}: {next_step(a.task, have)}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
