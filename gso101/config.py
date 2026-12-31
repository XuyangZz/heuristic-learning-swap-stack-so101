"""Load the rig configuration and the servo calibration.

Settings come in two layers. config/rig.yaml holds what every rig shares and is committed. What differs from one rig to
the next (serial port, camera devices, calibration file, where the cameras are mounted) goes into
config/rig.local.yaml, which you write yourself (start from config/rig.example.yaml) and git ignores.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
JOINTS = (*ARM, "gripper")
LOCAL_RIG = "config/rig.local.yaml"
WRIST_CAMERA = "config/wrist_camera.json"      # written by tools/calibrate_wrist.py


class MissingSetting(RuntimeError):
    """A setting that every rig has to provide has not been provided."""


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a valid config file")
    return data


def merge(base: dict, over: dict) -> dict:
    """over on top of base, dictionary by dictionary; lists and single values are replaced."""
    out = dict(base)
    for key, value in over.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def load_rig(path: str | Path = "config/rig.yaml", local: bool = True) -> dict:
    """The shared settings; with local, the wrist camera calibration and then your rig.local.yaml on top of them."""
    rig = load_yaml(path)
    if local:
        if (ROOT / WRIST_CAMERA).exists():
            eye = json.loads((ROOT / WRIST_CAMERA).read_text(encoding="utf-8"))["hand_eye"]
            rig = merge(rig, {"cameras": {"wrist": {"hand_eye": eye}}})
        if (ROOT / LOCAL_RIG).exists():
            rig = merge(rig, load_yaml(LOCAL_RIG))
    return rig


def sizes_measured(task_name: str, task: dict, rig: dict) -> bool:
    """Whether the sizes of this task's objects were measured: measured: true in the task file, or the task named under
    measured_tasks in rig.local.yaml (when your parts have the very sizes in the file, the committed file can stay as is)."""
    return bool(task.get("measured", True)) or task_name in rig.get("measured_tasks", [])


def wrist_checked(task: dict, rig: dict) -> bool:
    """Whether the wrist camera's cable is long enough with the wrist turned to -90 degrees: wrist_checked: true in the task file or in rig.local.yaml."""
    return bool(task.get("wrist_checked") or rig.get("wrist_checked"))


def sim_rig() -> dict:
    """What the simulator and the tests use, whatever your local files say: the shared settings with the reference
    wrist camera mounted."""
    rig = load_rig(local=False)
    wrist = rig["cameras"]["wrist"]
    wrist["hand_eye"] = dict(wrist["reference_hand_eye"])
    return rig


def wrist_mount(rig: dict) -> dict:
    """Where the wrist camera sits on the gripper, for keeping it from running into things: the calibrated values if
    there are any, else the reference mounting."""
    wrist = rig["cameras"]["wrist"]
    return wrist.get("hand_eye") or wrist["reference_hand_eye"]


def setting(rig: dict, dotted: str):
    """A setting every rig has to provide itself, such as "follower.port"."""
    node = rig
    for key in dotted.split("."):
        node = node.get(key) if isinstance(node, dict) else None
        if node in (None, ""):
            raise MissingSetting(f"{dotted} is not set: copy config/rig.example.yaml to {LOCAL_RIG} and fill it in (see the README)")
    return node


def table_path(rig: dict, real: bool = True) -> Path:
    """Where the calibration result lives. Simulation and the real arm keep separate files so they never overwrite each other."""
    return ROOT / (rig["files"]["table"] if real else "runs/sim_table.json")


def load_calibration(path: str | Path) -> dict:
    """Load the follower arm calibration. Only the structure is checked here; real.py compares it with the values
    stored in the servos before the arm is powered.

    range_max above 4095 can be normal and must not be treated as an error.
    """
    data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if set(data) != set(JOINTS):
        raise ValueError(f"{path} is not a six-joint SO-101 calibration")
    for i, name in enumerate(JOINTS, 1):
        c = data[name]
        if c["id"] != i or c["drive_mode"] != 0 or not c["range_min"] < c["range_max"]:
            raise ValueError(f"{path}: wrong id, drive mode or range for {name}")
    return data


def joint_limits(calibration: dict, margin_deg: float) -> np.ndarray:
    """Usable range of the five arm joints in degrees, shape (5, 2). 0 deg is the middle of the calibrated travel."""
    half = [(calibration[n]["range_max"] - calibration[n]["range_min"]) / 2 * 360 / 4095 for n in ARM]
    half = np.asarray(half) - margin_deg
    return np.stack([-half, half], axis=1)


# Calibrated travel of one SO-101 follower, used by the simulator and the offline tests, and by tools/preflight.py to spot
# a calibration that looks odd. A real arm computes its limits from its own calibration file.
NOMINAL_CALIBRATION = {
    "shoulder_pan": {"id": 1, "drive_mode": 0, "homing_offset": -400, "range_min": 753, "range_max": 3307},
    "shoulder_lift": {"id": 2, "drive_mode": 0, "homing_offset": 734, "range_min": 874, "range_max": 3257},
    "elbow_flex": {"id": 3, "drive_mode": 0, "homing_offset": -1443, "range_min": 1939, "range_max": 4152},
    "wrist_flex": {"id": 4, "drive_mode": 0, "homing_offset": -71, "range_min": 852, "range_max": 3080},
    "wrist_roll": {"id": 5, "drive_mode": 0, "homing_offset": -167, "range_min": 0, "range_max": 4095},
    "gripper": {"id": 6, "drive_mode": 0, "homing_offset": -580, "range_min": 1467, "range_max": 2946},
}
