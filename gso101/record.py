"""What a run was made with: the code version, the settings and the calibration, written into the run folder as run.json,
so that anyone can tell which code produced which result."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import ROOT

RECORDS = "results/"            # where scored trials are written: their own files do not count as changes to the code
PATHS = ("/dev/", "/home/", "/Users/")      # a setting naming one of these would say whose computer it was


def code_version(root: Path = ROOT) -> dict:
    """{"commit": hash, "changed": [files differing from that commit]}; both None without git.

    Commits that only add records are passed over: the one named is where the code last changed, so it can be looked up in the published history."""
    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=20)

    try:
        head, status = git("rev-parse", "HEAD"), git("status", "--porcelain")
    except (OSError, subprocess.TimeoutExpired):
        return {"commit": None, "changed": None}
    if head.returncode or status.returncode:
        return {"commit": None, "changed": None}
    files, commit = [line[3:] for line in status.stdout.splitlines()], head.stdout.strip()
    code = git("log", "-1", "--format=%H", "--", ".", f":(exclude){RECORDS}").stdout.strip()
    if code and git("diff", "--quiet", code, commit, "--", ".", f":(exclude){RECORDS}").returncode == 0:
        commit = code
    return {"commit": commit, "changed": [f for f in files if not f.startswith(RECORDS)]}


def _git(root: Path, *args) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return None if out.returncode else out.stdout


def changed_since(commit: str, root: Path = ROOT) -> list[str] | None:
    """Files of the code (records aside) that are not as they were in commit; None if that cannot be told."""
    diff = _git(root, "diff", "--name-only", commit, "--", ".", f":(exclude){RECORDS}")
    new = _git(root, "ls-files", "--others", "--exclude-standard", "--", ".", f":(exclude){RECORDS}")
    return None if diff is None or new is None else sorted({*diff.split(), *new.split()})


def committed(path, root: Path = ROOT) -> bool:
    """Whether the file is in the history exactly as it is now: what makes a test plan fixed in advance."""
    path = str(Path(path).resolve())
    return bool(_git(root, "log", "-1", "--format=%H", "--", path)) and _git(root, "status", "--porcelain", "--", path) == ""


def public(value):
    """The settings without device paths and serial ports."""
    if isinstance(value, dict):
        return {k: public(v) for k, v in value.items() if k not in ("port", "path", "calibration")}
    if isinstance(value, (list, tuple)):
        return [public(v) for v in value]
    if isinstance(value, str) and any(p in value for p in PATHS):
        return "(local path)"
    return value


def calibration(path) -> dict | None:
    """Enough to tell two calibrations apart, and when it was made."""
    path = Path(path)
    if not path.is_file():
        return None
    raw = path.read_bytes()
    data = json.loads(raw)
    return {"sha256": hashlib.sha256(raw).hexdigest(), "overhead_camera": data.get("camera", {}).get("meta", {}).get("time"),
            "arm": bool(data.get("report", {}).get("correction")), "wrist_desk_view": bool(data.get("wrist"))}


def describe(*, brain, rig: dict, task: dict, table=None, sim: bool = False, root: Path = ROOT, **more) -> dict:
    """table: the calibration file in use (None in simulation). more: anything else to keep, such as the trial number."""
    return {"time": datetime.now().isoformat(timespec="seconds"), "command": [Path(sys.argv[0]).name, *sys.argv[1:]],
            **code_version(root), "brain": getattr(brain, "name", None), "model": getattr(brain, "model", None),
            "simulated": sim, "python": platform.python_version(), "task": task, "rig": public(rig),
            "calibration": calibration(table) if table else None, **more}


def write(folder, **what) -> dict:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data = describe(**what)
    (folder / "run.json").write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return data


class Joints:
    """Keeps what every joint was told and what it did during a real run, joints.npz in the run folder: 50 rows a second, at most the last five minutes, columns as in motion.Executor.log
    with the time from the start of the run. The film shows that something shook or lashed out, this shows why. It never gets in the way of the run."""

    def __init__(self, arm, folder):
        self.arm, self.path, self.start = arm, Path(folder) / "joints.npz", None

    def __enter__(self):
        try:
            self.start = float(self.arm.now())
        except Exception:                               # a service from before this existed, say
            pass
        return self

    def __exit__(self, *exc):
        try:
            rows = np.array(self.arm.log(self.start))
            rows[:, 0] -= self.start
            np.savez_compressed(self.path, log=rows.astype(np.float32))
        except Exception as problem:
            print(f"  could not keep the record of the joints: {problem}")
        return False
