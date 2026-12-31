"""Long-running service: it alone owns the serial port and the cameras, and keeps holding the arm.

Task programs are separate processes that send commands over a local socket. So when you change code, or a program
crashes or exits, the arm stays held and does not fall.

  python -m gso101.service run --real              read only: joints, temperatures, pictures; no torque
  python -m gso101.service run --real --motion     allow motion (only with a person present and the power in reach)
  python -m gso101.service run --sim               simulation
  python -m gso101.service status | hold | rest | release | stop
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
from datetime import datetime
from multiprocessing.connection import Client, Listener

import cv2
import numpy as np

from .config import NOMINAL_CALIBRATION, ROOT, MissingSetting, joint_limits, load_calibration, load_rig, setting, sim_rig, table_path
from .motion import Executor, MotionFault, MoveResult

SOCKET = str(ROOT / "runs" / "arm.sock")
CALLS = {"state", "follow", "settle", "glide", "reach", "grip", "regrip", "relax", "comply", "hold", "frame", "jpeg", "now", "idle", "health", "release", "stop", "info", "scene", "trail", "log"}


class Service:
    def __init__(self, rig: dict, backend, limits, motion: bool):
        self.rig, self.backend, self.motion = rig, backend, motion
        self.arm = Executor(backend, rig, limits, threaded=motion)
        self._quit = threading.Event()

    # ---- methods that can be called remotely ----
    def info(self):
        return {"motion": self.motion, "real": hasattr(self.backend, "bus"), "pid": os.getpid()}

    def state(self):
        if not self.motion:                 # read-only mode has no control loop, so read every time
            m = np.asarray(self.backend.read()).tolist()
            return {"measured": m, "ref": m, "droop": [0.0] * 5, "busy": False, "error": None}
        return self.arm.state()

    def _need_motion(self):
        if not self.motion:
            raise RuntimeError("the service was started read-only, it cannot move the arm")
        if getattr(self.backend, "warning", None):
            raise MotionFault(self.backend.warning)

    def follow(self, *a):
        self._need_motion()
        return self.arm.follow(*a)

    def settle(self, *a):
        self._need_motion()
        return self.arm.settle(*a)

    def glide(self, *a):
        self._need_motion()
        return self.arm.glide(*a)

    def reach(self, *a):
        self._need_motion()
        return self.arm.reach(*a)

    def grip(self, *a):
        self._need_motion()
        return self.arm.grip(*a)

    def relax(self):
        self._need_motion()
        self.arm.relax()

    def comply(self):
        self._need_motion()
        self.arm.comply()

    def regrip(self):
        self._need_motion()
        self.arm.regrip()

    def hold(self):
        self.arm.hold()

    def frame(self, name):
        return self.backend.frame(name)

    def jpeg(self, name):
        """Compressed picture for recording: over ten times smaller than the raw one, and it does not keep the arm control thread busy."""
        image, stamp = self.backend.frame(name)
        return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes(), stamp

    def now(self):
        return self.backend.now()

    def idle(self, seconds):
        self.arm.idle(seconds) if self.motion else self._quit.wait(seconds)

    def trail(self, since):
        return self.arm.trail(since)

    def log(self, since):
        return self.arm.log(since)

    def health(self):
        return self.backend.health() if hasattr(self.backend, "health") else {}

    def scene(self, cube, plate):
        """Only meaningful in simulation: put the cube and the plate somewhere else."""
        if not hasattr(self.backend, "set_cube"):
            raise RuntimeError("the real arm does not support this command")
        with self.backend._lock:
            self.backend.set_cube(*cube)
            self.backend.set_plate(*plate)

    def release(self, force=False):
        """Release the servos. Only allowed at the rest pose by default, otherwise the arm would drop."""
        off = np.abs(np.asarray(self.state()["measured"][:5]) - self.rig["arm"]["rest_deg"]).max()
        if off > 8 and not force:
            raise RuntimeError(f"not at the rest pose (off by up to {off:.0f} deg), releasing would drop the arm. Go to rest first, or hold the arm and add --force")
        self.arm.close()
        self.motion = False
        if hasattr(self.backend, "release"):
            self.backend.release()

    def stop(self):
        if self.motion and hasattr(self.backend, "bus"):
            raise RuntimeError("the servos still have torque. Run release first, then stop the service")
        self._quit.set()

    # ---- communication ----
    def _serve(self, conn):
        with conn:
            while not self._quit.is_set():
                try:
                    name, args = conn.recv()
                except (EOFError, OSError):
                    return
                try:
                    if name not in CALLS:
                        raise ValueError(f"no such command {name}")
                    conn.send(("ok", getattr(self, name)(*args)))
                except Exception as exc:
                    if isinstance(exc, MotionFault):
                        self._keep_log()
                    conn.send(("error", type(exc).__name__, str(exc)))

    def _keep_log(self):
        """After a fault, keep what the joints did in the last minutes (runs/fault_<time>.npy, see Executor.log). A film alone does not show why."""
        try:
            path = ROOT / "runs" / f"fault_{datetime.now():%Y%m%d_%H%M%S}.npy"
            np.save(path, self.arm.log(0.0))
            print(f"motion fault; what the joints did is in {path.name}", flush=True)
        except Exception as exc:                # keeping a record must never get in the way
            print(f"could not keep the record of a fault: {exc}", flush=True)

    def run(self, path=SOCKET):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path):
            try:
                Client(path, "AF_UNIX").close()
            except OSError:
                os.unlink(path)                 # left over from an abnormal exit
            else:
                raise SystemExit("the service is already running")
        old = os.umask(0o177)                   # only this user can connect
        try:
            listener = Listener(path, "AF_UNIX")
        finally:
            os.umask(old)

        def accept():
            while not self._quit.is_set():
                try:
                    threading.Thread(target=self._serve, args=(listener.accept(),), daemon=True).start()
                except OSError:
                    return

        threading.Thread(target=accept, daemon=True).start()
        try:
            while not self._quit.wait(0.5):
                pass
        finally:
            listener.close()
            if os.path.exists(path):
                os.unlink(path)
            self.arm.close()
            self.backend.close()


class RemoteArm:
    """Stands in for the executor inside task programs, with exactly the same interface."""

    def __init__(self, path=SOCKET):
        try:
            self._conn = Client(path, "AF_UNIX")
        except OSError as exc:
            raise SystemExit("the arm service is not running. Start it first: python -m gso101.service run ...") from exc
        self._lock = threading.Lock()

    def _call(self, name, *args):
        with self._lock:
            self._conn.send((name, args))
            reply = self._conn.recv()
        if reply[0] == "ok":
            return reply[1]
        raise (MotionFault if reply[1] == "MotionFault" else RuntimeError)(reply[2])

    def follow(self, path_deg, speed_scale=1.0, contact=0.0, gentle=False, tol_deg=None, stall_deg=0.0, press=None) -> MoveResult:
        return self._call("follow", np.asarray(path_deg, float), float(speed_scale), float(contact), bool(gentle), tol_deg, float(stall_deg), press)

    def settle(self, joints_deg, tol_deg=0.13, seconds=3.0, most_deg=5.0) -> MoveResult:
        return self._call("settle", np.asarray(joints_deg, float), float(tol_deg), float(seconds), float(most_deg))

    def glide(self, path_deg, speed_scale=0.2, firm=2.2, press=None, feel=None, tight=()) -> MoveResult:
        return self._call("glide", np.asarray(path_deg, float), float(speed_scale), float(firm), press, feel, tuple(tight))

    def reach(self, path_deg, speed_scale=0.5, firm=3.5) -> MoveResult:
        return self._call("reach", np.asarray(path_deg, float), float(speed_scale), float(firm))

    def grip(self, target_pct, speed_scale=1.0) -> MoveResult:
        return self._call("grip", float(target_pct), float(speed_scale))

    def __getattr__(self, name):
        if name not in CALLS:
            raise AttributeError(name)
        return lambda *a: self._call(name, *a)

    def close(self):
        self._conn.close()


def main():
    p = argparse.ArgumentParser(description="long-running arm service")
    p.add_argument("action", choices=["run", "status", "hold", "rest", "release", "stop"])
    p.add_argument("--real", action="store_true")
    p.add_argument("--sim", action="store_true")
    p.add_argument("--motion", action="store_true", help="allow torque and motion. Someone must be present and able to cut the power")
    p.add_argument("--fast", action="store_true", help="do not run the simulation in real time (for tests)")
    p.add_argument("--force", action="store_true", help="release without checking for the rest pose: hold the arm first")
    a = p.parse_args()
    rig = load_rig()
    if a.action == "run":
        if a.real == a.sim:
            p.error("run needs either --real or --sim")
        if a.real:
            from .real import HardwareProblem, RealBackend
            try:
                cal = load_calibration(setting(rig, "follower.calibration"))
                backend, motion = RealBackend(rig, a.motion), a.motion
            except (HardwareProblem, MissingSetting) as exc:
                raise SystemExit(str(exc)) from exc
        else:
            from sim.rehearse import bench_world
            rig, cal, motion = sim_rig(), NOMINAL_CALIBRATION, True
            backend = bench_world(table_path(rig, real=False), realtime=not a.fast)
        service = Service(rig, backend, joint_limits(cal, rig["arm"]["drive_margin_deg"]), motion)
        # if the terminal closes or the process is asked to quit, do NOT release the servos: the arm stays put for a person to handle
        for s in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(s, lambda *_: service._quit.set())
        print(f"service started ({'real' if a.real else 'sim'}, {'motion allowed' if motion else 'read only'}), PID {os.getpid()}", flush=True)
        try:
            service.run()
        except KeyboardInterrupt:
            pass
        if a.real and motion and backend._torque:
            print("warning: the servos still have torque. Hold the arm and switch off the power, or start the service again and release.", file=sys.stderr)
        return
    arm = RemoteArm()
    if a.action == "status":
        s = arm.state()
        print("info", arm.info())
        print("joints", [round(v, 1) for v in s["measured"]], "| busy" if s["busy"] else "| idle", f"| fault {s['error']}" if s["error"] else "")
        print("health", arm.health())
    elif a.action == "rest":
        from .camera_cal import rough_camera
        from .skills import Robot
        from .table import Table
        real = arm.info()["real"]
        limits = joint_limits(load_calibration(setting(rig, "follower.calibration")) if real else NOMINAL_CALIBRATION, rig["arm"]["plan_margin_deg"])
        path = table_path(rig, real)
        Robot(arm, rig, limits, Table.load(path) if path.exists() else Table(rough_camera(rig))).rest()          # before the first calibration too
        print("back at the rest pose")
    elif a.action == "release":
        arm.release(a.force)
        print("servos released")
    else:
        getattr(arm, a.action)()
        print({"hold": "holding the current position", "stop": "service stopped"}[a.action])


if __name__ == "__main__":
    main()
