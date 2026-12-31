"""Recording of real runs: the overhead and wrist cameras, 30 pictures per second, saved as top.mp4 and wrist.mp4.

run.py records real runs into the run's folder by itself. Pictures come from the arm service; both cameras start
together and are equally long. Recording is a separate process, so it does not slow the arm control; if it fails you
get a warning and the task goes on. It can also be used on its own:
  python -m gso101.film runs/some_folder        records until Ctrl+C
"""
from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import ROOT

FPS = 30
CAMERAS = {"top": "top", "wrist": "wrist"}
RETRY_S = 0.5                    # a camera that dropped out: ask for it again this often


def _ffmpeg(*args, **kw):
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", *map(str, args)], start_new_session=True, **kw)       # we finish it off ourselves on Ctrl+C


def _save(arm, name: str, path: Path, start: float, going) -> int:
    """Record one camera and return the number of pictures. Exactly 30 per second, repeating the last one when late, so
    playback runs at real speed. A camera that drops out (its USB plug was pulled for a moment, say) is opened again by the
    service; until then the film shows its last picture, so both films stay equally long."""
    rough, done = path.with_suffix(".mkv"), 0           # an mkv cut off half way still plays; at the end it becomes an mp4 that plays everywhere
    p = _ffmpeg("-f", "image2pipe", "-c:v", "mjpeg", "-framerate", FPS, "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", 18, "-pix_fmt", "yuv420p", rough, stdin=subprocess.PIPE)
    image, gone, seconds = None, None, lambda: time.monotonic() - start
    try:
        while going():
            try:
                image = arm.jpeg(name)[0]
                if gone is not None:
                    print(f"the {CAMERAS[name]} camera was gone from {gone:.0f} s to {seconds():.0f} s; in between the film shows its last picture", flush=True)
                    gone = None
            except RuntimeError as exc:                 # the camera, not the service
                if gone is None:
                    gone = seconds()
                    print(f"the {CAMERAS[name]} camera dropped while recording: {exc}", flush=True)
                time.sleep(RETRY_S)
            if image is None:
                continue
            due = int(seconds() * FPS) + 1
            p.stdin.write(image * (due - done))
            done = due
            time.sleep(max(0.0, start + done / FPS - time.monotonic()))
    except (OSError, EOFError) as exc:                  # the service stopped: keep what was recorded
        print(f"the recording of the {CAMERAS[name]} camera ends at {seconds():.0f} s: {exc}", flush=True)
    if gone is not None:
        print(f"the {CAMERAS[name]} camera did not come back; " + (f"from {gone:.0f} s on the film shows its last picture" if done else "there is no film of it"), flush=True)
    p.stdin.close()
    p.wait()
    if not done or _ffmpeg("-i", rough, "-c", "copy", "-movflags", "+faststart", path).wait() == 0:
        rough.unlink(missing_ok=True)
    return done


def record(connect, folder: Path, going, say=lambda text: print(text, flush=True)) -> dict[str, int]:
    """Record until going() is False. connect() returns a connection that can fetch pictures; each camera gets its own,
    so they do not wait for each other. A camera that is not there at the start is filmed as soon as it is. Returns the number of pictures per camera."""
    arms, ready = {}, []
    for name, label in CAMERAS.items():
        try:
            arm = connect()
            arm.jpeg(name)                              # the first call opens the camera; wait for a picture
            arms[name] = arm
            ready.append(label)
        except (OSError, EOFError) as exc:
            say(f"cannot record the {label} camera: {exc}")
        except RuntimeError as exc:
            if f"cameras.{name}.path is not set" in str(exc):            # a rig with no wrist camera: not an error
                say(f"no {label} camera in your settings, recording without it")
            else:                                       # its USB link may just have dropped
                say(f"cannot record the {label} camera yet: {exc}")
                arms[name] = arm
    if not ready:
        return {}
    say(f"recording started (cameras: {', '.join(ready)})")
    start = time.monotonic()
    with ThreadPoolExecutor(len(arms)) as pool:
        jobs = {n: pool.submit(_save, arm, n, folder / f"{n}.mp4", start, going) for n, arm in arms.items()}
        return {n: job.result() for n, job in jobs.items() if job.result()}


class Film:
    """with Film(folder): records the whole time."""

    def __init__(self, folder: Path):
        self.folder, self.process = Path(folder), None

    def __enter__(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        self.process = subprocess.Popen([sys.executable, "-m", "gso101.film", str(self.folder)], cwd=ROOT, stdout=subprocess.PIPE, text=True, start_new_session=True)
        while select.select([self.process.stdout], [], [], 20)[0]:          # wait until recording has really started before the arm moves
            line = self.process.stdout.readline().strip()
            print("  " + (line or "recording did not start, the task goes on"))
            if not line or line.startswith("recording started"):
                break
        return self

    def __exit__(self, *_):
        self.process.terminate()
        try:
            text = self.process.communicate(timeout=60)[0].strip()
        except subprocess.TimeoutExpired:
            self.process.kill()
            text = "the recording did not finish cleanly"
        if text:
            print("  " + text.replace("\n", "\n  "))


def main():
    from .service import RemoteArm
    folder, stop, parent = Path(sys.argv[1]), threading.Event(), os.getppid()
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.set())
    folder.mkdir(parents=True, exist_ok=True)
    counts = record(RemoteArm, folder, lambda: not stop.is_set() and os.getppid() == parent)          # also stop when the program that started it is gone
    if counts:
        print(f"recording saved: {', '.join(f'{n}.mp4 ({c / FPS:.0f} s)' for n, c in counts.items())}", flush=True)


if __name__ == "__main__":
    main()
