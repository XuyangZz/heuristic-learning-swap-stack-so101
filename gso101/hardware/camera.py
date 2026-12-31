"""One USB webcam, read on its own thread so that callers always get the newest frame."""

import logging
import math
import sys
import threading
import time

import cv2
import numpy as np

log = logging.getLogger(__name__)

_FIRST_FRAME_TIMEOUT = 2.0  # s
_SETTLE_TIME = 0.5  # s for the auto exposure
_FRESH_TIMEOUT = 0.5  # s for one more frame after settling
_RETRY_PAUSE = 0.05  # s after a failed read
_MAX_FAILED_READS = 12  # in a row
_STOP_TIMEOUT = 2.0  # s that close() waits for the reader


class CameraError(RuntimeError):
    """Any problem with a camera."""


def _backend() -> int:
    if sys.platform.startswith("linux"):
        return cv2.CAP_V4L2
    if sys.platform == "darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_ANY


class Camera:
    """Open once, take `latest()` frames, close. Make a new object to reconnect."""

    def __init__(self, path: str | int, width: int, height: int, fps: int) -> None:
        self.path, self.width, self.height, self.fps = path, width, height, fps
        self._changed = threading.Condition()  # guards the next three
        self._frame: np.ndarray | None = None
        self._stamp = 0.0
        self._error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._used = False

    def open(self) -> None:
        """Set the camera up, start reading and wait until fresh frames arrive."""
        if self._used:
            raise CameraError(f"camera {self.path} was already used; make a new object")
        self._used = True
        try:
            self._start_reader(self._configure())
            self._wait_for_frame(after=0.0, timeout=_FIRST_FRAME_TIMEOUT)
            time.sleep(_SETTLE_TIME)
            self._wait_for_frame(after=time.perf_counter(), timeout=_FRESH_TIMEOUT)
        except BaseException as exc:
            self.close()
            if isinstance(exc, CameraError) or not isinstance(exc, Exception):
                raise
            raise CameraError(f"camera {self.path}: {exc}") from exc

    def latest(self, max_age: float = 0.5) -> tuple[np.ndarray, float]:
        """A copy of the newest frame (BGR) and the `time.perf_counter()` when it was read."""
        thread = self._thread
        if thread is None or self._stop.is_set():
            raise CameraError(f"camera {self.path} is not open")
        alive = thread.is_alive()  # look first: the reader records its reason before it ends
        with self._changed:
            frame, stamp, error = self._frame, self._stamp, self._error
        if error or not alive:
            raise CameraError(f"camera {self.path} stopped: {error or 'the reader thread died'}")
        if frame is None:
            raise CameraError(f"camera {self.path} has no frame yet")
        age = time.perf_counter() - stamp
        if age > max_age:
            raise CameraError(f"camera {self.path}: the newest frame is {age:.2f} s old")
        return frame.copy(), stamp

    def close(self) -> None:
        """Stop reading and release the device. Never raises."""
        self._used = True
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is None:
            return
        try:
            thread.join(_STOP_TIMEOUT)
            if thread.is_alive():
                # releasing under a running read() can crash, so that is left to the thread
                log.error("camera %s: read() is stuck; the device is held until it returns",
                          self.path)
        except Exception:
            log.exception("camera %s: close failed", self.path)

    def _configure(self) -> cv2.VideoCapture:
        capture = cv2.VideoCapture(self.path, _backend())
        try:
            if not capture.isOpened():
                raise CameraError(f"cannot open camera {self.path}")
            mjpg = cv2.VideoWriter_fourcc(*"MJPG")
            refused = not capture.set(cv2.CAP_PROP_FOURCC, mjpg)
            wanted = {
                "width": (cv2.CAP_PROP_FRAME_WIDTH, self.width),
                "height": (cv2.CAP_PROP_FRAME_HEIGHT, self.height),
                "fps": (cv2.CAP_PROP_FPS, self.fps),
            }
            for prop, value in wanted.values():
                capture.set(prop, value)
            for label, (prop, value) in wanted.items():  # afterwards: one can change another
                got = capture.get(prop)
                if not math.isclose(got, value, abs_tol=0.5):
                    raise CameraError(f"camera {self.path}: {label} is {got:g}, not {value}")
            if refused or int(capture.get(cv2.CAP_PROP_FOURCC)) != mjpg:  # raw frames of two cameras overfill USB 2
                log.warning("camera %s refused MJPG", self.path)
            cv2.setNumThreads(1)  # process wide: the arm's control loop shares this machine
        except BaseException:
            capture.release()
            raise
        return capture

    def _start_reader(self, capture: cv2.VideoCapture) -> None:
        self._thread = threading.Thread(
            target=self._read_loop, args=(capture,), name=f"camera {self.path}", daemon=True)
        try:
            self._thread.start()
        except RuntimeError:  # no thread to be had, so the capture is still ours
            self._thread = None
            capture.release()
            raise

    def _read_loop(self, capture: cv2.VideoCapture) -> None:
        """Owns `capture`: no other thread reads or releases it."""
        shape, failed = (self.height, self.width, 3), 0
        try:
            while not self._stop.is_set():
                ok, frame = capture.read()
                stamp = time.perf_counter()
                if not ok or frame is None:
                    failed += 1
                    if failed == _MAX_FAILED_READS:
                        self._fail(f"{failed} reads in a row failed")
                        return
                    self._stop.wait(_RETRY_PAUSE)
                elif frame.shape != shape:
                    self._fail(f"a frame has shape {frame.shape}, not {shape}")
                    return
                else:
                    failed = 0
                    with self._changed:
                        self._frame, self._stamp = frame, stamp
                        self._changed.notify_all()
        except Exception as exc:
            self._fail(f"reading raised {exc!r}")
        finally:
            capture.release()

    def _fail(self, reason: str) -> None:
        log.error("camera %s: %s", self.path, reason)
        with self._changed:
            self._error = reason
            self._changed.notify_all()

    def _wait_for_frame(self, after: float, timeout: float) -> None:
        with self._changed:
            ready = self._changed.wait_for(
                lambda: self._error or (self._frame is not None and self._stamp > after), timeout)
            error = self._error
        if error:
            raise CameraError(f"camera {self.path}: {error}")
        if not ready:
            raise CameraError(f"camera {self.path}: no frame within {timeout} s")
