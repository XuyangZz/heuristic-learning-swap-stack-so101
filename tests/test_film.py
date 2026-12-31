"""Recording of real runs: both videos are the same length and play at real speed; one failing camera does not affect the other."""
import sys
import threading
import time

import cv2
import numpy as np
import pytest

from gso101 import film


class Cameras:
    """A fake arm service. The brightness changes every picture; slow is how long one takes."""
    def __init__(self, broken=(), slow=0.0, dies=None):
        self.broken, self.slow, self.dies, self.n = broken, slow, dies, 0

    def jpeg(self, name):
        if name in self.broken:
            raise RuntimeError("camera not found")
        self.n += 1
        if self.dies and self.n > self.dies:
            raise EOFError("the service stopped")
        time.sleep(self.slow)
        return cv2.imencode(".jpg", np.full((96, 128, 3), 8 * self.n % 256, np.uint8))[1].tobytes(), 0.0


def lasts(path) -> float:
    video = cv2.VideoCapture(str(path))
    return video.get(cv2.CAP_PROP_FRAME_COUNT) / video.get(cv2.CAP_PROP_FPS)


@pytest.mark.parametrize("slow", [0.0, 0.12])
def test_two_films_run_at_true_speed(tmp_path, slow):
    stop, said = threading.Event(), []
    threading.Timer(2.0, stop.set).start()
    begin = time.monotonic()
    counts = film.record(lambda: Cameras(slow=slow), tmp_path, lambda: not stop.is_set(), said.append)
    assert said == ["recording started (cameras: top, wrist)"] and set(counts) == {"top", "wrist"} and time.monotonic() - begin < 10
    assert sorted(p.name for p in tmp_path.iterdir()) == ["top.mp4", "wrist.mp4"]
    assert all(abs(lasts(tmp_path / f"{n}.mp4") - (2.0 - 2 * slow)) < 0.35 for n in counts)


def test_one_broken_camera_does_not_stop_the_other(tmp_path):
    stop, said = threading.Event(), []
    threading.Timer(1.0, stop.set).start()
    counts = film.record(lambda: Cameras(broken=("wrist",)), tmp_path, lambda: not stop.is_set(), said.append)
    assert list(counts) == ["top"] and "cannot record the wrist camera" in said[0] and (tmp_path / "top.mp4").exists()


def test_a_camera_that_is_away_at_the_start_is_filmed_once_it_is_back(tmp_path):
    """2026-12-31, real arm: once the wrist camera was gone just as the film began. The other film must not wait for it, and in the end both are equally long."""
    class Late(Cameras):
        def jpeg(self, name):
            if name == "wrist" and time.monotonic() - begin < 1.0:
                raise RuntimeError("camera not found")
            return super().jpeg(name)
    stop, said, begin = threading.Event(), [], time.monotonic()
    threading.Timer(2.5, stop.set).start()
    counts = film.record(Late, tmp_path, lambda: not stop.is_set(), said.append)
    assert "cannot record the wrist camera yet" in said[0] and said[1] == "recording started (cameras: top)" and set(counts) == {"top", "wrist"}
    assert abs(lasts(tmp_path / "wrist.mp4") - lasts(tmp_path / "top.mp4")) < 0.7 and lasts(tmp_path / "top.mp4") > 2.0


def test_keeps_what_was_filmed_when_the_service_dies(tmp_path):
    counts = film.record(lambda: Cameras(dies=20), tmp_path, lambda: True, lambda _: None)
    assert counts and all(lasts(tmp_path / f"{n}.mp4") > 0.4 for n in counts)


@pytest.mark.parametrize("back", [True, False])
def test_the_film_goes_on_when_a_camera_drops_out(tmp_path, capsys, back):
    """2026-12-31, real arm: the wrist camera's USB link broke for a second; the service opened it again, but its film had ended there, 5 minutes short of the other."""
    class Drops(Cameras):
        def jpeg(self, name):
            away = 0.6 < time.monotonic() - begin and (not back or time.monotonic() - begin < 1.4)
            if name == "wrist" and away:
                raise RuntimeError("camera not found")
            return super().jpeg(name)
    stop, begin = threading.Event(), time.monotonic()
    threading.Timer(2.5, stop.set).start()
    film.record(Drops, tmp_path, lambda: not stop.is_set(), lambda _: None)
    said = capsys.readouterr().out
    assert abs(lasts(tmp_path / "wrist.mp4") - lasts(tmp_path / "top.mp4")) < 0.7 and lasts(tmp_path / "wrist.mp4") > 1.8
    assert said.count("dropped while recording") == 1 and ("was gone from" in said) == back and ("did not come back" in said) != back


@pytest.mark.parametrize("child, says", [("print('recording started (cameras: top)', flush=True); import time; time.sleep(30)", "recording started"), ("raise SystemExit('the arm service is not running')", "the task goes on")])
def test_the_job_goes_on_with_or_without_a_film(tmp_path, monkeypatch, capsys, child, says):
    """Recording runs in another process. Neither failing to start nor stopping may hold up the task."""
    start = film.subprocess.Popen
    monkeypatch.setattr(film.subprocess, "Popen", lambda cmd, **kw: start([sys.executable, "-c", child], **kw))
    begin = time.monotonic()
    with film.Film(tmp_path / "run"):
        assert (tmp_path / "run").is_dir()
    assert says in capsys.readouterr().out and time.monotonic() - begin < 10
