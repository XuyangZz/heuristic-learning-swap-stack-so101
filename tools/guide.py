"""Camera calibration guide: follow a web page and lay the ChArUco sheet flat on the desk in three places, one photo
each. The arm is not powered and does not move.

  python tools/guide.py
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2          # noqa: E402
import numpy as np          # noqa: E402

from gso101.camera_cal import (MIN_CORNERS, MIDDLE, NAMES, PAGE, PLACES, USABLE_PX, SheetProblem, facing, lifted,          # noqa: E402
                               DEFAULT_ROUGH, make_camera, merge, on_image, outline, rough_camera, shift, solve, with_focal_from_sheet)
from gso101.config import ROOT, MissingSetting, load_rig, setting          # noqa: E402
from gso101.real import HardwareProblem          # noqa: E402
from gso101.table import PAGE_MM, detect_board          # noqa: E402
from gso101.webview import Viewer, serve          # noqa: E402
import tools.calibrate as cal          # noqa: E402

DOCS = ROOT / "docs"
PICTURES = ("calibration_board_A4.png", "guide_board.jpg", "guide_left.jpg", "guide_right.jpg", "guide_grid.jpg")
GREEN, ORANGE = (140, 230, 90), (60, 160, 255)
STILL, SURE = 10, 40        # 10 still frames (about 1 s) take the photo; if the sheet looks lifted it takes 40, which a held sheet cannot do
NEAR_PX, FAR_PX = 90, 260
OFF_DESK_MM = 15


def page() -> str:
    """The web page, with the pictures embedded so no other addresses are needed."""
    html = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    for name in PICTURES:
        kind = "png" if name.endswith("png") else "jpeg"
        html = html.replace("{{" + name + "}}", f"data:image/{kind};base64," + base64.b64encode((DOCS / name).read_bytes()).decode())
    return html


class Guide:
    """Which step the guide is at and what is still missing. folder None means a demo: nothing is written to disk.

    ready -> front -> left -> right -> done (check) -> end
    Three photos in all. If they disagree only the most suspicious one is retaken, once; if that still fails it stops
    at "stuck" instead of asking for photos forever.
    """
    def __init__(self, rig, folder: Path | None, rough):
        self.rig, self.folder, self.rough, self.step = rig, folder, rough, "ready"
        self.sheets: dict = {}                    # photos taken so far: {place: (board points, pixels)}
        self.gap, self.retried = 0.0, False
        self.wait = None                          # how the sheet to retake looked before: no photo until it moves, wait for someone to flatten it
        self.recent: deque = deque(maxlen=SURE)
        self.order: list | None = None            # frames collected after "Take photo" is pressed
        self.board, self.cam = None, None
        self.hint, self.good, self.error, self.result = "", False, "", ""
        self.flash = 0

    # ---- web page ----
    def state(self):
        return {"step": self.step, "taken": list(self.sheets), "hint": self.hint, "good": self.good, "error": self.error,
                "target": outline(self.rough, self.step).round().tolist() if self.step in PLACES else None,
                "retake": self.retried and self.step in PLACES, "busy": self.order is not None, "result": self.result}

    def command(self, q):
        do, step = q.get("do"), self.step
        if do == "start" and step == "ready":
            self._go("front")
        elif do == "shoot" and step == "front" and self.good and self.order is None:
            gap = float(q.get("gap") or 0)
            if 50 <= gap <= 200:
                self.error, self.gap, self.order = "", gap, []
            else:
                self.error = f"{gap:g} mm looks wrong, it is usually between 100 and 150. Note the unit is mm, not cm"
        elif do == "again" and step == "done":    # only redo the front sheet, the other two are still good
            del self.sheets["front"]
            self.retried = False
            self._go("front")
        elif do == "restart" and step == "stuck":
            self.sheets, self.retried = {}, False
            self._go("front")
        elif do == "finish" and step == "done":
            self._go("end")

    def _go(self, step):
        self.step, self.error, self.hint, self.good, self.board, self.order = step, "", "", False, None, None
        self.recent.clear()

    # ---- every frame ----
    def feed(self, image):
        if self.step not in PLACES:
            return
        found = detect_board(image)
        self.board = found if found is not None and len(found[0]) >= MIN_CORNERS else None
        self.recent.append(self.board)
        self.hint, self.good = self._judge(found)
        if self.step != "front":
            if self.good:
                self._keep(list(self.recent)[-STILL:], image)
        elif self.order is not None:
            self.order.append(self.board)
            if len(self.order) >= 8:
                shots, self.order = self.order, None
                if self._still(shots):
                    self._keep(shots, image)
                else:
                    self.error = 'the sheet moved or got covered. Move your hand away and press "Take photo" again'

    @staticmethod
    def _still(shots):
        return max(shift(shots[-1], s) for s in shots) < 0.7

    def _judge(self, found) -> tuple[str, bool]:
        if found is None:
            self.wait = None
            return "no calibration board visible yet", False
        if self.board is None:
            self.wait = None
            return "the board is not fully visible, do not cover the pattern", False
        if self.wait and shift(self.wait, found) > 3:
            self.wait = None
        if self.wait:
            return "press the paper flat with your hand, then move your hand away", False
        (dx, dy), name = outline(self.rough, self.step).mean(0) - on_image(found, [MIDDLE])[0], NAMES[self.step]
        if np.hypot(dx, dy) > FAR_PX or (self.step == "front" and abs(dx) > FAR_PX / 2):      # on a retake the sheet may still be somewhere else
            return f"move the sheet into the {name} orange box", False
        if self.step == "front":
            turned = abs(facing(found, self.rough))
            if turned > 90:
                return "upside down, turn it half a turn: the edge with text must face the arm", False
            if turned > 20:
                return "crooked: the edge with text must be parallel to the front edge of the base", False
        else:
            if max(abs(dx), abs(dy)) > NEAR_PX:
                way = (["left" if dx < 0 else "right"] if abs(dx) > NEAR_PX else []) + (["up" if dy < 0 else "down"] if abs(dy) > NEAR_PX else [])
                return f"move it a bit further {' and '.join(way)}", False
            if ("front" in self.sheets and lifted(found, self.sheets["front"], self.rough) > OFF_DESK_MM
                    and (len(self.recent) < SURE or not self._still(self.recent))):
                return "lay the sheet flat on the desk, do not hold it", False
        if len(self.recent) < STILL or not self._still(list(self.recent)[-STILL:]):
            return "seen. Move your hand away and keep still", False
        return 'in place. Measure the distance, type it below and press "Take photo"' if self.step == "front" else "captured", True

    def _keep(self, shots, image):
        """This place is done, go to the next; once there are all three, solve."""
        self.sheets[self.step], self.flash = merge(shots), 4
        if self.step == "front":                 # a lens of unknown focal length is now known well enough to draw the other boxes
            self.rough = with_focal_from_sheet(self.rough, self.sheets["front"])
        if self.folder:
            n = len(list(self.folder.glob(f"{self.step}*.jpg")))
            cv2.imwrite(str(self.folder / f"{self.step}{f'_{n + 1}' if n else ''}.jpg"), image)
        for place in PLACES:
            if place not in self.sheets:
                return self._go(place)
        self._solve(image)

    def _solve(self, image):
        try:
            cam, note = solve(self.sheets, self.gap, self.rough), ""
        except SheetProblem as exc:
            cam, note = getattr(exc, "camera", None), str(exc)
            self._log(cam, note)
            if not self.retried:
                self.retried = True
                self.wait = self.sheets.pop(exc.place)
                self._go(exc.place)
                self.error = f"{note}. Flatten it and retake only this one"
                return
            if cam is None or exc.error_px > USABLE_PX:
                return self._go("stuck")
        self._log(cam, note)
        self._go("done")
        self.cam = cam
        self.result = f"camera {cam.centre[2]:.0f} mm above the desk, error {cam.meta['error_px']:.2f} px" + (", a bit high: usable, but check that the sheets were flat" if note else "")
        if self.folder:
            cal.save_camera(self.rig, cam)
            cv2.imwrite(str(self.folder / "grid.jpg"), cal.draw_grid(image, cam))

    def _log(self, cam, note):
        """Keep the raw data, so it can be solved again without new photos."""
        if self.folder:
            data = {"gap_mm": self.gap, "problem": note, "camera": cam and cam.to_dict(),
                    "sheets": {p: {"board_mm": a.tolist(), "px": b.tolist()} for p, (a, b) in self.sheets.items()}}
            n = len(list(self.folder.glob("solve_*.json"))) + 1
            (self.folder / f"solve_{n}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    # ---- picture ----
    def picture(self, image):
        """Draw the recognised sheet. The orange box and the text are drawn by the web page."""
        if self.step == "done":
            return cal.draw_grid(image, self.cam)
        out = image.copy()
        if self.board is not None:
            cv2.polylines(out, [np.round(on_image(self.board, PAGE)).astype(np.int32)], True, GREEN, 3, cv2.LINE_AA)
            if self.step == "front":              # the arrow extends towards the arm, to see whether it points at the middle of the base
                foot = PAGE[2:].mean(0)
                a, b = np.round(on_image(self.board, [foot, foot + [0, 150]])).astype(int).tolist()
                cv2.line(out, a, b, ORANGE, 4, cv2.LINE_AA)
        if self.flash:
            self.flash -= 1
            cv2.rectangle(out, (6, 6), (out.shape[1] - 7, out.shape[0] - 7), GREEN, 14)
        return out


class Demo:
    """Demo: a virtual sheet on the live picture walks through the guide by itself. Nothing is saved."""
    GAP = 125.0

    def __init__(self, rig):
        c = rig["cameras"]["top"]
        self.cam = make_camera({**DEFAULT_ROUGH, **(c.get("rough") or {}), "distortion": (0, 0)}, (c["width"], c["height"]))
        self.guide, self.over = Guide(rig, None, self.cam), False
        self.guide.command({"do": "start"})
        sheet = cv2.imread(str(DOCS / "calibration_board_A4.png"))
        self.sheet = cv2.resize(sheet, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
        self.at = np.array([300.0, -560.0])       # sheet centre, brought in from the right of the picture
        self.goal, self.rest, self.last = None, 0.0, None

    def paste(self, image, at, height=0.0):
        """Paint the sheet into the picture."""
        h, w = PAGE_MM[1], PAGE_MM[0]
        corners = np.array([[h, w, 0], [h, -w, 0], [-h, -w, 0], [-h, w, 0]]) / 2 + [*at, height]
        th, tw = self.sheet.shape[:2]
        m = cv2.getPerspectiveTransform(np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]), self.cam.project(corners).astype(np.float32))
        size = image.shape[1::-1]
        cover = cv2.warpPerspective(np.ones((th, tw, 1), np.float32), m, size)[..., None]
        return (image * (1 - cover) + cv2.warpPerspective(self.sheet, m, size) * 0.88 * cover).astype(np.uint8)

    def show(self, image, dt=None):
        """Advance a little and return the picture. Pause at each new place, so there is time to read the hint."""
        now, g = time.monotonic(), self.guide
        dt, self.last = min(0.3, now - (self.last or now)) if dt is None else dt, now
        if g.step != self.goal:
            self.goal, self.rest = g.step, 2.0
        self.rest -= dt
        way = np.subtract(PLACES.get(g.step, self.at), self.at)
        if self.rest <= 0:
            self.at += way * min(1.0, dt / max(np.linalg.norm(way) / 300, 1e-6))
        if g.step == "front" and self.rest < -6 and g.good:
            g.command({"do": "shoot", "gap": self.GAP})
        self.over = g.step == "done" and self.rest < -5
        image = self.paste(image, self.at, min(50.0, np.linalg.norm(way) / 2) if self.rest <= 0 else 0.0)
        g.feed(image)
        return g.picture(image)


class Stage:
    """What the web page sees: normally the real guide, temporarily the demo after "Watch the demo first"."""
    def __init__(self, guide):
        self.guide, self.demo, self.want = guide, None, False

    def state(self):
        d = self.demo
        return {**(d.guide if d else self.guide).state(), "demo": bool(d)}

    def command(self, q):
        if q.get("do") == "demo":
            self.want = self.guide.step == "ready"
        elif q.get("do") == "stop":
            self.want = False
        elif not self.want:
            self.guide.command(q)

    def show(self, image):
        if self.demo and (self.demo.over or not self.want):
            self.demo, self.want = None, False
        elif self.want and not self.demo:
            self.demo = Demo(self.guide.rig)
        if self.demo:
            return self.demo.show(image)
        self.guide.feed(image)
        return self.guide.picture(image)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8766)
    a = p.parse_args()
    rig = load_rig()
    try:
        setting(rig, "cameras.top.rough.above_mm")          # where the camera is, measured with a tape
        frames = cal.Frames(rig)
    except MissingSetting as exc:
        raise SystemExit(str(exc))
    except HardwareProblem as exc:
        busy = "\nif an earlier guide is still running, press Ctrl+C in its terminal, then run this again." if "in use" in str(exc) else ""
        raise SystemExit(f"{exc}{busy}")
    try:
        folder = cal.ROOT / rig["files"]["runs"] / f"{datetime.now():%Y%m%d_%H%M%S}_camera"
        folder.mkdir(parents=True)
        stage, viewer = Stage(Guide(rig, folder, rough_camera(rig))), Viewer()
        try:
            serve(viewer, a.port, page(), stage.state, stage.command)
        except OSError:
            raise SystemExit(f"port {a.port} is taken, a guide is probably running already")
        print(f"\nopen  http://localhost:{a.port}  in a browser\n\nFollow the page; it ends by itself. Press Ctrl+C to stop early.\n", flush=True)
        while stage.guide.step != "end":
            started = time.monotonic()
            viewer.show(stage.show(frames.get()))
            time.sleep(max(0.0, 0.08 - (time.monotonic() - started)))
        time.sleep(2)                             # give the page time to show "all done"
        print("calibration finished.")
    except KeyboardInterrupt:
        print("ended")
    finally:
        frames.close()


if __name__ == "__main__":
    main()
