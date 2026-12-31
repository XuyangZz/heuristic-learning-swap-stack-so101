"""The first step once you have a key: test on old photos how well Gemini reads them. No arm involved.

  python tools/try_gemini.py                      task 1, 10 calls, sends 6 desk photos from tests/data/real
  python tools/try_gemini.py --task slot_swap     task 2, 6 calls, sends close-ups of 4 photos from tests/data/slots
                                                  (no marks on the bar)

The photos are sent to Google. The free tier allows 20 calls a day, and only a few a minute: the script waits and goes on.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2          # noqa: E402
import numpy as np          # noqa: E402

from gso101.brain import BrainError, GeminiBrain, point_to_pixel          # noqa: E402
from gso101.config import ROOT, sim_rig, load_yaml          # noqa: E402
from gso101.slots import close_up, look_at_box, other          # noqa: E402
from gso101.swap_task import GeminiSwapBrain          # noqa: E402
from gso101.table import Table          # noqa: E402
from gso101.vision import Scene          # noqa: E402
from sim.history import camera, photos          # noqa: E402


def connect(brain_class):
    """A missing or unusable key is something to fix, not a crash."""
    try:
        return brain_class()
    except BrainError as exc:
        raise SystemExit(str(exc))


def patiently(call):
    """This script calls back to back, faster than the free tier allows per minute: wait and go on."""
    for left in (2, 1, 0):
        try:
            return call()
        except BrainError as exc:
            if not left or not exc.wait_s:
                raise
            print(f"    {exc}; waiting {exc.wait_s} s")
            time.sleep(exc.wait_s)


def try_swap():
    """Ask once for each of four real photos, and once more mirrored for two of them, so it cannot always guess the same side."""
    rig, task = sim_rig(), load_yaml("config/tasks/slot_swap.yaml")
    brain, data = connect(GeminiSwapBrain), ROOT / "tests" / "data" / "slots"
    folder = ROOT / rig["files"]["runs"] / f"{datetime.now():%Y%m%d_%H%M%S}_try_gemini_swap"
    folder.mkdir(parents=True)
    good = total = 0
    for name, side, flips in (("straight", "left", (0,)), ("turned", "right", (0, 1)), ("bright", "left", (0,)), ("dim", "left", (0, 1))):
        cam = Table.load(data / "table_20261224.json").camera if name in ("bright", "dim") else camera("ep_060")
        scene = Scene(cv2.imread(str(data / f"{name}.jpg")), cam, {**rig, "arm_shadow_mm": [[0, -75], [110, -75], [110, 75], [0, 75]]})
        view = look_at_box(scene, task)
        for flip in flips:
            picture, where = close_up(scene, view, strong=True), other(side) if flip else side
            picture = cv2.flip(picture, 1) if flip else picture
            cv2.imwrite(str(folder / f"{name}{'_flipped' if flip else ''}.jpg"), picture)
            t = time.monotonic()
            try:
                d = patiently(lambda: brain.decide(picture, view, task, []))
            except BrainError as exc:
                raise SystemExit(f"{name}: {exc}")
            ok = (d.bar_slot, d.action, d.to_slot) == (where, "move", other(where))
            total, good = total + 1, good + ok
            print(f"{'ok' if ok else 'WRONG'}  {name}{' (mirrored)' if flip else ''}  bar in {where} -> says {d.bar_slot}, {d.action} {d.to_slot}  {time.monotonic() - t:.1f}s  {d.seen}")
    print(f"\n{good}/{total} correct, the close-ups sent are in {folder.relative_to(ROOT)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["cube_plate", "slot_swap"], default="cube_plate")
    if p.parse_args().task == "slot_swap":
        return try_swap()
    rig, task = sim_rig(), load_yaml("config/tasks/cube_plate.yaml")
    brain, objects = connect(GeminiBrain), task["objects"]
    folder = ROOT / rig["files"]["runs"] / f"{datetime.now():%Y%m%d_%H%M%S}_try_gemini"
    folder.mkdir(parents=True)
    good = total = 0
    for name, image in photos().items():
        for holding in (None, "cube") if name.startswith("first") else (None,):
            scene = Scene(image, camera(name), rig)
            want = ("place", "plate") if holding else ("pick", "cube") if name.startswith("first") else ("done", "")
            t = time.monotonic()
            try:
                d = patiently(lambda: brain.decide(scene, task, holding, [{"action": "pick", "target": "cube", "ok": True, "result": "holding it"}] if holding else []))
            except BrainError as exc:
                raise SystemExit(f"{name}: {exc}")
            took, note, ok = time.monotonic() - t, "", (d.action, d.target) == want
            if d.point and d.target in objects:
                pixel = point_to_pixel(d.point, scene.cam.size)
                found = scene.find(d.target, objects[d.target], near_px=pixel)
                ok = ok and found is not None
                note = f"{np.hypot(pixel[0] - found.pixel[0], pixel[1] - found.pixel[1]):.0f} px from the true centre" if found else "no such object where it pointed"
                cv2.drawMarker(image := image.copy(), tuple(int(v) for v in pixel), (255, 0, 255), cv2.MARKER_CROSS, 24, 2)
                cv2.imwrite(str(folder / f"{name}_{d.action}.jpg"), image)
            total, good = total + 1, good + ok
            print(f"{'ok' if ok else 'WRONG'}  {name}  {'holding the cube' if holding else 'hand empty'} -> {d.action} {d.target} {note}  {took:.1f}s  {d.reason}")
    print(f"\n{good}/{total} correct, annotated pictures in {folder.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
