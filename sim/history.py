"""Real frames from past recordings and the approximate camera position at the time (worked back from pick records and the plate size; for offline tests only)."""
import cv2
import numpy as np

from gso101.config import ROOT
from gso101.table import TableCamera
from sim.world import look_down

FOLDER = ROOT / "tests" / "data" / "real"


def camera(name: str) -> TableCamera:
    spin = -5.1 if int(name[-3:]) < 50 else -3.1
    k = np.array([[914, 0, 640], [0, 914, 360], [0, 0, 1.0]])
    return TableCamera(k, np.zeros(5), *look_down(275, 47, 671, 0, 0, spin), (1280, 720))     # height fixed from the measured 29 mm cube and 140 mm plate


def photos() -> dict:
    return {p.stem: cv2.imread(str(p)) for p in sorted(FOLDER.glob("*.jpg"))}
