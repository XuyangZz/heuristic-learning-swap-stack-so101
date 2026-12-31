"""Stands in for a person's hands in tests: places the calibration sheet under the simulated camera, following the instructions literally."""
import cv2
import numpy as np

from gso101.camera_cal import PLACES
from gso101.table import BASE_FRONT_X_MM, PAGE_MM, _R_BASE_BOARD, TableCamera
from sim.rehearse import page_texture

SIZE = (1280, 720)


def camera(world):
    return TableCamera(world.K, world.dist, world.R, world.t, SIZE)


def lay(world, place="front", gap=125.0, turn=0.0, height=0.0, push=(0, 0)):
    """Put the paper somewhere and return the picture.

    gap: for the straight-ahead sheet, paper edge to the front of the base; turn: degrees turned seen from above, 180 is back to front; height: above the table, 0 is flat; push: further offset on the table in mm.
    """
    x, y = (BASE_FRONT_X_MM + gap + PAGE_MM[1] / 2, 0.0) if place == "front" else PLACES[place]
    r = cv2.Rodrigues(np.array([0, 0, np.radians(turn)]))[0] @ _R_BASE_BOARD
    middle = np.array([PAGE_MM[0] / 2, PAGE_MM[1] / 2, 0])
    world.boards = [(*page_texture(), r, np.array([x + push[0], y + push[1], height]) - r @ middle)]
    return world.frame()[0]
