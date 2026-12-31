"""Rehearses the whole on-site procedure in simulation: calibration sheet flat in three places -> touch the table -> put down and look again -> pick and place.

The simulation has flaws similar to the real arm: joint zero errors, sag under gravity, lens distortion, a sheet not placed exactly.
"""
from __future__ import annotations

import cv2
import numpy as np

from gso101 import arm_cal
from gso101.camera_cal import PLACES, make_camera, merge, solve
from gso101.config import NOMINAL_CALIBRATION, joint_limits, sim_rig, load_yaml
from gso101.motion import Executor
from gso101.skills import Robot
from gso101.table import BASE_FRONT_X_MM, BOARD, BOARD_LEFT_MM, BOARD_TOP_MM, PAGE_MM, SQUARE_MM, SQUARES, _R_BASE_BOARD, Table, TableCamera, detect_board
from sim.world import SimWorld

ZERO_ERROR = (0.5, -1.0, -3.2, -3.0, 1.0)       # same order of size as worked back from past data


def page_texture(px_per_mm=5):
    w, h = SQUARES[0] * SQUARE_MM, SQUARES[1] * SQUARE_MM
    img = BOARD.generateImage((int(w * px_per_mm), int(h * px_per_mm)), marginSize=0)
    pad = [int(round(v * px_per_mm)) for v in (BOARD_TOP_MM, PAGE_MM[1] - BOARD_TOP_MM - h, BOARD_LEFT_MM, BOARD_LEFT_MM)]
    return cv2.copyMakeBorder(img, *pad, cv2.BORDER_CONSTANT, value=255), 1 / px_per_mm


def lay(world, at, turn_deg=0.0, height=0.0):
    """Lay the calibration sheet flat on the table: at is the centre of the paper (mm), turn_deg the counterclockwise turn seen from above. Returns the picture."""
    r = cv2.Rodrigues(np.array([0, 0, np.radians(turn_deg)]))[0] @ _R_BASE_BOARD
    world.boards = [(*page_texture(), r, np.array([*at, height]) - r @ np.array([PAGE_MM[0] / 2, PAGE_MM[1] / 2, 0]))]
    return world.frame()[0]


def rough_guess(world, rng) -> TableCamera:
    """The real arm starts from the previous calibration result: focal length off by 2-3%, position off by a centimetre or two. Simulation gets the same errors."""
    x, y, z = -world.R.T @ world.t
    return make_camera({"focal_px": world.K[0, 0] * (1 + rng.uniform(-0.03, 0.03)), "centre_px": world.K[:2, 2] + rng.uniform(-15, 15, 2),
                        "distortion": world.dist[:2] + rng.uniform([-0.02, -0.03], [0.02, 0.03]), "above_mm": (x + rng.uniform(-15, 15), y + rng.uniform(-15, 15), z * 1.02),
                        "turn_deg": np.degrees(np.arctan2(world.R[0, 0], -world.R[1, 0])) + rng.uniform(-2, 2)}, (1280, 720))


def sim_camera(world, rng, shift=(2.0, -1.5, 0.6), lens_off=None) -> TableCamera:
    """As on site: the calibration sheet flat in three places, one photo each. shift is how far off the straight-ahead one is placed (mm, mm, degrees).
    lens_off holds the lens centre that many pixels off the true one, as flat sheets can leave it: about (13, -31) on the real arm, 2026-12-29. The fit still
    looks good (0.4 px); the picture is off where no sheet lay, most towards its edges."""
    x, y = PLACES["front"]
    spots = {"front": ((x + shift[0], y + shift[1]), shift[2]),
             **{n: (np.add(PLACES[n], rng.uniform(-20, 20, 2)), rng.uniform(-10, 10)) for n in ("left", "right")}}
    sheets = {n: merge([detect_board(lay(world, *spot))]) for n, spot in spots.items()}
    world.boards = []
    rough = rough_guess(world, rng)
    if lens_off is not None:
        rough.K[:2, 2] = world.K[:2, 2] + lens_off
    return solve(sheets, PLACES["front"][0] - PAGE_MM[1] / 2 - BASE_FRONT_X_MM, rough, 30.0 if lens_off is None else 0.1)


def bench_world(table_file, realtime=True):
    """Simulated bench for the background service: camera located, arm not yet aligned, as right after calibrating the camera on site."""
    task = load_yaml("config/tasks/cube_plate.yaml")
    world = SimWorld(cube=(235.0, 70.0, 15.0), plate=(560.0, -250.0), cube_size=task["objects"]["cube"]["shape"]["size_mm"][0], offset_deg=ZERO_ERROR)
    Table(sim_camera(world, np.random.default_rng(0))).save(table_file)
    world.realtime = realtime
    return world


def build(seed=0, zero=ZERO_ERROR, calibrated=True, say=lambda *_: None, lens_off=None, **world_kw):
    """Returns (world, robot, rig, task). With calibrated=True the full automatic alignment is run."""
    rng = np.random.default_rng(seed)
    rig, task = sim_rig(), load_yaml("config/tasks/cube_plate.yaml")
    cube_mm = task["objects"]["cube"]["shape"]["size_mm"][0]
    limits = joint_limits(NOMINAL_CALIBRATION, rig["arm"]["plan_margin_deg"])
    world = SimWorld(cube=(235.0, 70.0, 15.0), plate=(560.0, -250.0), cube_size=cube_mm, offset_deg=zero, **world_kw)
    table = Table(sim_camera(world, rng, lens_off=lens_off))
    arm = Executor(world, rig, joint_limits(NOMINAL_CALIBRATION, rig["arm"]["drive_margin_deg"]))
    if calibrated:
        robot = Robot(arm, rig, limits, table)
        touches = arm_cal.collect_touches(robot, limits, say=say)
        arm_cal.apply_touches(table, limits, touches)
        robot = Robot(arm, rig, limits, table)
        robot.rest()
        places = arm_cal.collect_places(robot, "cube", task["objects"]["cube"], say=say)
        arm_cal.apply_all(table, limits, touches, places)
    return world, Robot(arm, rig, limits, table), rig, task
