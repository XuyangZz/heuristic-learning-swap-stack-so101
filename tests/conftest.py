import os
import shutil
import tempfile

import pytest

from gso101.config import NOMINAL_CALIBRATION, ROOT, joint_limits, sim_rig, load_yaml
from gso101.motion import Executor
from gso101.skills import Robot
from gso101.table import Table
from sim.history import photos
from sim.rehearse import ZERO_ERROR
from sim.world import SimWorld


@pytest.fixture(scope="session")
def rig():
    return sim_rig()


@pytest.fixture(scope="session")
def task():
    return load_yaml("config/tasks/cube_plate.yaml")


@pytest.fixture
def bench(rig, task):
    """A simulated bench with zero errors, using a calibration result computed beforehand so each test need not calibrate."""
    world = SimWorld(cube=(250, 80, 20), plate=(235, -100), offset_deg=ZERO_ERROR)
    arm = Executor(world, rig, joint_limits(NOMINAL_CALIBRATION, rig["arm"]["drive_margin_deg"]))
    robot = Robot(arm, rig, joint_limits(NOMINAL_CALIBRATION, rig["arm"]["plan_margin_deg"]), Table.load(ROOT / "tests/data/sim_table.json"))
    yield world, robot
    world.close()


@pytest.fixture(scope="session")
def real_frames():
    return photos()



@pytest.fixture
def sock():
    """A path for the arm service's socket. macOS allows about 100 characters, and pytest's temporary folders are longer."""
    folder = tempfile.mkdtemp(prefix="so101-", dir="/tmp" if os.path.isdir("/tmp") else None)
    yield os.path.join(folder, "arm.sock")
    shutil.rmtree(folder, ignore_errors=True)
