"""After the wrist camera is knocked askew, a look round the parts on the table recalibrates it by itself."""
import numpy as np
import pytest

from gso101.config import sim_rig, load_yaml
from gso101.skills import SkillError
from gso101.stack import Stacker
from gso101.wrist_cal import _turned, fit, record
from sim.stack import bench


def test_finds_out_how_the_camera_was_knocked():
    world, robot = bench(load_yaml("config/tasks/ring_stack.yaml"))
    world.lay(peg=(215.0, -70.0), flat="peg", tall=(225.0, 60.0))
    robot.arm.idle(0.4)
    robot.start()
    rows = record(Stacker(robot, load_yaml("config/tasks/ring_stack.yaml")), say=lambda *_: None)
    true = sim_rig()["cameras"]["wrist"]["hand_eye"]
    new, stats = fit(rows, _turned(true, [1.5, -2.0, 2.5, 0, 0, 0]))            # pretend the heading the program assumes is off by a few degrees
    assert stats["before_mm"] > 3 and stats["after_mm"] < 1.0 and stats["clear"] > 30, stats
    with pytest.raises(SkillError):
        fit(rows[:4], true)
    world.close()


def test_says_how_far_the_overhead_photo_is_off():
    """The overhead calibration putting things a few mm away from where the arm has them (real arm, 2026-12-30: 6 mm, rings
    squeezed out of the fingers) is no fault of the wrist camera: it is reported separately, and moving the photo by it fixes it."""
    world, robot = bench(load_yaml("config/tasks/ring_stack.yaml"))
    world.lay(peg=(215.0, -70.0), flat="peg", tall=(225.0, 60.0))
    robot.arm.idle(0.4)
    robot.start()
    robot.table.camera.correction[:, 2] += [4.0, -5.0]          # the photo now puts everything 4 mm too far forward and 5 mm too far right
    rows = record(Stacker(robot, load_yaml("config/tasks/ring_stack.yaml")), say=lambda *_: None)
    _, stats = fit(rows, sim_rig()["cameras"]["wrist"]["hand_eye"])
    assert np.allclose(stats["offset_mm"], [-4.0, 5.0], atol=1.5) and stats["after_mm"] < 1.0, stats
    world.close()
