import cv2
import numpy as np
import pytest

import tools.calibrate as tool
from gso101.table import Table
from hands import camera
from sim.world import SimWorld


def test_check_draws_the_grid(monkeypatch, rig, tmp_path, capsys):
    """Without calibration it must say what to do first; once calibrated it draws the grid, the thick line through the middle of the base. The old calibration is kept, not overwritten."""
    world = SimWorld()

    class Frames:
        real = True

        def __init__(self, rig):
            pass

        def get(self):
            return world.frame()[0]

        def close(self):
            pass

    monkeypatch.setattr(tool, "Frames", Frames)
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(tool, "table_path", lambda rig, real: tmp_path / rig["files"]["table"])
    with pytest.raises(SystemExit, match="guide.py"):
        tool.check(rig)
    tool.save_camera(rig, camera(world))
    tool.save_camera(rig, camera(world))
    assert len(list((tmp_path / "config").glob("table*.json"))) == 2
    tool.check(rig)
    drawn = cv2.imread(str(next((tmp_path / "runs").glob("*_grid.jpg"))))
    x, y = camera(world).project([[300.0, 0, 0]]).round().astype(int)[0]
    assert np.abs(drawn[y, x].astype(int) - (255, 90, 0)).max() < 60 and "grid picture" in capsys.readouterr().out
    assert np.allclose(Table.load(tmp_path / rig["files"]["table"]).camera.t, world.t)
    world.close()
