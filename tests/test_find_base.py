import numpy as np
import pytest

from gso101.table import CalibrationError, TableCamera
from hands import SIZE, camera
from sim.rehearse import ZERO_ERROR
from sim.world import SimWorld
from tools.find_base import check, find, move_base

WRONG = (9.0, -6.0, 8.0)                               # differences measured on the real arm: fore-aft, sideways (mm) and turn (degrees)
FAST = {"workers": 8}


def as_laid_out(true: TableCamera, x, y, turn_deg) -> TableCamera:
    """The camera obtained with the paper placed inexactly: the base is really at (x, y, turn_deg) in its coordinates."""
    a = np.radians(turn_deg)
    r = true.R @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return TableCamera(true.K, true.dist, r, true.t - r @ [x, y, 0.0], SIZE)


def test_moving_the_base_undoes_a_crooked_sheet():
    w = SimWorld()
    true = camera(w)
    back = move_base(as_laid_out(true, *WRONG), *WRONG)
    assert np.allclose(back.R, true.R) and np.allclose(back.t, true.t)
    w.close()


def close(found):
    return (np.abs(found["at"] - WRONG) < [2.5, 2.5, 1.0]).all()


@pytest.mark.parametrize("cover", [None, (slice(None), slice(690, None)), (slice(630, None), slice(None))])
def test_the_arm_shows_where_the_base_is(cover):
    """With the arm parked askew and joint zero errors, the base must still be found. With a sleeve covering the right half, or the whole base covered, either still get it right or refuse."""
    w = SimWorld(cube=(600, 300, 0), plate=(700, -300), start_deg=(11.3, -101.5, 95.9, 72.6, 7.0), start_pct=2.6, offset_deg=ZERO_ERROR)
    photo, joints = w.frame()[0], w.read()
    if cover:
        photo[cover] = (40, 40, 40)
    found = find(photo, as_laid_out(camera(w), *WRONG), joints[:5], w.touch + joints[5] / 100 * w.span, **FAST)
    w.close()
    try:
        check(found)
    except CalibrationError:
        assert cover, found
    else:
        assert close(found), found
