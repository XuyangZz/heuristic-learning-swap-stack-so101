"""Where things may stand on a rig (tools/range.py): what the arm reaches and the overhead camera sees whole."""
import sys

import cv2
import numpy as np
import pytest

from gso101 import reach
from gso101.config import ROOT, sim_rig
from gso101.table import Table
from tools import range as tool


@pytest.fixture
def cam():
    return Table.load(ROOT / "tests/data/sim_table.json").camera


def rig(far):
    out = sim_rig()
    out["workspace"]["far_mm"] = far
    return out


def usable(cam, far, turns=109.0):
    places = reach.survey(cam, rig(far), turns)
    return sum(p["cm2"] for p in places if not p["why"]), sum(p["cm2"] for p in places), {p["why"] for p in places}


def test_leaning_out_makes_the_area_several_times_larger(cam):
    near, all_near, why = usable(cam, 0)
    far, all_far, why_far = usable(cam, 420)
    assert 250 < near < all_near < 700 and 1500 < far < all_far < 2400 and far > 3 * near
    assert "beside" in why and "beside" not in why_far and {"folded", "hidden"} <= why & why_far            # next to the base nothing is looked at unless the hand may lean out


def test_what_the_survey_calls_usable_is_in_the_picture_whole(cam):
    for p in reach.survey(cam, rig(420), 109.0)[::7]:
        x, y = reach.at(p["r"], p["b"])
        px = cam.project([[*cam.from_robot((x + 32 * np.cos(a), y + 32 * np.sin(a))), z] for a in np.linspace(0, 6.28, 9) for z in (0.0, 41.0)])
        whole = px.min() > 0 and px[:, 0].max() < cam.size[0] and px[:, 1].max() < cam.size[1]
        assert whole or p["why"] == "picture"


def test_a_lower_camera_sees_less_and_says_how_to_hang_it(cam):
    low = reach.moved(cam, 0.0, 0.0, -120.0)
    assert usable(low, 420)[0] < 0.85 * usable(cam, 420)[0]
    back, left, up = reach.better_place(low, rig(420), 109.0)
    fixed = reach.moved(low, back, left, up)
    assert up > 0 and not [p for p in reach.survey(fixed, rig(420), 90.0) if p["why"] == "picture" and p["r"] < 390 and abs(p["b"]) < 85]


def test_the_arm_only_goes_where_its_base_joint_turns(cam):
    assert max(abs(p["b"]) for p in reach.survey(cam, rig(420), 60.0)) < 60


def test_the_tool_shows_the_simulated_desk_without_anything_of_ones_own(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(tool, "load_rig", lambda: pytest.fail("needs no rig file"))
    monkeypatch.setattr(sys, "argv", ["range.py", "--sim"])
    tool.main()
    assert "41 cm leaning" in capsys.readouterr().out and len(list((tmp_path / "runs").glob("*_range.jpg"))) == 1


def test_the_tool_draws_on_a_stored_picture_without_the_arm(cam, monkeypatch, tmp_path, capsys):
    """Nothing moves, and no camera is needed with --photo."""
    photo, table = tmp_path / "desk.jpg", tmp_path / "config" / "table.json"
    cv2.imwrite(str(photo), np.full((cam.size[1], cam.size[0], 3), (90, 120, 40), np.uint8))
    Table(cam).save(table)
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(tool, "load_rig", lambda: rig(420))
    monkeypatch.setattr(tool, "table_path", lambda rig, real: table)
    monkeypatch.setattr(sys, "argv", ["range.py", "--photo", str(photo)])
    tool.main()
    said, drawn = capsys.readouterr().out, list((tmp_path / "runs").glob("*_range.jpg"))
    assert all(word in said for word in ("above the desk", "sideways", "usable", "%")) and len(drawn) == 1
    img = cv2.imread(str(drawn[0])).astype(int)
    assert (np.abs(img - cv2.imread(str(photo)).astype(int)).sum(2) > 40).mean() > 0.15                      # the areas are drawn in colour
