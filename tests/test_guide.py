import json

import numpy as np
import pytest

import tools.calibrate as cal
import tools.guide as tool
from gso101.camera_cal import make_camera
from gso101.table import Table
from hands import SIZE, camera, lay
from sim.rehearse import rough_guess
from sim.world import SimWorld


@pytest.fixture
def world():
    w = SimWorld()
    yield w
    w.close()


@pytest.fixture
def guide(monkeypatch, tmp_path, rig, world):
    monkeypatch.setattr(cal, "ROOT", tmp_path)
    return tool.Guide(rig, tmp_path, rough_guess(world, np.random.default_rng(4)))


def feed(guide, image, times=tool.STILL):
    for _ in range(times):
        guide.feed(image)


def front(guide, image, gap="112"):
    feed(guide, image)
    assert guide.state()["good"], guide.state()
    guide.command({"do": "shoot", "gap": gap})
    feed(guide, image, 8)


def test_following_the_page_from_start_to_finish(guide, world, rig, tmp_path):
    """Follow the page's instructions three times. A crooked or offset sheet must still pass, and the final camera position must be right."""
    feed(guide, lay(world))
    assert guide.step == "ready" and not guide.sheets                    # no photos before Start is pressed
    guide.command({"do": "start"})
    guide.command({"do": "shoot", "gap": "112"})
    assert guide.order is None                                           # pressing before the paper is seen does not count
    feed(guide, lay(world, gap=112, turn=180))
    assert "upside down" in guide.state()["hint"] and not guide.state()["good"]
    feed(guide, lay(world, gap=112, turn=35))
    assert "crooked" in guide.state()["hint"]
    image = lay(world, gap=112)
    feed(guide, image)
    assert guide.state()["good"]
    guide.command({"do": "shoot", "gap": "11.2"})                        # centimetres taken for millimetres
    assert "not cm" in guide.state()["error"] and guide.order is None
    front(guide, image)
    assert guide.step == "left", guide.state()

    feed(guide, image, 30)                                               # the paper is still where it was; does not count
    assert guide.step == "left" and "into the left orange box" in guide.state()["hint"]
    feed(guide, lay(world, "left", turn=12, push=(20, -25)))
    assert guide.step == "right" and guide.state()["taken"] == ["front", "left"]
    feed(guide, lay(world, "right", turn=-95, push=(-15, 20)))           # sideways is fine too
    assert guide.step == "done", guide.state()

    cam = Table.load(tmp_path / rig["files"]["table"]).camera
    spots = np.array([[x, y, 0.0] for x in (130, 210, 290) for y in (-200, -100, 0, 100, 200)])
    assert np.abs(cam.to_table(camera(world).project(spots)) - spots[:, :2]).max() < 0.7
    high = spots + [0, 0, 29]
    assert np.linalg.norm(cam.to_table(camera(world).project(high), 29) - spots[:, :2], axis=1).max() < 1.5
    assert guide.picture(image).shape == image.shape and (tmp_path / "grid.jpg").exists()
    assert {p.stem for p in tmp_path.glob("*.jpg")} == {"front", "left", "right", "grid"}

    guide.command({"do": "again"})                                       # blue lines wrong: redo only the straight-ahead sheet
    assert guide.step == "front" and guide.state()["taken"] == ["left", "right"]
    front(guide, lay(world, gap=95), "95")
    assert guide.step == "done"
    guide.command({"do": "finish"})
    assert guide.step == "end"


def test_hints_say_what_to_do(guide, world):
    guide.command({"do": "start"})
    front(guide, lay(world, gap=112))
    for push, way in (((0, 95), "right"), ((0, -95), "left"), ((-95, 0), "up"), ((95, 95), "right and down")):
        feed(guide, lay(world, "left", push=push))
        assert guide.state()["hint"].startswith("move it a bit further " + way), (push, guide.state()["hint"])
    held = [lay(world, "left", height=60, push=(0, y)) for y in (0, 1.5)]
    for n in range(tool.SURE + 10):                                      # held in the hand: however steady, it shakes a little
        feed(guide, held[n % 4 == 0], 1)
        assert guide.step == "left" and "flat on the desk" in guide.state()["hint"]
    moving = [lay(world, "left", push=(0, y)) for y in (0, 3)]
    for n in range(tool.STILL * 2):                                      # put down, but the hand is still moving
        feed(guide, moving[n % 2], 1)
    assert guide.step == "left" and "keep still" in guide.state()["hint"]
    world.boards = []
    feed(guide, world.frame()[0], 1)
    assert guide.state()["hint"] == "no calibration board visible yet"


def test_a_wrong_guess_about_height_never_blocks(guide, world, monkeypatch):
    """The starting lens guess is rough and may see a flat sheet as floating. If the paper stays still, shoot anyway; never get stuck here."""
    monkeypatch.setattr(tool, "OFF_DESK_MM", -50)
    guide.command({"do": "start"})
    front(guide, lay(world, gap=112))
    feed(guide, lay(world, "left"), tool.STILL + 5)
    assert guide.step == "left" and "flat on the desk" in guide.state()["hint"]
    feed(guide, lay(world, "left"), tool.SURE)
    assert guide.step == "right"


def test_one_flickering_corner_does_not_block(guide, world, monkeypatch):
    """On the real arm a few corners always jitter; that must not make it say the paper is moving forever."""
    real, n = tool.detect_board, iter(range(10**6))

    def shaky(image):
        found = real(image)
        found[1][7] += 6.0 * (next(n) % 2)
        return found
    monkeypatch.setattr(tool, "detect_board", shaky)
    guide.command({"do": "start"})
    front(guide, lay(world, gap=112))
    assert guide.step == "left", guide.state()


def test_moving_while_the_photo_is_taken_only_asks_to_press_again(guide, world):
    guide.command({"do": "start"})
    still, moved = lay(world, gap=112), lay(world, gap=112, push=(4, 0))
    feed(guide, still)
    guide.command({"do": "shoot", "gap": "112"})
    feed(guide, still, 4)
    feed(guide, moved, 4)
    assert guide.step == "front" and 'press "Take photo" again' in guide.state()["error"]
    front(guide, moved)
    assert guide.step == "left" and not guide.state()["error"]


@pytest.fixture
def bad_right(guide, world, monkeypatch):
    """The third sheet was not flat on the desk and this went unnoticed when shooting. Returns the action used to set up the retake."""
    monkeypatch.setattr(tool, "OFF_DESK_MM", 1e9)

    def take(height):
        guide.command({"do": "start"})
        front(guide, lay(world, gap=112))
        feed(guide, lay(world, "left"))
        feed(guide, lay(world, "right", height=height))
    return take


def test_a_bad_sheet_is_the_only_one_taken_again(guide, world, bad_right):
    """On a mismatch say which sheet, retake only that one, and shoot only after a person has touched the paper."""
    bad_right(60)
    s = guide.state()
    assert s["step"] == "right" and s["taken"] == ["front", "left"] and s["error"].startswith("the right sheet is not flat on the desk") and s["retake"]
    feed(guide, lay(world, "right", height=60), 30)
    assert guide.step == "right" and "press the paper flat" in guide.state()["hint"]     # nobody touched the paper, so it does not shoot
    feed(guide, lay(world, "right", push=(3, 6)))
    assert guide.step == "done", guide.state()


def test_retaking_the_first_photo_needs_the_sheet_back_in_front(guide, world):
    """Happened on site on 2026-12-23: retaking the straight-ahead one with the paper still on the right, pressing "Take photo" accepted the right-hand sheet as the straight-ahead one."""
    guide.command({"do": "start"})
    for place in ("right", "left"):
        feed(guide, lay(world, place))
        assert "into the front orange box" in guide.state()["hint"] and not guide.state()["good"]
        guide.command({"do": "shoot", "gap": "112"})
        assert guide.order is None and not guide.sheets
    for gap in (60, 112, 170):
        feed(guide, lay(world, gap=gap))
        assert guide.state()["good"], (gap, guide.state()["hint"])


def test_never_asks_for_more_than_four_photos(guide, world, tmp_path, bad_right):
    """If one retake does not fix it, stop; never keep asking for photos."""
    bad_right(60)
    feed(guide, lay(world, "right", height=60, push=(5, 5)))
    assert guide.step == "stuck", guide.state()
    assert len([p for p in tmp_path.glob("*.jpg")]) == 4 and not (tmp_path / "config").exists()
    saved = json.loads((tmp_path / "solve_2.json").read_text())          # all data is kept, so the cause can be found later
    assert set(saved["sheets"]) == {"front", "left", "right"} and "right" in saved["problem"]
    feed(guide, lay(world, "right"), 30)
    assert guide.step == "stuck"
    guide.command({"do": "restart"})
    assert guide.step == "front" and not guide.state()["taken"]


def test_slightly_off_after_a_retake_is_kept_with_a_note(guide, world, bad_right):
    bad_right(25)
    assert guide.step == "right" and guide.state()["error"], guide.state()
    feed(guide, lay(world, "right", height=25, push=(5, 5)))
    assert guide.step == "done" and "a bit high" in guide.state()["result"], guide.state()


def test_demo_walks_through_and_saves_nothing(guide, tmp_path):
    """The demo must run to the end by itself, write no files and return to the ready page."""
    desk = np.full((720, 1280, 3), (110, 135, 60), np.uint8)
    demo, seen = tool.Demo(guide.rig), []
    for _ in range(600):
        assert demo.show(desk, 0.2).shape == desk.shape
        seen += [demo.guide.step] * (demo.guide.step not in seen)
        if demo.over:
            break
    assert demo.over and seen == ["front", "left", "right", "done"], (seen, demo.guide.state())
    assert not list(tmp_path.iterdir())
    stage = tool.Stage(guide)
    stage.command({"do": "demo"})
    stage.show(desk)
    assert stage.state()["demo"] and stage.state()["step"] == "front"
    stage.command({"do": "stop"})
    stage.show(desk)
    assert not stage.state()["demo"] and stage.state()["step"] == "ready"


def test_page_is_complete():
    html = tool.page()
    assert "{{" not in html and html.count("data:image/") == len(tool.PICTURES)
    for step in ("ready", "front", "left", "right", "done", "stuck", "end"):
        assert f'<article id="{step}"' in html


def test_frames_fit_in_the_picture_and_miss_the_arm(rig):
    """With nothing measured, and with a measured camera (the authors'), all three orange boxes are fully in the picture
    and clear of the arm's base."""
    measured = make_camera({"focal_px": 705, "aspect": 1.01, "centre_px": [679, 352], "distortion": [0.158, -0.156],
                            "above_mm": [300, -24, 557], "turn_deg": -8.2}, SIZE)
    base = np.array([(x, y, 0) for x in (-22, 100) for y in (-45, 45)], float)
    for cam in (tool.rough_camera(rig), measured):
        arm = cam.project(base)
        for place in tool.PLACES:
            box = tool.outline(cam, place)
            assert box.min() > 20 and (box < np.subtract(SIZE, 20)).all(), (place, box.round())
            assert (box.max(0) < arm.min(0)).any() or (box.min(0) > arm.max(0)).any(), (place, box.round(), arm.round())
