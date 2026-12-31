import cv2
import numpy as np
import pytest

from gso101.config import ROOT
from gso101.kinematics import PAN_AXIS_X
from gso101.table import Table
from gso101.vision import Scene, _silhouette, newly_on, outline_points
from sim.history import camera
from sim.rehearse import sim_camera
from sim.world import SimWorld
from hands import camera as camera_of

@pytest.mark.parametrize("name", ["first_000", "first_025", "first_055", "first_090", "last_000", "last_060"])
def test_finds_cube_and_plate_in_real_photos(real_frames, rig, task, name):
    s = Scene(real_frames[name], camera(name), rig)
    cube, plate = s.find("cube", task["objects"]["cube"]), s.find("plate", task["objects"]["plate"])
    assert cube and plate, s.notes
    gap = np.hypot(cube.xy_mm[0] - plate.xy_mm[0], cube.xy_mm[1] - plate.xy_mm[1])
    assert (gap < 50) == name.startswith("last")


DATA = ROOT / "tests" / "data"


def real(name, rig, **kw):
    return Scene(cv2.imread(str(DATA / name)), Table.load(DATA / "real_table.json").camera, rig, **kw)


def test_a_real_white_cube_is_found_without_knowing_its_colour(rig, task):
    """A real photo with a white cube at the right edge, partly cut off: a bright top and a grey shaded side, both must be counted."""
    s = real("white_cube.jpg", rig, shadow=False)
    s.visible[:] = 1
    f = s.find("cube", {**task["objects"]["cube"], "min_visible": 0.3}, near_px=(1255, 538))
    assert f and f.score > 0.92, s.notes


@pytest.mark.parametrize("white", [False, True])
@pytest.mark.parametrize("nudge, bright", [((0, 0), 1.0), ((4, -3), 1.0), ((0, 0), 0.92)])
def test_before_and_after_show_what_was_put_on_the_plate(rig, task, white, nudge, bright):
    """Two real photos before and after letting go. white: only the red channel inside the plate, so the red cube becomes white, nearly the colour of the white plate.

    Must also see it if the plate was nudged a little or the photo is a bit darker.
    """
    before, after = (cv2.imread(str(DATA / n)) for n in ("place_before.jpg", "place_after.jpg"))
    cam, plate, cube = Table.load(DATA / "real_table.json").camera, task["objects"]["plate"], task["objects"]["cube"]
    truth = Scene(after, cam, rig).find("cube", {**cube, "colour": "red"})
    if white:
        spot = Scene(after, cam, rig).find("plate", plate)
        zone = cv2.fillConvexPoly(np.zeros(after.shape[:2], np.uint8), _silhouette(cam, outline_points(plate["shape"]), *spot.xy_mm, 0).astype(np.int32), 1) > 0
        for im in (before, after):
            im[zone] = im[..., 2][zone][:, None]
    before = cv2.warpAffine(before, np.float32([[1, 0, nudge[0]], [0, 1, nudge[1]]]), (1280, 720), borderMode=cv2.BORDER_REPLICATE)
    after = (after * bright).astype(np.uint8)
    at, why = newly_on(Scene(before, cam, rig), Scene(after, cam, rig), plate, cube)
    assert at and np.hypot(at[0] - truth.xy_mm[0], at[1] - truth.xy_mm[1]) < 6, why
    assert newly_on(Scene(before, cam, rig), Scene(before, cam, rig), plate, cube)[0] is None         # nothing put down


def test_two_cubes_are_not_mixed_up(rig, task):
    """Two cubes of the same size on the table: without a pointer, say they cannot be told apart; with one, take that one."""
    w = SimWorld(cube=(250, 90, 10), plate=(240, -110))
    picture = w.frame()[0]
    cam = camera_of(w)
    u, v = (int(round(c)) for c in cam.project([[250, 90, 14.5]])[0])
    two = picture.copy()
    two[v - 40 - 170:v + 40 - 170, u - 40:u + 40] = picture[v - 40:v + 40, u - 40:u + 40]
    s = Scene(two, cam, rig)
    assert s.find("cube", task["objects"]["cube"]) is None and "more than one" in s.notes[-1]
    f = s.find("cube", task["objects"]["cube"], near_px=(u, v))
    assert f and np.hypot(f.xy_mm[0] - 250, f.xy_mm[1] - 90) < 2
    w.close()


def test_pink_shadow_on_the_plate_is_not_part_of_the_cube(rig, task):
    """A real photo after placing on 2026-12-24: the white plate tints the cube's shadow pink; counted in, the outline matches only 0.83 and the cube would be reported missing."""
    s = real("pink_shadow.jpg", rig)
    cube, plate = s.find("cube", task["objects"]["cube"]), s.find("plate", task["objects"]["plate"])
    assert cube and plate and cube.score > 0.92, s.notes
    assert abs(np.hypot(cube.xy_mm[0] - plate.xy_mm[0], cube.xy_mm[1] - plate.xy_mm[1]) - 9.6) < 2


def test_wrong_size_is_reported(real_frames, rig, task):
    """With a colour given, a size off by 15% must be pointed out. Without one the sides are optional, so only larger errors are caught."""
    s = Scene(real_frames["first_000"], camera("first_000"), rig)
    for colour, mm in (("red", 34), ("any", 40), ("any", 21)):
        spec = {**task["objects"]["cube"], "colour": colour, "shape": {"type": "box", "size_mm": [mm] * 3}}
        assert s.find("cube", spec) is None, (colour, mm)
        assert colour == "any" or "measure the real object" in s.notes[-1]


def test_partly_hidden_plate_is_still_located(bench, rig, task):
    world, robot = bench
    world.set_plate(236, -62)                    # the plate reaches into the area hidden by the arm
    world.set_cube(230, 120, 0)
    s = robot.look()
    f = s.find("plate", task["objects"]["plate"])
    assert f and np.hypot(*(robot.cam.to_robot(f.xy_mm) - [236, -62])) < 4
    world.set_cube(224, 24, 0)                   # a cube with a corner hidden is not grabbed; ask to move it
    s = robot.look()
    assert s.find("cube", task["objects"]["cube"]) is None and s.notes


def test_green_mat_is_not_an_object(real_frames, rig, task):
    s = Scene(real_frames["first_000"], camera("first_000"), rig)
    assert s.find("cube", task["objects"]["cube"], near_px=(640, 150)) is None


def test_resolution_mismatch_is_refused(real_frames, rig):
    with pytest.raises(ValueError, match="calibrate again"):
        Scene(real_frames["first_000"][:480, :640], camera("first_000"), rig)


def test_calibration_and_localisation_end_to_end(rig, task):
    rng = np.random.default_rng(5)
    w = SimWorld()
    cam = sim_camera(w, rng, shift=(0, 0, 0))
    truth = camera_of(w)
    spots = np.array([[x, y, 0.0] for x in (130, 210, 290) for y in (-200, -100, 0, 100, 200)])
    assert np.abs(cam.to_table(truth.project(spots)) - spots[:, :2]).max() < 0.7           # accurate everywhere on the table
    for x, y, yaw in ((250, 90, 10), (300, -60, -35), (200, 120, 40)):
        w.set_cube(x, y, yaw)
        f = Scene(w.frame()[0], cam, rig).find("cube", task["objects"]["cube"])
        assert np.hypot(f.xy_mm[0] - x, f.xy_mm[1] - y) < 1.5
        assert abs((f.yaw_deg - yaw + 45) % 90 - 45) < 4
    back = cam.to_table(cam.project([[250, 90, 0], [180, -100, 0]]))
    assert np.allclose(back, [[250, 90], [180, -100]], atol=0.05)
    w.close()


def test_far_out_to_the_side_the_cube_looks_bigger(rig, task):
    """There the camera sees its sides as well. With one size limit for the whole picture, that of its middle, the cube was
    thrown out as too big: with this camera at 57 of 144 places and turns, and that stopped the far calibration half way."""
    w = SimWorld(cube=(250, 80, 20), plate=(560, -250), cam=(319.7, -25.6, 582.8, -2.1, 1.4, -0.6), f=694.9, aspect=1.0016,
                 centre=(616.3, 364.1), dist=(0.125, -0.018, 0, 0))
    far = {**rig, "workspace": {**rig["workspace"], "far_mm": 420.0}}
    for r, bearing, yaw in ((376, -70, 30), (376, -70, 60), (408, -62, 45), (408, 70, 45), (320, 70, 45)):
        x, y = PAN_AXIS_X + r * np.cos(np.radians(bearing)), r * np.sin(np.radians(bearing))
        w.set_cube(x, y, yaw)
        s = Scene(w.frame()[0], camera_of(w), far)
        f = s.find("cube", task["objects"]["cube"])
        assert f and np.hypot(f.xy_mm[0] - x, f.xy_mm[1] - y) < 1.5, (r, bearing, yaw, s.notes)
    w.close()
