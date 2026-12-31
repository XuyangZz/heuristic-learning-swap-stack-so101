import json

import cv2
import numpy as np
import pytest

from gso101.camera_cal import GOOD_PX, MIN_CORNERS, PLACES, SheetProblem, lifted, make_camera, merge, shift, solve
from gso101.config import ROOT
from gso101.table import BASE_FRONT_X_MM, BOARD, PAGE_MM, _R_BASE_BOARD, TableCamera, detect_board

CORNERS = np.asarray(BOARD.getChessboardCorners(), float)
GAP = PLACES["front"][0] - PAGE_MM[1] / 2 - BASE_FRONT_X_MM
MID = np.array([135.0, 94.5, 0])                       # centre of the pattern, 2.4 mm off the centre of the paper
ROUGH = {"focal_px": 720, "centre_px": (680, 366), "distortion": (0.10, -0.03), "above_mm": (269, 4, 557), "turn_deg": -3}
WORK = np.array([[x, y, 0.0] for x in (125, 180, 240, 300) for y in range(-200, 201, 50)])


def real_camera(rng) -> TableCamera:
    """A "true" camera that differs from the starting guess: focal length within 4%, centre off by a dozen or two pixels, mounted a little askew, with some distortion the guess lacks."""
    f = 720 * (1 + rng.uniform(-0.04, 0.04))
    k = np.array([[f, 0, 680 + rng.normal(0, 15)], [0, f * (1 + rng.uniform(-0.015, 0.015)), 366 + rng.normal(0, 10)], [0, 0, 1]])      # pixels need not be square
    r = cv2.Rodrigues(rng.normal(0, 0.03, 3))[0] @ make_camera(ROUGH, (1280, 720)).R
    return TableCamera(k, [rng.normal(0.1, 0.03), rng.normal(-0.03, 0.03), *rng.normal(0, 0.001, 2)], r, -r @ [269 + rng.normal(0, 15), rng.normal(4, 15), f / 1.293], (1280, 720))


def see(cam, rng, at, turn=0.0, height=0.0, curl=0.0):
    """Corners seen in the picture of a sheet lying flat at at. curl: how many mm one corner lifts."""
    p = (CORNERS + [13.5, 6, 0] - [PAGE_MM[0] / 2, PAGE_MM[1] / 2, 0]) @ _R_BASE_BOARD.T
    p = p @ cv2.Rodrigues(np.array([0, 0, turn]))[0].T + [*at, height]
    su, sv = rng.choice([-1, 1], 2)
    u, v = ((CORNERS - MID) / [135, 94.5, 1])[:, :2].T
    p[:, 2] += curl * np.clip(su * u + sv * v - 0.4, 0, None)**2 / 1.6**2
    return CORNERS.copy(), cam.project(p) + rng.normal(0, 0.15, (len(p), 2))


def three(cam, rng, **right):
    return {"front": see(cam, rng, PLACES["front"]),
            "left": see(cam, rng, np.add(PLACES["left"], rng.normal(0, 15, 2)), rng.normal(0, 0.1)),
            "right": see(cam, rng, np.add(PLACES["right"], rng.normal(0, 15, 2)), rng.normal(0, 0.1), **right)}


@pytest.mark.parametrize("seed", range(6))
def test_three_flat_sheets_are_enough(seed):
    """With a rough starting guess and a corner curled 3 mm, errors must stay within 1 mm on the table and 2 mm at cube height."""
    rng = np.random.default_rng(seed)
    cam = real_camera(rng)
    found = solve(three(cam, rng, curl=3.0), GAP, make_camera(ROUGH, (1280, 720)))
    assert found.meta["error_px"] < 0.4
    for height, limit in ((0, 1.0), (29, 2.0)):
        spots = WORK + [0, 0, height]
        assert np.linalg.norm(found.to_table(cam.project(spots), height) - WORK[:, :2], axis=1).max() < limit


@pytest.mark.parametrize("seed", range(4))
def test_a_sheet_that_is_not_on_the_desk_is_named(seed):
    rng = np.random.default_rng(seed)
    cam, rough = real_camera(rng), make_camera(ROUGH, (1280, 720))
    sheets = three(cam, rng, height=40.0)
    assert lifted(sheets["right"], sheets["front"], rough) > 25 and abs(lifted(sheets["left"], sheets["front"], rough)) < 15
    with pytest.raises(SheetProblem) as problem:
        solve(sheets, GAP, rough)
    assert problem.value.place == "right" and problem.value.error_px > GOOD_PX


def test_the_real_sheets_are_accepted_at_once():
    """Real corners from the site on 2026-12-23. The pixel aspect was not modelled then: error 0.6, falsely reporting "the straight-ahead sheet is not flat" and making the person retake it several times for nothing."""
    data = json.loads((ROOT / "tests" / "data" / "board" / "real_sheets.json").read_text())
    cam = solve({k: (np.array(v["board_mm"]), np.array(v["px"])) for k, v in data.items()}, 128.0, make_camera(ROUGH, (1280, 720)))
    assert cam.meta["error_px"] < 0.45
    assert cam.K[1, 1] / cam.K[0, 0] == pytest.approx(1.010, abs=0.002) and abs(cam.centre[2] - 557) < 8


def test_an_unknown_lens_gets_its_focal_length_from_the_measured_height():
    """Someone else's webcam: the settings only say where it is, measured with a tape. Flat sheets cannot tell a long lens
    from a high camera, so the focal length must come from that height (here 1 cm off) and the size of the pattern."""
    rng = np.random.default_rng(3)
    true_f, true_height = 900.0, 600.0                          # the starting guess is 0.6 x width = 768
    cam = make_camera({"focal_px": true_f, "centre_px": (655, 352), "distortion": (0.06, -0.02), "above_mm": (280, 10, true_height), "turn_deg": 2}, (1280, 720))
    rough = make_camera({"above_mm": (300, 0, 590), "turn_deg": 0}, (1280, 720))
    assert rough.meta["focal_from_height_mm"] == 590
    found = solve(three(cam, rng), GAP, rough)
    assert found.meta["error_px"] < 0.4 and found.K[0, 0] == pytest.approx(true_f, rel=0.03)
    for height, limit in ((0, 1.0), (29, 2.0)):
        spots = WORK + [0, 0, height]
        assert np.linalg.norm(found.to_table(cam.project(spots), height) - WORK[:, :2], axis=1).max() < limit


def test_gap_moves_the_whole_desk():
    rng = np.random.default_rng(1)
    cam = real_camera(rng)
    sheets, rough = three(cam, rng), make_camera(ROUGH, (1280, 720))
    px = cam.project([[240.0, 50, 0]])
    near, far = (solve(sheets, gap, rough).to_table(px)[0] for gap in (100.0, 110.0))
    assert np.allclose(far - near, [10, 0], atol=0.05)


def test_merge_drops_misread_corners():
    rng = np.random.default_rng(2)
    _, px = see(real_camera(rng), rng, PLACES["left"], curl=5.0)
    shots = [(CORNERS, px + rng.normal(0, 0.2, px.shape)) for _ in range(9)] + [(CORNERS[:20], px[:20] + 50)]      # one frame is read entirely wrong
    hidden = [30, 31, 32, 39, 40, 41, 48, 49, 50]      # a patch near the middle of the bottom edge is always hidden by the gripper and misread in every frame
    wrong = rng.choice([-1, 1], (9, 2)) * rng.uniform(3, 10, (9, 2))
    for s in shots[:9]:
        s[1][hidden] += wrong
    pts, found = merge(shots)
    assert len(pts) >= 42 and not {tuple(p) for p in pts} & {tuple(p) for p in CORNERS[hidden]}
    keep = [int(np.flatnonzero((CORNERS == p).all(1))[0]) for p in pts]
    assert np.abs(found - px[keep]).max() < 0.4


def test_shift():
    rng = np.random.default_rng(3)
    a = (CORNERS, rng.uniform(100, 600, (54, 2)))
    assert shift(a, (CORNERS, a[1] + [3, 4])) == pytest.approx(5) and shift(a, None) == np.inf


@pytest.mark.parametrize("name", ["held_16", "held_37", "held_59"])
def test_real_photos_are_read_almost_completely(name):
    """Photos taken on site on 2026-12-23, the paper held in a hand and slightly bent (the hands are painted out). Broken detection parameters show up here first."""
    found = detect_board(cv2.imread(str(ROOT / "tests" / "data" / "board" / f"{name}.jpg")))
    assert len(found[0]) >= 46 > MIN_CORNERS


def test_an_empty_desk_has_no_board():
    assert detect_board(np.full((720, 1280, 3), 120, np.uint8)) is None
