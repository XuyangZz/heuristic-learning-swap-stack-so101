"""Calibrate the far part of the desk, where the hand leans out (workspace.far_mm). Run after the near calibration.

The near calibration (arm_cal.py) puts the cube down within 27 cm of the arm, and what it finds does not simply carry on
to 40 cm: the lens, the camera's tilt and the arm's own give bend the picture slowly, and a small error in a scale fitted
near the arm is a centimetre out there (2026-12-30: 12 mm on the left of the authors' desk). So measure there as well:

1. Hold the open hand out low over the desk and look for it in the photo: how far photo and leaning hand are apart.
2. Touch the desk a few times with the hand leaning out, near the arm and far from it: how much lower the stretched arm hangs than it reads.
3. Put the cube down all over the reach, near and far, and look where the photo sees it.

The first is needed because the third cannot show it: a hand that is 8 mm short takes the cube 8 mm short and puts it down 8 mm short, and the photo agrees. Taking hold of something by
its edge is where it shows (2026-12-31, real arm: the fingers came down on the empty slot instead of the bar, then caught the box by its corner and pushed it away).
Where it came from: mostly the scale of the photo. The arm had calibrated the overhead camera with its own hand near the base, and there it moves 99 mm where its joints say 96. So on the right the
photo puts things some 2 % too near. Near the base the hand is off alike and nothing shows; leaning far out its joints are right, and it stopped 6 to 9 mm short of what it was sent to. On the left
it was much less (about 3 mm at 35 cm), and why is not known yet. So both sides are looked at, and each is made up for by itself.

How a placement is measured: closing pushes the cube against the fixed finger, so along the closing direction the joints
say exactly where the cube is. Across it the cube stays in the hand where it was taken, and the photo from before says
where that was. Far out the fingers can only close straight across the arm (skills.ACROSS), so in-out comes from this
chain, which starts near the arm where the upright hand closes in-out. From one place to the next the hand keeps the same
lean: the cube is let go level and does not roll.

The result is one smooth correction over the whole reach (table.smooth) on top of the near calibration.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from . import things
from .kinematics import FIXED_FACE_X, PAN_AXIS_X, Kinematics, Unreachable, grasp_point
from .outline import HALO_PX, ArmShape, hand_off
from .safety import SafetyError, Surface
from .self_cal import _photo
from .skills import Robot, SkillError
from .table import HALF_MM, MIDDLE_MM, smooth

# where the open hand is held for the camera: (mm from the pan axis, bearing deg, lean deg), with about the lean things are taken with there. Not straight ahead and not a little to the left: there
# the wrist camera and its cable are between the overhead camera and the finger (on the authors' arm)
HANDS = [(300, -45, 40), (300, -27, 40), (300, -12, 45), (345, -14, 50), (345, -30, 50), (345, -47, 45), (385, -38, 55), (385, -20, 55), (410, -14, 60), (410, -28, 60),
         (385, 50, 55), (385, 58, 55), (345, 60, 45), (345, 51, 45), (300, 55, 40), (300, 62, 40)]
HAND_MM, OPEN_MM, LYING_MM = 30.0, 30.0, 45.0        # mm: how high above the desk, how far open, and how tall something forgotten on the desk may be
SEEN, FEWEST, A_SIDE = 0.7, 6, 2                    # a picture counts if outline.hand_off matches this well; so many are needed, and so many on either side to tell left from right
TAKES_OVER = 5.0                # mm: beyond the upright hand's reach, over this distance, the correction comes in
STRANGE = 20.0                  # mm: a hand farther than this from where the joints put it means something else is wrong
# where to touch: (mm from the pan axis, bearing deg). The hand leans TOUCH_LEAN every time. Leaning, it is not the middle of the fingertip that touches first but
# its lower edge, and how much lower that is depends on the fingers. So the first three are near the arm, where the height of the desk is known already
TOUCHES = [(252, -36), (252, 36), (255, 5), (320, -8), (345, 42), (390, 18), (390, -20), (345, -42)]
TOUCH_LEAN = 45.0
# Where the cube goes, one after the other: (mm from the pan axis, bearing deg, lean deg, turn deg). Lean 0 is the upright hand; it closes in-out, turned by turn: letting go
# pushes the cube a little along the closing direction, and only with different turns can that be told from the photo being off. The leaning hand closes straight across.
# The cube is taken with the lean it is then put down with. A small error in the elbow zero makes the hand read differently far out when it leans differently, except at
# about 195 mm (upright or 30), 320 mm (30 or 45) and 375 mm (45 or 60), so that is where the lean changes. The first place only squares the cube up
PLACES = [(225, -15, 0, 0), (240, 8, 0, 75), (195, 33, 0, 0), (320, 27, 30, 0), (376, 50, 45, 0), (408, 35, 60, 0), (376, 10, 60, 0), (322, -6, 45, 0), (376, -26, 45, 0),
          (408, -38, 60, 0), (376, -55, 60, 0), (322, -40, 45, 0), (196, -34, 30, 0), (245, -14, 0, -75), (195, -36, 0, 0), (318, -22, 30, 0), (374, -8, 45, 0), (322, 12, 45, 0),
          (198, 32, 30, 0), (238, 24, 0, -75), (225, 0, 0, 75)]
PARK = {0.0: 230.0, 15.0: 230.0, 30.0: 260.0, 45.0: 290.0, 60.0: 330.0, 70.0: 360.0}          # where to put the cube back, by lean, if a place cannot be reached
LARGE = 300.0                   # mm2: something smaller than this on the desk is a mark or a thread
HOT, COOL = 55.0, 50.0          # degrees C: fold up and wait at the first, go on at the second; at 60 the arm refuses to move. Measured on 2026-12-31: at work the shoulder warms by half a degree a minute,
                                # holding still stretched out by up to 8; folded it cools by half a degree a minute, and with the torque on it never gets much below 45. Down to 46 took a quarter of an hour
NOISE = 1.2                     # mm: how well one placement is measured
# mm: how far letting go may shift the cube: upright, along the closing direction; leaning, along it; leaning, away from the arm; the same per mm that it drops
SLIPS = np.array([2.0, 2.0, 0.5, 1.0])
# mm: here the near calibration is right to about this much. The arm's own (tools/self_calibrate.py) is some 3 mm off on the real arm, and so is any after a small bump; taken as
# right to 0.4, such a 3 mm stayed in, near and far (2 to 5 mm in 8 simulated rigs); like this 1 mm is left
ANCHOR_MM, ANCHORED = (250.0, 0.0), 2.5
SIZE = np.array([10.0, 8.0, 8.0, 6.0, 6.0, 6.0])        # mm: roughly how big each term of the correction may be, see table.smooth
WORST = 25.0                    # mm: a correction bigger than this anywhere in reach means something else is wrong
HELPS = 0.75                    # the correction must bring the error down at least to this part of what it was


def spot(radius, bearing) -> np.ndarray:
    b = np.radians(bearing)
    return np.array([PAN_AXIS_X + radius * np.cos(b), radius * np.sin(b)])


def in_the_way(robot: Robot, name: str | None, spec: dict | None):
    """The hand goes over the whole reach, so only the cube may stand there (name None: nothing at all). Returns (the scene, where the cube is, everything else within reach as things.Thing)."""
    scene, others, at = robot.look(), [], np.array([-999.0, 0.0])
    if name is not None:
        cube = scene.find(name, spec)
        if cube is None:
            raise SkillError("not_found", f"cannot see the {name}: " + ("; ".join(scene.notes) or "nothing like it on the desk"))
        at = np.asarray(robot.cam.to_robot(cube.xy_mm), float)
    for thing in things.split(scene, LARGE):
        edge = thing.low - [PAN_AXIS_X, 0.0]                      # its outline, seen from the pan axis
        near = edge[np.hypot(*edge.T).argmin()]
        if np.hypot(*(thing.xy - at)) > 45.0 and np.hypot(*near) < robot.env.far + 25.0 and abs(np.degrees(np.arctan2(near[1], near[0]))) < 75.0:
            others.append(thing)
    return scene, at, others


def draw_reach(img, cam, far_mm: float, plan=None):
    """Draw how far the hand goes and where the cube will be put down, on an overhead picture."""
    def line(points, colour, width):
        cv2.polylines(img, [np.round(cam.project([[*cam.from_robot(p), 0.0] for p in points])).astype(np.int32)], False, colour, width, cv2.LINE_AA)

    line([spot(far_mm + 25.0, b) for b in range(-75, 76, 3)], (0, 140, 255), 3)
    for side in (-75, 75):
        line([spot(r, side) for r in range(120, int(far_mm) + 26, 20)], (0, 140, 255), 3)
    for i, (radius, bearing, lean, _) in enumerate(PLACES if plan is None else plan):
        x, y = np.round(cam.project([[*cam.from_robot(spot(radius, bearing)), 0.0]])[0]).astype(int)
        cv2.circle(img, (int(x), int(y)), 13, (255, 120, 0) if lean else (0, 170, 0), 2, cv2.LINE_AA)
        cv2.putText(img, str(i + 1), (int(x) - 8, int(y) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def cool(robot: Robot, say=print) -> None:
    """If a servo is hot, fold up and wait until it has cooled down. Not while holding something."""
    def hottest():
        return max((getattr(robot.arm, "health", dict)() or {}).get("temperature_c", {}).values(), default=0.0)

    if hottest() < HOT:
        return
    say(f"  a servo is at {hottest():.0f} C; folding up until it is at {COOL:.0f}. That takes up to ten minutes; then the arm goes on by itself, so do not leave, and keep your hands away")
    robot.rest()
    while hottest() > COOL:
        time.sleep(20)


def put_away(robot: Robot) -> None:
    """Something went wrong. Stretched out, the arm must not just stop: holding itself there overheats the shoulder within minutes. Come back, and if the cube is still in
    the hand, let it drop from low above the desk; how it lands does not matter. Then fold up."""
    if robot.holding:
        robot.ready()
        robot.holding.update(lean=0.0, skew=0.0, off_mm=[0.0, 0.0])
        robot.place(spot(210, 0), 12.0)
    robot.rest()


# ---- where the hand really is out there ----
def _clear_of(keep_away, radius, bearing):
    """That bearing, or one beside it, so that the hand stays clear of what stands at keep_away."""
    return next((b for b in (bearing, bearing + 18, bearing - 18, bearing + 30, bearing - 30)
                 if keep_away is None or min(np.hypot(*(spot(r, b) - keep_away)) for r in (radius, radius - 50)) > 75.0), bearing)


def collect_hands(robot: Robot, keep_away=None, say=print, plan=HANDS, folder=None) -> list[dict]:
    """Hold the open hand low over the desk at these places and look for it in the overhead picture. keep_away: where the cube stands. folder: keep the pictures there. Returns one record per
    picture, see outline.hand_off."""
    out, local, halo = [], grasp_point(OPEN_MM), []
    shape = ArmShape((2 * robot.cam.size[0], 2 * robot.cam.size[1]))
    try:
        robot.arm.grip(robot.gripper.pct(OPEN_MM))
        for radius, bearing, lean in plan:
            cool(robot, say)
            bearing = _clear_of(keep_away, radius, bearing)
            found = robot._posture(spot(radius, bearing), HAND_MM, local, [], float(lean), OPEN_MM)
            if not found:
                say(f"  skipping {radius} mm / {bearing:+d} deg: the hand does not get there")
                continue
            hover, down = found[:2]
            try:
                robot._go_above(hover, local, float(lean))
                touched = robot._lower(down, LYING_MM)[0].status == "contact"
                view = None if touched else _photo(robot)
                robot._back_up([hover, *down])
            except (Unreachable, SafetyError) as exc:
                say(f"  skipping {radius} mm / {bearing:+d} deg: {exc}")
                continue
            if view is None:
                say(f"  skipping {radius} mm / {bearing:+d} deg: " + ("it touched something" if touched else "the arm did not come to rest"))
                continue
            one = {**hand_off(shape, *view, robot.table, float(np.median(halo)) if halo else HALO_PX), "lean": float(lean), "joints_deg": np.round(view[1], 3).tolist(), "grip_deg": round(float(view[2]), 2)}
            if folder:
                folder.mkdir(exist_ok=True)
                cv2.imwrite(str(folder / f"{len(out):02d}.jpg"), view[0], [cv2.IMWRITE_JPEG_QUALITY, 95])
            out.append(one)
            if one["match"] > SEEN and one["halo"] is not None:
                halo.append(one["halo"])                                      # on the left only one side of the finger may be in view: how much thicker than the model it looks is known from the right
            far = short(robot.table, one)[1][0]
            say(f"  hand at {radius} mm / {bearing:+d} deg: " + (f"in the photo {abs(far):.0f} mm {'nearer' if far > 0 else 'farther'} than by the joints" if one["match"] > SEEN else "the finger is not seen clearly, does not count"))
    finally:
        shape.close()
    robot.ready()
    return out


def short(table, hand: dict) -> tuple[np.ndarray, np.ndarray]:
    """One record of collect_hands: ((distance from the pan axis mm, bearing deg) by the joints, (mm the hand is short of that, mm it is off to the right of it)) in the photo as corrected so far."""
    x, y, z = hand["joints_mm"]
    photo = table.camera.to_robot(table.camera.to_table([hand["px"]], z - Surface(table.surface, table.far_surface).z(x, y))[0], reaching=False)
    bearing = np.arctan2(y, x - PAN_AXIS_X)
    c, s = np.cos(bearing), np.sin(bearing)
    return np.array([np.hypot(x - PAN_AXIS_X, y), np.degrees(bearing)]), np.array([[c, s], [-s, c]]) @ ([x, y] - photo)


def fit_hands(table, hands: list[dict], upright: float = 280.0) -> tuple[np.ndarray, np.ndarray, str]:
    """(table.TableCamera.reach, what is left of each picture that counts (mm), what a person should know). Beyond upright, where the leaning hand takes over; before, nothing."""
    seen = [h for h in hands if h["match"] > SEEN]
    if len(seen) < FEWEST:
        raise SkillError("unclear", f"the finger was seen clearly in only {len(seen)} of {len(hands)} pictures, {FEWEST} are needed: is the green mat under all of the reach, and is it bright enough?")
    at, off = (np.array(v) for v in zip(*(short(table, h) for h in seen)))
    a, weight = np.c_[np.ones(len(at)), at[:, 1] / 45.0, (at[:, 0] - 350.0) / 50.0], np.ones(len(at))
    for _ in range(20):                                         # a picture that disagrees with the rest hardly counts
        s = np.sqrt(weight)[:, None]
        x = np.linalg.lstsq(np.vstack([a * s, np.diag([1 / 20.0, 1 / 6.0, 1 / 1.5])]), np.vstack([off * s, np.zeros((3, 2))]), rcond=None)[0]        # roughly how big each may be, mm
        left = np.hypot(*(off - a @ x).T)
        weight = 1 / (1 + (left / 2.0)**2)
    sides = [int((side * at[:, 1] > 10).sum()) for side in (1, -1)]
    note = "" if min(sides) >= A_SIDE else f"the finger was seen only {sides[0]} times on the left and {sides[1]} on the right: on the side with fewer, things far out may be missed by a few mm more"
    corners = np.array([[1.0, b / 45.0, (r - 350.0) / 50.0] for b in (-60, 0, 60) for r in (upright, 430.0)]) @ x
    if np.abs(corners).max() > STRANGE:
        raise SkillError("odd", f"the hand would be up to {np.abs(corners).max():.0f} mm from where the joints put it. Something else is wrong: did the camera or the base get bumped? Calibrate near the arm first, then this again")
    over = max(TAKES_OVER, -2.0 * corners[:, 0].min())          # should the hand be too far out instead: more slowly, or two places in the photo would become one
    return np.round([[upright, over, 0.0], *x.T], 2), left, note


def use_hands(table, hands: list[dict], upright: float = 280.0) -> dict:
    """Put what the camera saw of the hand into the table. Returns what to say about it."""
    table.camera.reach, left, note = fit_hands(table, hands, upright)
    there = lambda b: round(float(table.camera._more(350.0, np.radians(b))[0]), 1)
    return {"pictures": len(left), "of": len(hands), "short_mm": {"right": there(-35), "ahead": there(0), "left": there(35)}, "left_mm": [round(float(left.mean()), 1), round(float(left.max()), 1)],
            **({"note": note} if note else {})}


# ---- how high the desk is out there ----
def collect_touches(robot: Robot, keep_away=None, say=print, plan=TOUCHES) -> list[dict]:
    """keep_away: where the cube stands (arm coordinates); a point too close to it moves aside."""
    out = []
    for radius, bearing in plan:
        cool(robot, say)
        bearing, q = _clear_of(keep_away, radius, bearing), None
        for again in (True, False):
            try:
                q = robot.touch(spot(radius, bearing), TOUCH_LEAN, -15.0, far=True)
                break
            except (Unreachable, SafetyError, SkillError) as exc:
                if not again or getattr(exc, "code", "") != "no_contact":           # friction differs every time: a contact that was not noticed gets a second try
                    say(f"  skipping touch point {radius} mm / {bearing} deg: {exc}")
                    break
        if q is None:
            continue
        tip = robot.kin.tip(q)
        high = float(tip[2] - robot.env.surface.z(tip[0], tip[1]))
        out.append({"joints_deg": np.round(q, 3).tolist(), "xy": np.round(tip[:2], 2).tolist(), "high_mm": round(high, 2)})
        say(f"  touch {radius} mm / {bearing:+d} deg: felt the desk, the fingertip reading {high:+.1f} mm")
    robot.ready()
    return out


def fit_height(touches: list[dict]) -> tuple[list[float], np.ndarray]:
    """(a, b) for safety.Surface.far, and what is left of each touch (mm). The third unknown is how much lower the edge of the fingertip is than its middle.
    One touch that disagrees with the rest hardly counts."""
    w, side = Surface.beyond(*np.array([t["xy"] for t in touches], float).reshape(-1, 2).T)
    if (w < 0.2).sum() < 2 or (w > 0.5).sum() < 3:
        raise SkillError("no_contact", f"only {len(touches)} touches worked, not enough to correct the height far out")
    high, a = np.array([t["high_mm"] for t in touches], float), np.stack([w, w * side, np.ones(len(w))], 1)
    weight = np.ones(len(high))
    for _ in range(20):
        s = np.sqrt(weight)
        x = np.linalg.lstsq(np.vstack([a * s[:, None], np.diag([1 / 6.0, 1 / 3.0, 1 / 10.0])]), np.r_[high * s, 0.0, 0.0, 0.0], rcond=None)[0]
        left = high - a @ x
        weight = 1 / (1 + (left / 1.5)**2)
    return [round(float(v), 2) for v in x[:2]], left


# ---- where the photo sees things out there ----
def _find(robot: Robot, name: str, spec: dict, near=None):
    """Fold back, photograph, find the cube. near: where it should be (arm coordinates), so that nothing else is taken for it; if it is not there it rolled away, then anywhere."""
    scene = robot.look()
    px = None if near is None else scene.cam.project([[*scene.cam.from_robot(near), spec["shape"]["size_mm"][2] / 2]])[0]
    found = scene.find(name, spec, near_px=px) or (None if px is None else scene.find(name, spec))
    if found is None:
        raise SkillError("not_found", f"cannot see the {name}: " + ("; ".join(scene.notes) or "nothing like it there"))
    return found


def collect_places(robot: Robot, name: str, spec: dict, say=print, plan=PLACES, out=None) -> list[dict]:
    """The cube goes from place to place. Every finished placement goes into out at once, so nothing is lost if it breaks off."""
    out, width, misses = [] if out is None else out, float(spec["grasp"]["width_mm"]), 0

    def look_again():
        """Not knowing exactly how the cube stands: by the photo. The fingers turn it square on the next grip, which shifts it a little, so that hop does not count."""
        seen = _find(robot, name, spec)
        at = np.asarray(robot.cam.to_robot(seen.xy_mm), float)
        return seen, at, robot._yaw_options(spec, seen.yaw_deg, at), False

    seen, at, faces, square = look_again()
    for radius, bearing, lean, turn in plan:
        cool(robot, say)
        before = seen
        try:
            robot._pick_at(name, spec, at, faces, None if square else 13.0, prefer=float(lean))
            info = robot.place(spot(radius, bearing), 0.0, None if lean else float(bearing + turn), lean=float(lean) if robot.holding["lean"] == lean else None)
        except SkillError as exc:
            misses += 1
            say(f"  skipping {radius} mm / {bearing} deg: {exc}")
            if misses > 4:
                raise
            if robot.holding:
                robot.place(spot(PARK[robot.holding["lean"]], 0.0), 0.0, lean=robot.holding["lean"])
            seen, at, faces, square = look_again()
            continue
        at, faces = np.asarray(info["at_mm"], float), [info["yaw_deg"], info["yaw_deg"] + 90.0]
        seen = _find(robot, name, spec, at)
        photo = robot.cam.to_robot(seen.xy_mm)
        say(f"  put at ({at[0]:.0f}, {at[1]:.0f}), the photo says ({photo[0]:.0f}, {photo[1]:.0f})")
        if square and robot.last_pick["lean"] == info["lean"]:                     # let go leaning differently, it would have rolled off its place
            out.append({"from_mm": np.round(before.xy_mm, 2).tolist(), "pick_deg": np.round(robot.last_pick["joints_deg"], 3).tolist(),
                        "seen_mm": np.round(seen.xy_mm, 2).tolist(), "place_deg": np.round(info["joints_deg"], 3).tolist(),
                        "width_mm": width, "half_mm": float(spec["shape"]["size_mm"][2]) / 2, "lean": float(info["lean"])})
        square = True
        if len(out) > 2:                                        # go by the photo, put right with what is known so far. Going by the joints alone, what each letting go shifts would add up
            at = photo + smooth(photo)[0] @ _solve(*_equations(out, robot.kin, robot.env.surface, robot.cam))[0][:12].reshape(6, 2)
    robot.rest()
    if len(out) < 10:
        raise SkillError("out_of_reach", f"only {len(out)} of {len(plan)} placements worked, not enough to calibrate")
    return out


def _equations(places, kin: Kinematics, surface: Surface, camera):
    """Two rows per placement for the unknowns (the 6 x 2 correction, then the SLIPS): rows @ unknowns = wanted.

    The cube was seen at a before it was taken and at b afterwards, both by the near calibration alone; the correction moves both. The joints say how the
    cube travelled from a to where it was let go, and letting go moves it a little more, always the same way: see SLIPS."""
    near = lambda p: camera.to_robot(p, warped=False)
    rows, wanted = [], []
    for p in places:
        a, b = near(p["from_mm"]), near(p["seen_mm"])
        (p1, r1), (p2, r2) = (tuple(np.array(v) for v in kin.pose(p[k])) for k in ("pick_deg", "place_deg"))
        across = r2 @ np.diag([0.0, 1.0, 1.0]) @ r1.T                        # the cube moves with the hand, but along the closing direction the fingers decide
        middle = np.r_[a, float(surface.z(*a)) + p["half_mm"]]
        there = p2 + r2[:, 0] * (FIXED_FACE_X + p["width_mm"] / 2) + across @ (middle - p1)
        sa, sb, out = smooth(a)[0], smooth(b)[0], (b - [PAN_AXIS_X, 0.0]) / np.hypot(*(b - [PAN_AXIS_X, 0.0]))
        drop = float(np.clip(there[2] - p["half_mm"] - surface.z(*b), 0.0, 5.0))
        for k in (0, 1):
            row = np.outer(sa, across[k, :2])
            row[:, k] -= sb
            rows.append(np.r_[row.ravel(), (0.0, r2[k, 0], out[k], drop * out[k]) if p["lean"] else (r2[k, 0], 0.0, 0.0, 0.0)])
            wanted.append(b[k] - there[k])
    return np.array(rows), np.array(wanted)


def _solve(rows, wanted, use=None, size=None):
    """Least squares for the unknowns of _equations, with what is known beforehand: how big each may be, and that straight ahead near the arm the near calibration is
    right. use: weight of each placement (0 leaves it out). Returns (the unknowns, how far each placement is off, mm)."""
    n, size = len(rows) // 2, SIZE if size is None else size
    use, front = np.ones(n) if use is None else use, np.zeros((2, 12 + len(SLIPS)))
    front[0, 0:12:2] = front[1, 1:12:2] = smooth(ANCHOR_MM)[0] / ANCHORED
    known, weight = np.vstack([np.diag(1 / np.r_[np.repeat(size, 2), SLIPS]), front]), np.ones(n)
    for _ in range(20):
        s = np.repeat(np.sqrt(weight * use), 2)
        x = np.linalg.lstsq(np.vstack([rows * s[:, None] / NOISE, known]), np.r_[wanted * s / NOISE, np.zeros(len(known))], rcond=None)[0]
        left = np.hypot(*(rows @ x - wanted).reshape(-1, 2).T)
        weight = 1 / (1 + (left / (2.5 * NOISE))**2)              # a placement that disagrees with all others (the cube was bumped, say) hardly counts
    return x, left


def fit_places(places, limits_deg, zero_deg, surface: Surface, camera) -> dict:
    """Solve for the correction. Returns warp (6 x 2), the slips, and how far joints and photo are apart for a placement that was left out of the fit (mean and
    worst): with the near calibration alone (before_mm) and with the correction (after_mm). That is what to expect where nothing was measured."""
    rows, wanted = _equations(places, Kinematics(limits_deg, zero_deg=zero_deg), surface, camera)

    def left_out(size):
        off = [float(_solve(rows, wanted, np.arange(len(places)) != i, size)[1][i]) for i in range(len(places))]
        return [round(float(np.mean(off)), 1), round(float(np.max(off)), 1)]

    x = _solve(rows, wanted)[0]
    warp = x[:12].reshape(6, 2)
    grid = np.stack(np.meshgrid(np.linspace(-1, 1, 9), np.linspace(-1, 1, 9)), -1).reshape(-1, 2) * HALF_MM + MIDDLE_MM
    grid = grid[(grid[:, 0] > 0) & (np.hypot(grid[:, 0] - PAN_AXIS_X, grid[:, 1]) < 430)]                    # what the arm can reach
    return {"warp": warp, "slip_mm": np.round(x[12:], 2).tolist(), "points": len(places), "before_mm": left_out(SIZE * 1e-6), "after_mm": left_out(SIZE),
            "biggest_mm": round(float(np.hypot(*(smooth(grid) @ warp).T).max()), 1)}


def apply(table, limits_deg, touches, places, hands=(), upright: float = 280.0) -> dict:
    """Put what was measured into the table and say how good it is. The correction of the photo is used only if it clearly helps: if the near calibration already carries on
    well to far out, it stays as it is. What is then still missing between photo and hand is made up for by reaching farther; that again counts a little in how the cube travelled, so twice."""
    (height, left), said = fit_height(touches), None
    table.camera.warp, table.camera.reach, table.far_surface = None, None, height
    for _ in range(2 if hands else 1):
        table.camera.warp = None
        found = fit_places(places, limits_deg, table.zero, Surface(table.surface, height), table.camera)
        if found["biggest_mm"] > WORST:
            raise SkillError("odd", f"the photo and the arm would differ by up to {found['biggest_mm']:.0f} mm. Something else is wrong: did the camera, the base or the cube get bumped? "
                                    "Run calibrate.py arm first, then this again")
        warp, helps = found.pop("warp"), found["after_mm"][0] < HELPS * found["before_mm"][0]
        table.camera.warp = warp if helps else None
        if hands:
            said = use_hands(table, hands, upright)
    table.report["far"] = {**found, "corrected": bool(helps), "height_mm": height, "touch_left_mm": [round(float(np.abs(left).mean()), 1), round(float(np.abs(left).max()), 1)],
                           **({"hand": said} if said else {})}
    return table.report["far"]
