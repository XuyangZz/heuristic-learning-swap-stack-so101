"""Pick, place, rest and look. Every skill computes and checks its whole path first and moves only if it passes.

Heights are always "fingertip height above the table". A skill ends with the arm either at travel height or at rest.
"""
from __future__ import annotations

import cv2
import numpy as np

from .kinematics import FIXED_FACE_X, PAN_AXIS_X, TIP_Z, Gripper, Kinematics, Unreachable, grasp_point
from .safety import Envelope, SafetyError, Surface, densify
from .table import Table
from .vision import Found, Scene


class SkillError(RuntimeError):
    """The skill did not finish; the arm is stopped at a safe height. code is for the program, the text for people and the model."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


BLOCKED_MM = 7.0                            # after lowering, this much higher than intended means it touched something
LOWER_SPEED, LIFT_SPEED = 0.35, 0.5         # speed of lowering and lifting, 1 is the speed of travelling; lowering is about 25 mm per second
LIGHT, FIRM = 1.9, 3.5                      # how many times the joint friction may be used: gentle going down, so it does not press hard on things;
                                            # stronger where nothing can be in the way, so it does not stick
CLEAR_MM = 8.0                              # if the held object and whatever is below are further apart than this, they cannot touch
ABOVE_DEG, READY_DEG = 0.6, 1.5             # this close after travelling counts as there: no stopping to get more precise; lowering corrects it anyway,
                                            # and photos need even less precision
SHOULDER_MM, STRAIGHT_MM, HAND_MM = (30.4, 116.6), 251.0, 159.0        # shoulder axis in front of the pan axis and above the base; upper arm and forearm in line; wrist to fingertips
PAD_MM = 7.0                                # half the width of a finger pad
ROUND_END = (0.0, 1.0), (0.7, 1.7), (2.0, 2.7), (3.0, 3.4), (4.0, 4.0), (6.0, 4.7), (8.0, 5.2), (11.0, 5.7)      # the inner face of a finger is round at the end: (mm up from the tip, half its width there)
PAST_MM = 6.0                               # leaning, a finger touches only with its lowest 11 mm, and its very tip is round: what goes over the middle of a thing is the middle of that, so far up from the tip
FARTHER_MM, MOVED_MM = 4.0, 4.0             # the leaning hand closed on nothing and the thing has since moved outwards by more than this: it was short, next time it reaches this much farther
FARTHEST_MM = 12.0                          # but never more than this altogether
OUT_SPEED = 0.7                             # speed of travelling with the hand leaning, 1 is the usual one
ROUND_MM, BESIDE_DEG = 205.0, 45.0          # a swing from or to a place nearer than this and farther to the side than this goes round the base at this distance (mm, degrees)
BRISK = np.array([22.0, 12.0, 12.0, 12.0, 12.0])     # deg/s: stretched out, a joint turns at least this fast or not at all. Slower, it sticks and jumps; the base worst, it carries the overturning moment
DIP_MM = 8.0                                # on such a way the hand may come this much below travel height
LEANING = 13.5                              # the hand leans more than this (deg): the arm is stretched out. Near the arm it leans 12 at most
FAR_DEG = 1.2                               # leaning far out, every joint must be this near before lowering. Usually it is 0.2; bringing it nearer by short pushes shook the arm (2026-12-31)
JOINTS = ("base", "shoulder", "elbow", "wrist bend", "wrist turn")
TOUCH_SPEED, TOUCH_LAG_MM = 0.12, 1.8       # touching lowers about 10 mm per second; stop when the tip lags this much extra, about 0.2 N
TOUCH_FROM_MM = 45.0                        # lower slowly from this high. Friction must be overcome at the start, the lag of the first ten mm is not real
ABOVE_START_MM = 18.0
FAR_TOUCH = 62.0, 7.0, 35.0                 # touching far out: from this high (mm); the shoulder may be this far behind (deg) before it breaks loose; the command goes this much
                                            # deeper (mm), because it stays 3-4 degrees behind, which is 25 mm at the fingertip. The force behind it is as small as near the arm
LEANS = (0.0, 15.0, 30.0, 45.0, 60.0, 70.0)  # degrees the hand may lean outwards to reach farther, tried in this order (only with workspace.far_mm set)
SWING_MM = 22.0             # leaning, the shoulder alone lifts the hand only if that carries the fingers less than this along the desk: from about 24 cm outwards
SLIDE_MM = 7.0              # so much the fingers still come in towards the arm between the top of a 3 cm thing and its foot when the shoulder alone lowers the leaning hand
LOW_TIP_MM = 4.0            # the lower fingertip stays this far above the desk when the hand leans
SQUARING = 3                # how often the fingers close again on a cube they hold askew
LEAN_STEP = 30.0                            # putting down may lean this much more or less than picking up did: let go just above the table, the thing settles flat
ACROSS = 45.0                               # leaning, fingers closing off straight across the arm end up one higher than the other: up to this far off, the grip is
                                            # taken higher so that the lower tip clears the table (a box has a face within 45 degrees, a round thing needs none)
ALIGN = 20.0                                # a box no further than this from straight across is simply taken straight across: the flat finger pads turn it square
OVER_MM, BESIDE_MM = 12.0, 12.0             # unfolding straight towards the work, the hand passes this far above or beside everything standing on the table
SIDE_ON_MM = 175.0                          # unfolding towards something far out, the hand comes up this far from the axis, on that side
TURN_FROM = (0.0, 0.15, 0.3, 0.45, 0.6, 0.75)        # how much of the unfolding is done before the turn may start: the first that keeps clear
NOOK = (79.0, 117.0)                        # wrist camera nearer the base axis than the first and lower than the second hits the arm's own base. It hit at 74 and 112 on the real arm; 5 mm spare


def lip(lean: float) -> float:
    """How much lower than its tip the lower edge of a finger reaches that leans this much, mm: 0.5 at 30 degrees, 1.5 at 60."""
    a = np.radians(lean)
    return float(max(half * np.sin(a) - up * np.cos(a) for up, half in ROUND_END)) if lean else 0.0


def far_contact(command, actual) -> int | None:
    """Like first_contact, for the arm stretched out and a command that goes on well below the desk.

    Out there the joints slide, stick and slide again, so the lag is never steady before the contact, which is what first_contact waits for: on the real arm it heard nothing in 5 of 9 descents
    (2026-12-31). And once the desk carries the arm the elbow is relieved and gives, so the fingertip seems to go on down slowly. But the lag, whatever it was, then grows all the way to the bottom.
    So lay two lines through it, level and then rising, by least absolute deviation, which the jumps hardly move; the contact is where they meet. Twice at the same spot this agrees to 0.3-2.4 mm.
    """
    command, actual = np.asarray(command, float), np.asarray(actual, float)
    down = np.flatnonzero((np.diff(command, prepend=command[0] + 1) < -0.02) & (command < command[0] - 12.0))             # not the first mm, where the joints only break loose
    if len(down) < 40 or np.ptp(command[down]) < 30.0:
        return None
    c, behind, best = command[down], (actual - command)[down], None
    for knee in np.arange(c.min() + 10.0, c.max() - 8.0, 0.5):
        a, weight = np.c_[np.ones(len(c)), np.clip(knee - c, 0, None)], np.ones(len(c))
        for _ in range(12):
            root = np.sqrt(weight)
            fit = np.linalg.lstsq(a * root[:, None], behind * root, rcond=None)[0]
            weight = 1 / np.maximum(np.abs(behind - a @ fit), 0.3)
        miss = float(np.abs(behind - a @ fit).mean())
        if best is None or miss < best[0]:
            best = miss, knee, *fit
    miss, knee, lag, slope = best
    if slope < 0.25 or slope * (knee - c.min()) < max(5.0, 4 * miss):
        return None
    near = np.abs(c - knee) < 8.0                                   # where the lines meet the finger is knee + lag high; the sample there that reads closest to it
    return int(down[near][np.abs(actual[down][near] - (knee + lag)).argmin()])


def first_contact(command, actual) -> int | None:
    """Commanded and measured fingertip height (mm, in time order) while going down -> index of the first sample touching
    something, or None.

    Real joints have a lot of friction: after starting, the lag grows for ten-odd mm before it is steady, and that must
    not count as contact. So first find a steady 8 mm stretch from the bottom up, then see whether below it the lag
    grows more and more; the knee is the moment of contact. Without a steady stretch it is unclear: None.
    """
    command, actual = np.asarray(command, float), np.asarray(actual, float)
    down = np.flatnonzero(np.diff(command, prepend=command[0] + 1) < -0.02)        # the samples still going down
    if len(down) < 60:
        return None
    c, behind = command[down], (actual - command)[down]
    x = np.arange(c.min(), c.max(), 0.5)
    level = np.array([behind[np.abs(c - v) < 1.0].mean() for v in x])
    n = 16
    flat = next((i for i in range(len(x) - n) if np.ptp(level[i:i + n + 1]) < 0.9
                 and -0.08 < np.polyfit(x[i:i + n + 1], level[i:i + n + 1], 1)[0] < 0.15), None)
    if flat is None:
        return None
    use = c <= x[flat + n]
    c, behind, down = c[use], behind[use], down[use]
    best = None
    for knee in np.arange(c.min() + 1.0, c.max() - 3.0, 0.2):
        a = np.c_[np.ones(len(c)), np.clip(knee - c, 0, None)]
        fit = np.linalg.lstsq(a, behind, rcond=None)[0]
        miss = float(np.sqrt(np.mean((behind - a @ fit)**2)))
        if best is None or miss < best[0]:
            best = miss, knee, fit[1]
    if best is None:
        return None
    miss, knee, slope = best
    if slope < 0.15 or slope * (knee - c.min()) < max(1.0, 2.5 * miss):         # not enough lag, do not call it contact
        return None
    return int(down[np.abs(c - knee).argmin()])


def _height(shape: dict) -> float:
    return float(shape["size_mm"][2] if "size_mm" in shape else shape.get("height_mm", 0.0))


def _wrap(a, turn=360.0):
    return (a + turn / 2) % turn - turn / 2


def aside_shadow(rig: dict, bearing: float, radius: float) -> np.ndarray:
    """The table hidden with the arm here, plus the base: the two patches measured from real photos (fingertips 60 degrees left/right, 150 mm from the axis), rotated and stretched for other angles and distances.
    Without measurements the straight-ahead shadow of the folded arm is rotated with the hand, which is much bigger."""
    a, real = np.radians(bearing), rig.get("aside_shadow_mm")
    if real:
        side = 1 if bearing > 0 else -1
        more, arm = a - side * np.radians(60.0), np.array(real["left" if side > 0 else "right"], float) - [PAN_AXIS_X, 0]
        arm = arm @ np.array([[np.cos(more), np.sin(more)], [-np.sin(more), np.cos(more)]])
        far = np.hypot(*arm.T)[:, None]
        arm = arm * (1 + np.where(far > 100, radius - 150.0, 0.0) / far) + [PAN_AXIS_X, 0]
        base, out = np.array(real["base"], float)[::-side], -40.0                    # the base and arm patches join into one polygon outside the picture (x = out)
        ends = lambda p: np.vstack([[out, p[0, 1]], p, [out, p[-1, 1]]])
        return np.vstack([ends(base), ends(arm if (arm[0, 1] - arm[-1, 1]) * side < 0 else arm[::-1])]).astype(np.float32)
    far, turn = rig["arm"]["ready_radius_mm"], np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    arm = np.array(rig["arm_shadow_mm"], float) - [PAN_AXIS_X, 0]
    arm[arm[:, 0] > 100, 0] += radius - far
    arm = arm @ turn + [PAN_AXIS_X, 0]
    return cv2.convexHull(np.vstack([arm, [[0, -75], [110, -75], [110, 75], [0, 75]]]).astype(np.float32)).reshape(-1, 2)


class Robot:
    def __init__(self, arm, rig: dict, limits_deg, table: Table):
        self.arm, self.rig, self.table = arm, rig, table
        self.cam = table.camera
        self.kin = Kinematics(limits_deg, rig["arm"]["roll_range_deg"], table.zero)
        g = rig["gripper"]
        self.gripper = Gripper(self.kin, g["touch_deg"], g["span_deg"])
        self.env = Envelope(self.kin, rig, Surface(table.surface, table.far_surface))
        self.travel = rig["workspace"]["travel_mm"]
        self.tilt = rig["workspace"]["max_tilt_deg"]
        wrist = rig.get("cameras", {}).get("wrist", {})
        self._camera = np.array((wrist.get("hand_eye") or wrist.get("reference_hand_eye") or {}).get("at_mm", (0.0, 76.0, -20.0)), float)
        self.holding: dict | None = None
        self.last_place: dict | None = None
        self.last_pick: dict | None = None
        self.farther, self._missed = 0.0, None                 # learned from misses, see _learn

    # ---- paths ----
    def _ref(self):
        return np.asarray(self.arm.state()["ref"], float)

    def _gap(self):
        return self.gripper.gap_mm(self.arm.state()["measured"][5])

    def at_rest(self) -> bool:
        return bool(np.abs(self._ref()[:5] - self.rig["arm"]["rest_deg"]).max() < 3.0)

    def _target(self, xy, height):
        return np.array([xy[0], xy[1], float(self.env.surface.z(xy[0], xy[1])) + height])

    def _solve(self, xy, height, local, yaw, **kw):
        kw.setdefault("max_tilt_deg", self.tilt)
        return self.kin.solve(self._target(xy, height), local, yaw, **kw)

    def _too_far(self, xy, height, lean, spare: float | None = None) -> bool:
        """Whether the arm is certainly too short to put the fingertips there with the hand leaning like that: the wrist would be farther from the shoulder than the straight arm is long.
        Looking for a posture that does not exist takes a fifth of a second each, and the arm stood still in mid-air for two seconds before it moved on (2026-12-31)."""
        a, r, z = np.radians(lean), np.hypot(xy[0] - PAN_AXIS_X, xy[1]), float(self.env.surface.z(xy[0], xy[1])) + height
        spare = (22.0 if lean else 42.0) if spare is None else spare                          # how the fingers sit in the hand, and the few degrees it may lean more
        return bool(np.hypot(r - HAND_MM * np.sin(a) - SHOULDER_MM[0], z + HAND_MM * np.cos(a) - SHOULDER_MM[1]) > STRAIGHT_MM + spare)

    def _go(self, path, speed=1.0, contact=0.0, tip_min=None, gentle=False, tol=None, stall=0.0, press=None):
        path = densify(np.vstack([self._ref()[None, :5], np.atleast_2d(path)]))
        self.env.check(path, self._gap(), tip_min, moving=True)
        return self.arm.follow(path[1:], speed, contact, gentle, tol, stall, press)

    def _glide(self, path, speed, firm=FIRM):
        """Always go like this when the fingertip is low: in one go, without stopping.

        Friction and arm weight are compensated ahead, so the hand is usually only 2-3 mm off. With _go it sticks and
        breaks free segment by segment: putting down on the plate on the real arm it drifted 5.6 mm forwards on the way
        down and swept 9 mm back while lifting after release, dragging the cube askew.
        """
        path = densify(np.vstack([self._ref()[None, :5], np.atleast_2d(path)]))
        self.env.check(path, self._gap(), moving=True)
        return self._move(path, speed, firm)

    def _move(self, path, speed, firm=FIRM):
        """Along path (where the arm is now comes first), in the way that suits it: stretched out, the joints are stiffer, see motion._Reach."""
        out = max(self.kin.tilt_deg(q) for q in (path[0], path[-1])) > LEANING
        return (self.arm.reach if out else self.arm.glide)(path[1:], speed, firm)

    def _reach(self, path):
        """Travel to above something with the hand leaning, and make sure it got there: whatever comes next goes down from exactly there."""
        for speed in (OUT_SPEED, OUT_SPEED * 0.7):
            self._glide(path, speed)
            off = np.abs(np.asarray(self.arm.state()["measured"][:5]) - path[-1])
            if off.max() <= FAR_DEG:
                return
            nearest = int(np.abs(np.asarray(path) - self._ref()[:5]).max(1).argmin())           # stuck on the way: the rest of it once more
            path = list(path[nearest + 1:]) or [path[-1]]
        raise SkillError("stuck", f"the {JOINTS[int(off.argmax())]} stopped {off.max():.1f} degrees before it got there")

    def _vertical(self, q_from, xy, h_from, h_to, local, yaw, lean=0.0):
        """Straight up or down above xy. Solved point by point, so the path really is straight."""
        steps = max(1, int(np.ceil(abs(h_to - h_from) / 5.0)))
        path, q = [], q_from
        for h in np.linspace(h_from, h_to, steps + 1)[1:]:
            try:                                  # leaning, hold the lean closely, or one fingertip drops
                q = self._solve(xy, h, local, yaw, seed_deg=q, near=True, lean_deg=lean, **({"max_tilt_deg": 3.0} if lean else {}))
            except Unreachable:
                if not lean:
                    raise
                q = self._solve(xy, h, local, yaw, seed_deg=q, near=True, lean_deg=lean)
            path.append(q)
        return path

    def _raised(self, q, gap: float, height: float | None = None) -> np.ndarray:
        """The same posture with only the shoulder turned back, until the lower fingertip is at travel height (or height). Stretched out, going up and down like this takes 8-13 degrees
        of one joint: it moves briskly, along an arc that nothing can make shaky. Straight up takes three joints at a few degrees per second each, and that slowly they
        do not slide but stick and jump by 2-3 degrees (2026-12-31). The fingertip comes in 1-2 cm on the way down, between the open fingers there is room for that."""
        q, height = np.array(q, float)[:5], self.travel if height is None else height
        up = lambda back: self.env.heights(q - [0.0, back, 0.0, 0.0, 0.0], gap)[1]
        most = min(40.0, q[1] - self.kin.limits[1, 0])
        above = next((d for d in np.arange(0.0, most, 1.0) if up(d) >= height), None)
        if above is None:
            raise Unreachable("the shoulder alone cannot lift the hand high enough")
        low = max(above - 1.0, 0.0)
        for _ in range(8):
            middle = (low + above) / 2
            low, above = (low, middle) if up(middle) >= height else (middle, above)
        return q - [0.0, above, 0.0, 0.0, 0.0]

    def _up(self, q, xy, local, gap: float, lean: float) -> list:
        """The way straight up from q to travel height: by the shoulder alone where that is nearly straight, see _swings."""
        if lean and not self._swings(q, up := self._raised(q, gap), local):
            return [up]
        return self._vertical(q, xy, self._height(q, local, gap, lean), self.travel, local, self.kin.jaw_yaw_deg(q), lean)

    def _swings(self, q, up, local) -> bool:
        """Whether the shoulder alone carries the fingers along the desk as it lifts them from q to up. Stretched out hardly (13 mm at 38 cm), but near the arm it does (34 mm at 15 cm), and
        what was just let go there goes along with the finger that still touches it: the cube ended 35 mm from the middle of the plate."""
        return float(np.hypot(*(self.kin.point(up, local) - self.kin.point(q, local))[:2])) > SWING_MM

    def _across(self, q, q_to) -> list | None:
        """Travel with the arm stretched out: every joint goes straight to where it has to be, all of them at once. One that has little to turn does so in the middle of the way, at
        BRISK or faster, instead of creeping all along: creeping joints stick and jump. None if the hand would come too low."""
        q, turn, gap = np.asarray(q, float)[:5], np.asarray(q_to, float)[:5] - np.asarray(q, float)[:5], self._gap()
        longest = np.abs(turn).max()
        if longest < 0.5:
            return [np.asarray(q_to, float)[:5]]
        part = np.clip(np.abs(turn) / longest * OUT_SPEED * self.rig["motion"]["max_speed_deg_s"] / BRISK, 0.05, 1.0)          # of the way
        s = np.linspace(0.0, 1.0, 41)[:, None]
        path = q + np.clip((s - (1.0 - part) / 2) / part, 0.0, 1.0) * turn
        floor = min(self.travel, *(self.env.heights(p, gap)[1] for p in path[[0, -1]])) - DIP_MM
        lowest = lambda way: min(self.env.heights(p, gap)[1] for p in way)
        if lowest(path) >= floor:
            return list(path[1:])
        # half way over it would dip: the shoulder comes a little later if it has far to turn, else it lifts the hand first and lets it down again at the end
        late, over = np.sin(np.pi * s[:, 0]), np.clip(np.minimum(s[:, 0], 1.0 - s[:, 0]) / 0.25, 0.0, 1.0)
        for back in (3.0, 5.0, 7.0, 10.0, 13.0, 16.0):
            for shape in (late, over) if back <= abs(turn[1]) / 4 else (over,):
                tried = path.copy()
                tried[:, 1] -= back * shape
                if tried[:, 1].min() > self.kin.limits[1, 0] and lowest(tried) >= floor:
                    return list(tried[1:])
        return None

    def _height(self, q, local, gap, lean) -> float:
        """Where a lift from posture q starts: the lower fingertip. Leaning, the fingers may not be level, and then the height of the point being moved itself."""
        if not lean:
            return self.env.heights(q, gap)[1]
        p = self.kin.point(q, local)
        return float(p[2] - self.env.surface.z(p[0], p[1]))

    def _lower(self, path, top_mm):
        """Lower along a vertical path in one go. Returns (result, height above the table); contact if stopped by something.

        top_mm: how low the fingertip must be before it can touch anything. Stuck above that can only be a stiff joint,
        so push a bit harder and go on.
        The push is limited and stops on contact. Whether it touched is judged only by where it stopped: well above the
        intended height counts.
        """
        done = self._glide(path, LOWER_SPEED, LIGHT)
        height = self.env.heights(done.measured_deg[:5], self._gap())[1]
        if done.status == "stuck" and height > top_mm + CLEAR_MM:
            done = self._glide([q for q in path if self.env.heights(q, self._gap())[1] < height - 1.0], LOWER_SPEED)
            height = self.env.heights(done.measured_deg[:5], self._gap())[1]
        done.status = "contact" if height > self.env.heights(path[-1], self._gap())[1] + BLOCKED_MM else "done"
        return done, height

    def _back_up(self, path):
        """Back off from where it stopped along the way down. path is in the order of lowering. Only take the part higher than
        now, so it does not press down again first."""
        gap = self._gap()
        now = self.env.heights(self._ref()[:5], gap)[1]
        higher = [q for q in path[::-1] if self.env.heights(q, gap)[1] > now + 1.0]
        self._glide(higher or path[:1], LIFT_SPEED)

    def _hand_y(self, xy) -> float:
        """How far a point above the table is off right now across the finger faces."""
        p, r = self.kin.pose(self.arm.state()["measured"][:5])
        return float((r.T @ np.array([xy[0] - p[0], xy[1] - p[1], 0.0]))[1])

    def _in_hand(self, xy, height, most: float = 8.0) -> np.ndarray:
        """How far a point height mm above the table is off right now from between the fingertips: (across the finger faces, along the fingers). Leaning, being
        off away from the arm is part of both."""
        p, r = self.kin.pose(self.arm.state()["measured"][:5])
        return np.clip((r.T @ (self._target(xy, height) - p))[1:] - [0.0, TIP_Z], -most, most)

    def _sweep(self, q_from, q_to, local, leans=(0.0, 0.0)):
        """Swing round the base at travel height instead of a straight line, so it does not pass near the base. leans are how far the hand leans at both ends; it changes evenly on the way."""
        def polar(q):
            p = self.kin.point(q, local)
            return np.hypot(p[0] - PAN_AXIS_X, p[1]), np.degrees(np.arctan2(p[1], p[0] - PAN_AXIS_X)), self.kin.jaw_yaw_deg(q)

        (r0, b0, y0), (r1, b1, y1) = polar(q_from), polar(q_to)
        # the direction of wrist rotation follows the wrist joint angle; the shortest angle would exceed the limit
        turn = (b1 - b0) + self._roll_sign() * (q_to[4] - q_from[4])
        stops = [(r0, b0, y0, leans[0]), (r1, b1, y0 + turn, leans[1])]
        if self.env.far > self.env.ws["radius_mm"][1] and any(r < ROUND_MM and abs(b) > BESIDE_DEG for r, b, *_ in stops):
            stops = [stops[0], (max(r0, ROUND_MM), *stops[0][1:]), (max(r1, ROUND_MM), *stops[1][1:]), stops[1]]          # beside the base: straight out, round, straight in, or a fingertip comes too near the base
        path, q = [], q_from
        for (r0, b0, y0, lean0), (r1, b1, y1, lean1) in zip(stops[:-1], stops[1:]):
            n = int(np.ceil(max(abs(r1 - r0) / 12.0, abs(b1 - b0) / 5.0, abs(y1 - y0) / 10.0)))
            for s in np.linspace(0, 1, max(n, 0 if len(stops) > 2 else 1) + 1)[1:]:
                b = np.radians(b0 + s * (b1 - b0))
                r = r0 + s * (r1 - r0)
                xy = (PAN_AXIS_X + r * np.cos(b), r * np.sin(b))
                if any(leans):
                    q = self._on_the_way(xy, local, y0 + s * (y1 - y0), lean0 + s * (lean1 - lean0), q)
                else:
                    q = self._solve(xy, self.travel, local, y0 + s * (y1 - y0), seed_deg=q, near=True)
                path.append(q)
        return path + [q_to] if any(leans) else path

    def _on_the_way(self, xy, local, yaw, lean, seed):
        """One posture of a swing with the hand leaning. In between, the exact wrist angle and lean do not matter; if they cannot be had there, the nearest that can."""
        across = float(np.degrees(np.arctan2(xy[1], xy[0] - PAN_AXIS_X))) + 90.0
        for way in (yaw, across):
            for off in (0.0, 10.0, -10.0, 20.0, -20.0, 30.0):
                try:
                    return self._solve(xy, self.travel, local, way, seed_deg=seed, near=True, lean_deg=max(lean + off, 0.0), max_tilt_deg=25.0)
                except Unreachable:
                    continue
        raise Unreachable(f"no way past ({xy[0]:.0f}, {xy[1]:.0f}) mm with the hand leaning")

    def _roll_sign(self):
        q = np.array([0.0, 15.0, 45.0, 30.0, 0.0])
        return np.sign(_wrap(self.kin.jaw_yaw_deg(q + [0, 0, 0, 0, 5.0]) - self.kin.jaw_yaw_deg(q)))

    def ready_pose(self, local=None):
        local = grasp_point(30) if local is None else local
        r = self.rig["arm"]["ready_radius_mm"]
        return self._solve((PAN_AXIS_X + r, 0.0), self.travel, local, 0.0, seed_deg=(0, -30, 60, 60, 0))

    @property
    def leaned(self) -> float:
        """How many degrees the hand leans outwards where it is now; 0 if that is little, and always unless workspace.far_mm lets it reach far."""
        if self.env.far <= self.env.ws["radius_mm"][1] or self.at_rest():
            return 0.0
        q = self._ref()[:5]
        p, r = self.kin.pose(q)
        out = p[:2] - [PAN_AXIS_X, 0.0]
        lean = -float(np.degrees(np.arcsin(np.clip(r[:2, 2] @ out / max(np.hypot(*out), 1e-6), -1.0, 1.0))))
        return lean if lean > 8.0 else 0.0

    def _hover_path(self, q_to, local, lean: float = 0.0):
        """From the present position to above the target. From rest, lift to the ready pose first; if low, lift straight first. lean is how far the hand leans there."""
        path, q = [], self._ref()[:5]
        if self.at_rest():
            q = self.ready_pose()
            path.append(q)
        else:
            tip, height = self.env.heights(q, self._gap())
            if height < self.travel - 6:
                path += self._up(q, self.kin.point(q, local)[:2], local, self._gap(), self.leaned)
                q = path[-1]
        across = self._across(q, q_to) if self.leaned or lean else None
        if across:
            try:
                self.env.check(densify(np.vstack([q, *across])), self._gap(), moving=True)
            except SafetyError:                                 # from far out to beside the base it would cut the corner: swing round
                across = None
        return path + (across or self._sweep(q, q_to, local, (self.leaned, lean)))

    # ---- from rest straight to the work, and straight back ----
    def _body(self, q, gap: float):
        """Spots on the hand that could touch something, as (position, how thick it is there): both fingertips, the fingers half way up, the wrist camera."""
        p, r = self.kin.pose(q)
        spots = [((FIXED_FACE_X - 6.0, 0.0, TIP_Z), 8.0), ((FIXED_FACE_X + gap + 6.0, 0.0, TIP_Z), 8.0), ((0.0, 0.0, TIP_Z / 2), 20.0), (self._camera, 22.0)]
        return [(p + r @ np.asarray(at, float), thick) for at, thick in spots]

    def _clear(self, path, things, gap: float) -> bool:
        """Whether the hand keeps clear of things all along the path, and its camera of the arm's own base. things are (x, y, radius, height) of what stands on the table."""
        things = np.asarray(things, float).reshape(-1, 4)
        for q in path:
            body = self._body(q, gap)
            for at, thick in body:
                up = at[2] - float(self.env.surface.z(at[0], at[1])) - (0.0 if thick < 10 else thick)
                if np.any((up < things[:, 3] + OVER_MM) & (np.hypot(at[0] - things[:, 0], at[1] - things[:, 1]) < things[:, 2] + thick + BESIDE_MM)):
                    return False
            camera = body[-1][0]
            if camera[2] < NOOK[1] and np.hypot(camera[0] - PAN_AXIS_X, camera[1]) < NOOK[0]:
                return False
        return True

    def unfold(self, q_to, things=(), gap: float | None = None) -> list | None:
        """From rest to q_to in one movement: the arm rises and turns towards q_to at the same time, instead of first rising straight ahead.

        The folded hand is low, so the turn starts only as far into the rise as it takes to keep clear of things, see _clear.
        None if there is no such path; then rise straight ahead first, as _hover_path does. The way back is the same path reversed.
        gap is how far the fingers are open on the way, as they are now if not given.
        """
        rest, ready, q_to = np.array(self.rig["arm"]["rest_deg"], float), self.ready_pose(), np.asarray(q_to, float)
        rise, turn, gap = ready - rest, q_to - ready, self._gap() if gap is None else gap
        for wait in TURN_FROM:
            span = max(1.0 - wait, 1.2 * np.abs(turn).max() / np.abs(rise).max())            # no joint has to hurry
            k = np.linspace(0, max(1.0, wait + span), 40)
            part = np.clip((k - wait) / span, 0, 1)
            path = rest + np.minimum(k, 1.0)[:, None] * rise + (part * part * (3 - 2 * part))[:, None] * turn
            dense = densify(path)
            try:
                self.env.check(dense, gap)
            except SafetyError:
                continue
            if self._clear(dense, things, gap):
                return list(path[1:])
        return None

    def unfold_towards(self, xy, things=()) -> None:
        """From rest up to travel height with the hand already over that side, before it leans out to xy. Straight ahead first if something stands in the way of that."""
        b, path = float(np.degrees(np.arctan2(xy[1], xy[0] - PAN_AXIS_X))), None
        try:
            spot = (PAN_AXIS_X + SIDE_ON_MM * np.cos(np.radians(b)), SIDE_ON_MM * np.sin(np.radians(b)))
            path = self.unfold(self._solve(spot, self.travel, grasp_point(30), b, seed_deg=(-b, -10, 45, 60, 0)), things)
        except Unreachable:
            pass
        self._go(path or [self.ready_pose()], tol=READY_DEG)

    def fold(self, things=()) -> None:
        """Back to rest in one movement if the way is clear, else by way of the ready pose, see unfold."""
        if self.holding or self.at_rest():
            return self.rest()
        back = self.unfold(self._ref()[:5], things)
        if back is None:
            return self.rest()
        self._go([*back[-2::-1], self.rig["arm"]["rest_deg"]])
        self.arm.grip(self.rig["arm"]["rest_gripper_pct"])
        self.arm.relax()

    # ---- reaching far: the hand leans outwards ----
    def _leans(self) -> tuple:
        return LEANS if self.env.far > self.env.ws["radius_mm"][1] else LEANS[:1]

    def _posture(self, xy, height, local, yaws, lean, gap: float, round_: bool = True, top: float = 0.0, around: bool = False, past: float = 0.0):
        """Postures above xy (at travel height) and straight down to height, with the hand leaning lean degrees outwards: (hover, down, height, skew, more), or None.
        gap is how far the fingers are open on the way; round_ says the closing direction is free (a round thing), else only yaws will do, and the height may
        go up so that the lower of two unlevel tips clears the table, but not so far that the higher one misses a thing top mm tall (0 means no such limit).
        skew is how far the closing direction is off straight across the arm. around: the open fingers come down around something. Lowered by the shoulder alone they still come in towards the
        arm beside its top (SLIDE_MM); straight across the arm that is along the finger faces, but askew one finger comes nearer, and landed on top of the cube. So they open wider: by more on
        each side. past: end up this far beyond xy, along the finger faces: straight outwards instead, askew, one finger landed on the cube again (2027-01-01)."""
        options, middle = [], np.asarray(xy, float)
        if self._too_far(xy, height, lean):
            return None
        if not lean:
            for yaw in yaws:
                try:
                    hover = self._solve(xy, self.travel, local, yaw)
                    down = self._vertical(hover, xy, self.travel, height, local, yaw)
                    self.env.check(densify(np.vstack([hover, *down])), gap)                  # right beside the base, closing towards it, one finger comes too near: then the other way round
                except (Unreachable, SafetyError):
                    continue
                options.append((abs(hover[4]) + 3 * self.kin.tilt_deg(hover), hover, down, height, 0.0, 0.0))
        else:
            b = float(np.degrees(np.arctan2(xy[1], xy[0] - PAN_AXIS_X)))
            skew = lambda y: float(_wrap(y - b - 90.0, 180.0))
            faces = [] if round_ else sorted((y for y in yaws if abs(skew(y)) <= ACROSS), key=lambda y: abs(skew(y)))
            # far out the wrist often cannot turn to a box's face: then take it straight across after all, the flat pads turn it square as they close
            if round_ or faces and abs(skew(faces[0])) <= ALIGN:
                order = [b + 90.0, *faces]
            else:       # closest to a face first, on either side of straight across: far out the wrist turns farther one way than the other
                off_face = lambda y: min((abs(float(_wrap(y - f, 90.0 if len(yaws) > 1 else 180.0))) for f in yaws), default=0.0)
                order = sorted([*faces, *(b + 90.0 + d for d in (0.0, 10.0, -10.0, 20.0, -20.0, 30.0, -30.0))], key=lambda y: (off_face(y), abs(skew(y))))
            for yaw in order:
                along = np.radians(b + skew(yaw))
                xy = middle + past * np.array([np.cos(along), np.sin(along)])
                more = SLIDE_MM * np.sin(np.radians(abs(skew(yaw)))) if around else 0.0
                wide, point = gap + 2 * more, np.asarray(local, float) + [more, 0.0, 0.0]
                apart = wide * np.sin(np.radians(lean)) * np.sin(np.radians(abs(skew(yaw))))       # how much higher one tip is than the other
                low_enough = max(height, LOW_TIP_MM + apart / 2)
                for roll in (-85.0, 85.0):              # the wrist camera is on one side of the hand: keep it on the upper one
                    for seed in ((20.0, 10.0, 50.0), (50.0, -40.0, 40.0), (75.0, -65.0, 15.0)):
                        try:
                            for _ in range(3):              # the edges of the slanting tips are some mm lower than their middles: seen from the posture itself
                                down = [self._solve(xy, low_enough, point, yaw, lean_deg=lean, max_tilt_deg=3.0, seed_deg=(-b, *seed, roll), near=True)]
                                short = LOW_TIP_MM - self.env.heights(down[-1], wide)[1]
                                if short <= 0.1:
                                    break
                                low_enough += short
                            if top and apart and low_enough + apart / 2 > top - 3.0:
                                continue
                            hover = self._raised(down[-1], wide)
                            if self._swings(down[-1], hover, point):
                                hover = self._solve(xy, self.travel, point, yaw, lean_deg=lean, max_tilt_deg=3.0, seed_deg=hover, near=True)
                                down = self._vertical(hover, xy, self.travel, low_enough, point, yaw, lean)
                        except Unreachable:
                            continue
                        at, turn = self.kin.pose(down[-1])
                        low = at + turn @ self._camera
                        clear = float(low[2] - self.env.surface.z(low[0], low[1])) - 19.0       # the camera body is about 38 mm across
                        if clear <= 5.0:
                            break
                        try:
                            self.env.check(densify(np.vstack([hover, *down])), wide)
                        except SafetyError:
                            break
                        options.append((abs(skew(yaw)) - 0.01 * clear, hover, down, low_enough, skew(yaw), more))
                        break
                if options:
                    break
        if not options:
            return None
        return min(options, key=lambda o: o[0])[1:]

    def _go_above(self, hover, local, lean):
        """Travel to above the target. Leaning far out, glide there, which makes up for the arm's weight as it stretches: following the plain way it hung 3 cm lower than it
        should on the way out, below the top of a 3 cm cube."""
        path = self._hover_path(hover, local, lean)
        if not lean:
            self._go(path, tol=ABOVE_DEG)
            return
        if self.at_rest():                                      # unfold the usual way first
            self._go(path[:1], tol=READY_DEG)
            path = path[1:]
        self._reach(path)

    def _lift_off(self, q, xy, local, gap: float, lean: float, came) -> None:
        """Up to travel height from posture q. came is the way down: if the way up cannot be planned from where the hand ended (far out it
        happens), go back along it."""
        try:
            up = self._up(q, xy, local, gap, lean)
        except Unreachable:
            return self._back_up(came)
        self._glide(up, LIFT_SPEED)

    # ---- basic actions ----
    def start(self):
        """Settle into place before starting work. A hand-folded pose differs from the rest pose by a few degrees; move there slowly."""
        q, rest = self._ref()[:5], np.array(self.rig["arm"]["rest_deg"])
        if self.at_rest():
            return
        if np.all(np.abs(q - rest) <= [25, 8, 14, 30, 40]):
            self._go([rest], 0.4)
            self.arm.relax()
        elif self.kin.tilt_deg(q) > 15 or self.env.heights(q, self._gap())[1] < self.travel - 10:
            raise SkillError("start_pose", f"the arm is not near the rest pose (joints {q.round().tolist()}). Hold it, switch off the power, fold it by hand and start again")

    def ready(self):
        """Ready pose: gripper vertical in front, not covering the table; photos are taken from here when holding something."""
        if self.at_rest():
            self._go(self.ready_pose(), tol=READY_DEG)
        else:
            local = grasp_point(self.holding["width_mm"] if self.holding else 30)
            path = self._hover_path(self.ready_pose(local), local)
            if self.leaned:
                self._glide(path, OUT_SPEED)
            else:
                self._go(path, tol=READY_DEG)

    def rest(self):
        """Go back to the rest pose. Not allowed while holding something: put it down first."""
        if self.holding:
            raise SkillError("holding", "still holding something, cannot go to the rest pose")
        if self.at_rest():
            return
        self.ready()
        self.arm.grip(self.rig["arm"]["rest_gripper_pct"])
        self._go([self.rig["arm"]["rest_deg"]])
        self.arm.relax()

    def look(self) -> Scene:
        """Take a photo with the arm not covering the table."""
        if not self.at_rest():
            self.ready()
        return self.snap(self.rig["arm_shadow_mm"])

    def look_aside(self, side: float) -> Scene:
        """Take a photo with the arm held out to one side (+1 left, -1 right), for what the folded arm hides."""
        local, r, b = grasp_point(30), 150.0, np.radians(60.0 * side)
        pose = self._solve((PAN_AXIS_X + r * np.cos(b), r * np.sin(b)), self.travel, local, 60.0 * side, seed_deg=(-60.0 * side, 15, 45, 60, 0))
        self._go(self._hover_path(pose, local), tol=READY_DEG)
        return self.snap(aside_shadow(self.rig, 60.0 * side, r))

    def snap(self, shadow_mm) -> Scene:
        """Take a photo in the present pose, using only frames after everything has settled. shadow_mm is the table area the arm covers right now."""
        self.arm.idle(0.4)
        since, trouble = self.arm.now(), ""
        for _ in range(20):
            try:
                image, stamp = self.arm.frame("top")
            except RuntimeError as exc:                                 # its USB link dropped: the arm service opens it again, that takes some seconds
                trouble = f": {exc}"
                self.arm.idle(0.5)
                continue
            if stamp >= since:
                return Scene(image, self.cam, {**self.rig, "arm_shadow_mm": shadow_mm})
            self.arm.idle(0.05)
        raise SkillError("camera", f"could not get a fresh overhead picture{trouble}")

    def _yaw_options(self, spec, yaw_deg, xy):
        """Allowed closing directions for an object."""
        along = spec["grasp"].get("along", "any")
        if spec["shape"]["type"] == "cylinder":
            b = float(np.degrees(np.arctan2(xy[1], xy[0] - PAN_AXIS_X)))
            return [b + d for d in (0.0, 30.0, -30.0)]
        turn = self.cam.turn_deg(self.cam.from_robot(xy))
        return {"any": [yaw_deg + turn, yaw_deg + turn + 90], "x": [yaw_deg + turn], "y": [yaw_deg + turn + 90]}[along]

    def _lean_order(self, taken: float, drop: bool) -> list:
        """Leans to try for putting down a thing taken at lean taken. drop: a box going into a dish settles flat however it is let go,
        so any will do; but first those half a LEAN_STEP away at most: 30 degrees askew and slipped a little in the fingers, it may fall to either side."""
        if drop:
            return sorted(self._leans(), key=lambda v: (max(abs(v - taken), LEAN_STEP / 2), v))
        return [v for v in self._leans() if abs(v - taken) <= LEAN_STEP]

    def pick(self, name: str, spec: dict, found: Found, side_mm: float | None = None, onto=None, support_mm: float = 0.0, drop: bool = False) -> dict:
        """Pick up a recognised object and lift it to travel height. onto is where it will be put next, if known (arm coordinates): the hand then takes it leaning
        in a way it can also put it down there."""
        xy = self.cam.to_robot(found.xy_mm)
        return self._pick_at(name, spec, xy, self._yaw_options(spec, found.yaw_deg, xy), side_mm, onto, support_mm, drop=drop)

    def pick_back(self, name: str, spec: dict) -> dict:
        """Pick up again what was just put down, from the same spot. Uses only the arm's own coordinates, so the camera's accuracy does not matter."""
        if not self.last_place:
            raise SkillError("empty", "nothing was put down just now")
        return self._pick_at(name, spec, np.array(self.last_place["at_mm"]), [self.last_place["yaw_deg"]], None, prefer=self.last_place.get("lean", 0.0), own=True)

    def _learn(self, name, xy) -> None:
        """If the leaning hand closed on nothing here before: where has the thing gone since? Outwards means that the fingers were on its near half and squeezed it away, so the hand was short and reaches
        farther from now on; inwards means it was too far out. On the real arm (2027-01-01) the same grip was repeated seven times, each of them 3 to 8 mm short, and a ring went from 28 to 42 cm."""
        was, self._missed = self._missed, None
        if was is None or was[0] != name:
            return
        out = was[1] - [PAN_AXIS_X, 0.0]
        moved = float((xy - was[1]) @ out / np.hypot(*out))
        if MOVED_MM < abs(moved) < 100.0:
            self.farther = float(np.clip(self.farther + np.copysign(FARTHER_MM, moved), -FARTHER_MM, FARTHEST_MM))

    def _pick_at(self, name, spec, xy, yaws, side_mm, onto=None, support_mm: float = 0.0, prefer: float = 0.0, drop: bool = False, own: bool = False) -> dict:
        """own: xy is where the hand itself put it, not where a photo shows it, so nothing is added for a hand that is short."""
        if self.holding:
            raise SkillError("holding", f"already holding {self.holding['name']}")
        xy = np.asarray(xy, float)
        self._learn(name, xy)
        # The leaning hand goes down on an arc round the shoulder, 13 to 21 mm from 8 cm up, and the way down is worked out backwards from where it has to end. That end is farther out than the
        # middle of the thing: with the tips right over it the fingers hold a low thing by its near edge, and being 1 or 2 mm short they squeeze it away
        past = lambda lean: PAST_MM * np.sin(np.radians(lean)) + (0.0 if own else self.farther) if lean else 0.0
        short = lambda lean: 0.0 if own else self.cam.still_short(xy, lean)
        side = self.rig["gripper"]["side_clearance_mm"] if side_mm is None else side_mm
        width, tip = float(spec["grasp"]["width_mm"]), float(spec["grasp"]["tip_mm"])
        if not self.env.allows_target(*xy):
            raise SkillError("out_of_reach", f"{name} at ({xy[0]:.0f}, {xy[1]:.0f}) mm is outside the workspace, put it closer")
        open_local, held_local = grasp_point(width, side), grasp_point(width)
        leans, found, at_target, round_ = self._leans(), None, {}, spec["shape"]["type"] == "cylinder"
        for lean, share in sorted(((v, k) for v in leans for k in ((1.0, 0.5, 0.0) if v else (1.0,))), key=lambda c: (-c[1], abs(c[0] - prefer), c[0])):       # at the very end of the reach less far out has to do
            # leaning, the finger pads slant across the thing and their lower edge is lower than their middle: take it a little higher, or they hold it by its near bottom
            # edge, where it swings when lifted, and scrape along the table
            half, higher = _height(spec["shape"]) / 2, 4.0 + PAD_MM * np.sin(np.radians(lean))
            low = tip if not lean else max(tip, higher if higher < half else min(half, 4.0 + lip(lean)))          # a flat thing: as low as the lower edge allows, there is little to hold it by
            found = self._posture(xy + short(lean), low, open_local, yaws, lean, width + 2 * side, round_, _height(spec["shape"]), around=True, past=share * past(lean))
            if found and onto is not None and len(leans) > 1:        # it must be able to go on from there
                if not self.env.allows_target(*onto):
                    raise SkillError("out_of_reach", f"the drop point ({onto[0]:.0f}, {onto[1]:.0f}) mm is outside the workspace, move it")
                for there in self._lean_order(lean, drop):
                    key = there, round(found[3])                # it is put down the same way off straight across as it was taken
                    if key not in at_target:
                        bearing = float(np.degrees(np.arctan2(onto[1], onto[0] - PAN_AXIS_X)))
                        at_target[key] = self._posture(onto, found[2] + support_mm + 1.0 + 8.0 * np.sin(np.radians(there)), held_local,
                                                       [bearing + 90.0 + found[3]], there, width, drop)
                    if at_target[key]:
                        break
                else:
                    found = None
            if found:
                break
        if not found:
            why = "" if len(leans) == 1 else ", even leaning the hand" + ("" if onto is None else ", that also reaches where it goes")
            raise SkillError("out_of_reach", f"{name} at ({xy[0]:.0f}, {xy[1]:.0f}) mm: the gripper cannot take a suitable pose{why}")
        hover, down, tip, skew, more = found
        opened, open_local = self.gripper.pct(width + 2 * (side + more)), open_local + [more, 0.0, 0.0]
        shape = spec["shape"]
        top = shape["size_mm"][2] if "size_mm" in shape else shape.get("height_mm", 0.0)

        self.arm.grip(opened)
        try:
            self._go_above(hover, open_local, lean)
        except (SafetyError, Unreachable) as exc:
            raise SkillError("path", f"no feasible path to above {name}: {exc}") from exc
        done, height = self._lower(down, top)
        if done.status == "contact":
            self._back_up([hover] + down)
            raise SkillError("blocked", f"touched something {height:.0f} mm above the table while lowering and did not go on. It may be resting on {name}")
        self.arm.grip(0.0, 0.5)
        gap = self._gap()
        tol = self.rig["gripper"]["width_tolerance_mm"]
        if gap < width - tol:
            self.arm.grip(opened)
            self._back_up([hover] + down)
            if lean and not own:
                self._missed = name, xy
            raise SkillError("missed", f"after closing the finger gap is only {gap:.0f} mm, {name} was missed")
        for _ in range(SQUARING):                               # every time the flat pads close on a turned cube they turn it a little squarer
            if not lean or round_ or gap <= width + tol:
                break
            self.arm.grip(opened)
            self.arm.grip(0.0, 0.5)
            gap = self._gap()
        if lean and not round_ and gap > width + tol:
            self.arm.grip(opened)
            self._back_up([hover] + down)
            raise SkillError("missed", f"the finger gap is {gap:.0f} mm for a {width:.0f} mm {name}: it is held askew, take it again")
        off = self._in_hand(xy, tip, 8.0 + abs(past(lean))) if lean else [float(np.clip(self._hand_y(xy), -8.0, 8.0)), 0.0]      # offset from where it stopped, made up for when placing
        self.last_pick = {"joints_deg": self.arm.state()["measured"][:5], "lean": lean}
        held_local = held_local + [0.0, *off]
        q = self._ref()[:5]
        at = self.kin.point(q, held_local)
        self._lift_off(q, at[:2], held_local, gap, lean, [hover] + down)
        gap = self._gap()
        if gap < width - tol:
            self.arm.grip(opened)
            raise SkillError("dropped", f"{name} fell while lifting")
        self.holding = {"name": name, "width_mm": width, "tip_mm": tip, "side_mm": side, "off_mm": [float(v) for v in off], "lean": lean, "skew": skew}
        return {"gap_mm": round(gap, 1), "at_mm": [round(float(v), 1) for v in at[:2]]}

    def place(self, xy_robot, support_mm: float = 0.0, yaw_deg: float | None = None, top_mm: float = 0.0, lean: float | None = None, drop: bool = False) -> dict:
        """Put the held object at xy_robot (arm coordinates); support_mm is the height of the surface above the table. lean asks for exactly that lean of the
        hand; otherwise it leans as little as the reach and the way the object was taken allow.

        Let go if something is touched on the way down, but not much higher than top_mm (the plate rim, say): then it was
        not the support surface.
        """
        if not self.holding:
            raise SkillError("empty", "nothing in the hand")
        h = self.holding
        local, tip = grasp_point(h["width_mm"]) + [0.0, *h["off_mm"]], h["tip_mm"] + support_mm + 1.0
        if not self.env.allows_target(*xy_robot):
            raise SkillError("out_of_reach", f"the drop point ({xy_robot[0]:.0f}, {xy_robot[1]:.0f}) mm is outside the workspace")
        bearing = float(np.degrees(np.arctan2(xy_robot[1], xy_robot[0] - PAN_AXIS_X)))
        taken, asked, lean, down = h.get("lean", 0.0), lean, None, None
        # held tilted against the table, its lower edge lands this much earlier. Pressed on down as if it were level, a cube 30 degrees askew was stood on its edge and fell to either side
        early = lambda there: h["width_mm"] / 2 * np.sin(np.radians(abs(there - taken)))
        try:
            for there in [v for v in self._lean_order(taken, drop) if asked in (None, v)]:     # the least leaning first: a hand lying flat hits plate rims
                if not there:
                    try:
                        hover = self._solve(xy_robot, self.travel + support_mm, local, bearing if yaw_deg is None else yaw_deg)
                        yaw = self.kin.jaw_yaw_deg(hover)
                        top = self._solve(xy_robot, self.travel, local, yaw, seed_deg=hover)
                        lean, down = 0.0, self._vertical(top, xy_robot, self.travel, tip + early(0.0), local, yaw)
                    except Unreachable:
                        continue
                else:
                    posture = self._posture(xy_robot, tip + early(there), local, [bearing + 90.0 + h.get("skew", 0.0)], there, h["width_mm"], False)
                    if not posture and drop:
                        posture = self._posture(xy_robot, tip + early(there), local, [], there, h["width_mm"], True)
                    if not posture:
                        continue
                    (top, down, tip, *_), lean = posture, there
                break
            if down is None:
                raise Unreachable(f"cannot put it down at ({xy_robot[0]:.0f}, {xy_robot[1]:.0f}) mm without tipping it over")
            self._go_above(top, local, lean)
        except (SafetyError, Unreachable) as exc:
            raise SkillError("path", f"no feasible path to the drop point: {exc}") from exc
        if self._gap() < h["width_mm"] - self.rig["gripper"]["width_tolerance_mm"]:
            self.holding = None
            raise SkillError("dropped", f"{h['name']} fell on the way")
        done, height = self._lower(down, h["tip_mm"] + max(top_mm, support_mm) + early(lean))
        if done.status == "contact" and height > max(tip + 6, h["tip_mm"] + top_mm + 5) + early(lean):
            self._back_up([top] + down)
            raise SkillError("blocked", f"touched something {height:.0f} mm above the table while putting down, did not let go")
        at = self.kin.point(done.measured_deg[:5], local)
        release_yaw = self.kin.jaw_yaw_deg(done.measured_deg[:5])
        self.arm.grip(self.gripper.pct(h["width_mm"] + 2 * h["side_mm"]), 0.5)
        self.holding = None
        q = self._ref()[:5]
        self._lift_off(q, self.kin.point(q, local)[:2], local, self._gap(), lean, [top] + down)
        self.last_place = {"at_mm": [round(float(v), 2) for v in at[:2]], "joints_deg": done.measured_deg[:5], "yaw_deg": round(release_yaw, 1),
                           "hand_y_mm": round(h["off_mm"][0], 2), "lean": lean}
        return self.last_place

    def touch(self, xy_robot, lean_deg: float = 0.0, floor_mm: float = -30.0, far: bool = False) -> np.ndarray:
        """Close the fingers and touch the table lightly while going down; return the joint readings at the moment of contact.
        Used to measure the table height and the zeros.

        Not by pressing hard: the base is not fixed and tips up under load. An obstructed finger starts to lag behind the
        command; stop after a little extra and find in the record when the lag began.
        The last stretch only turns the shoulder, so the finger comes down on an arc. Straight up and down needs three
        joints together, one of which always reverses half way, and with real joint friction the lag at a reversal cannot
        be told from touching the table. floor_mm is the deepest it goes.
        far: hover leaning too, with the wrist turned as when gripping far out, so the same edge of the fingertip comes down everywhere.
        """
        if self.holding:
            raise SkillError("holding", "holding something, cannot touch the table")
        local = grasp_point(2.0)
        bearing = float(np.degrees(np.arctan2(xy_robot[1], xy_robot[0] - PAN_AXIS_X)))
        self.arm.grip(self.rig["gripper"]["closed_pct"])
        top, most = TOUCH_FROM_MM, ()
        if far:
            found = self._posture(xy_robot, 6.0, local, [], lean_deg, 4.0)
            if not found:
                raise Unreachable(f"cannot touch the table at ({xy_robot[0]:.0f}, {xy_robot[1]:.0f}) mm leaning {lean_deg:.0f} deg")
            hover = found[0]
            low = self._solve(xy_robot, 0.0, local, bearing + 90.0, seed_deg=found[1][-1], near=True, lean_deg=lean_deg, max_tilt_deg=3.0)
        else:
            hover = self._solve(xy_robot, self.travel, local, bearing)
            low = self._solve(xy_robot, 0.0, local, bearing, seed_deg=hover, lean_deg=lean_deg)       # the pose just touching the table
        shoulder = np.array([0.0, 1.0, 0.0, 0.0, 0.0])

        def tip(q):
            return self.kin.point(q, (-8.9, 0.0, TIP_Z))[2]
        turns = np.arange(-40.0, 25.0, 0.25)                    # how high the fingertip is for each shoulder angle
        heights = np.array([tip(low + t * shoulder) - tip(low) for t in turns])
        rise = [tip(low + d) - tip(low - d) for d in np.eye(5) / 2]
        if far:
            top, most, floor_mm = FAR_TOUCH[0], (FAR_TOUCH[1] * abs(rise[1]),), floor_mm - FAR_TOUCH[2]
        path = [low + t * shoulder for t, h in zip(turns, heights) if floor_mm <= h <= top]
        path = path[::4] + [path[-1]]
        self._go(self._hover_path(hover, local, lean_deg if far else 0.0))
        if far:                                                 # come to the start from above. Coming from below, the shoulder has to turn round first, which takes 7 degrees of push
            self._go([low + turns[np.abs(heights - top - ABOVE_START_MM).argmin()] * shoulder], 0.6)       # that far out: on the real arm it never got going at 39 cm (2026-12-31)
        self._go([path[0]], 0.6)
        done = self._go(path[1:], TOUCH_SPEED, 0.0, floor_mm - 3, gentle=True, press=(rise, TOUCH_LAG_MM, *most))
        self._go([path[0], hover], 0.6, tip_min=floor_mm - 3)
        log = np.array(done.trace)
        heard = [tip(q) for q in log[:, :5]], [tip(q) for q in log[:, 5:]]
        i = far_contact(*heard) if far else None
        i = first_contact(*heard) if i is None else i
        if i is None:
            raise SkillError("no_contact", f"reached {floor_mm:.0f} mm in the model and still did not feel the table")
        return log[max(i - 2, 0):i + 3, 5:].mean(0)
