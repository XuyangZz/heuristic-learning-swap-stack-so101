"""Bringing things nearer that stand beyond the upright hand (needs workspace.far_mm).

The precise part of the tasks (1 mm of clearance in the slots, a ring over the post) is only done near the base with the
hand upright. So what stands far out or far to the side is first brought in: the hand leans outwards as far as needed, takes
hold of something, lifts it a hair and moves home. Then it is let go and photographed again.

The slot box is taken across its middle and carried in just above the desk, in two goes from very far out. It may be turned
by any angle: leaning, the fingers can only close straight across the arm, so they open wide enough to fit over the box
however it lies, and turn it square as they close. At some angles it slips out of them; then, or if something stands too
close to it, it is towed by the bar standing in it, and follows along the desk. That takes more: the bar sticks out by 10 mm
only, and far out the height of the hand is known to 5 mm. A slanting bar is squeezed straight and turns the light box with
it. Lying crosswise the bar would be held by its two narrow ends and the box pulled in across its short side: on a desk with
much friction the fingers slipped off and the box fell over (2026-12-31, simulation). So then the box is turned first: the
closed fingertips go down on its near side and push one end of it outwards. The hand leans outwards, so its tips touch the
box low down, and the box turns instead of tipping. The post of task 3 is towed by its rod, or by the ring on it. (Loose
rings are simply picked up and put down nearer, see stack.Stacker.)

The hand keeps one lean from gripping to letting go: a change would tip what it holds.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import islice

import numpy as np

from .kinematics import Unreachable, grasp_point
from .safety import SafetyError, densify
from .skills import FIRM, PAD_MM, SkillError, lip
from .slots import BoxView, at, other, polar, turned

LEANS = tuple(float(v) for v in range(10, 76, 5))       # degrees outwards, the least that will do
LONGER = 14.0                   # mm: the wrist may be this much farther from the shoulder than the straight arm is long, by Robot._too_far; 12 at most were found with a posture that exists, so that looking for
                                # one is not tried where there is none. That had taken 2 to 5 s at 41 cm
FURTHEST = 65.0, 45.0, 25.0     # with one of these leans the fingertips get nearly as far as with any, near the desk
SEEDS = ((20.0, 10.0, 50.0), (50.0, -40.0, 40.0), (75.0, -65.0, 15.0))      # shoulder, elbow, wrist: where to start looking for a posture
NUDGES = np.array([[0, 0, 0, 0, 0], [0, 3, -3, 0, 0], [0, -3, 3, 0, 0], [0, 6, -6, 0, 0], [0, -6, 6, 0, 0], [0, 0, 0, 4, 0], [0, 0, 0, -4, 0]], float)         # the search sometimes gets stuck starting from the posture before: then start a few degrees beside it
JUMP = 12.0                     # from one point of a path to the next no joint may turn more than this (degrees)
WRIST = -85.0                   # turned this way the wrist camera is on the upper side of the leaning hand, 12 cm above the desk; the other way it would touch the desk
HOMES = (205.0, 215.0, 197.0, 225.0)        # mm from the turning axis: where to put a thing down, best first
SIDEWAYS = 36.0                 # degrees left or right of straight ahead at most, where the arm does not hide it
SHORT = (0.0, 15.0, 30.0, 50.0, 75.0, 100.0, 130.0, 160.0)         # with one lean it may not come all the way in: then this many mm less, and the rest with another tow
SPEED = 0.35                    # speed of towing, 3-4 cm/s


@dataclass
class Handle:
    """What the fingers close on."""
    xy: np.ndarray              # where, arm coordinates
    width: float                # how thick it is there, mm
    room: float                 # how far each finger stays from it while going down, mm
    low: float                  # what the fingertips must stay above, mm over the desk: the top of the box, say
    top: float                  # how high it reaches, mm over the desk
    up: float                   # lift it this much while towing, mm
    shift: float = 0.0          # aim this much farther out than its middle, mm: after a miss, somewhere else on purpose
    hold: float = np.inf        # hold it by the part below this height, mm: a wide side need not be held in the middle, which leaning far would mean aiming 2 cm farther out
    dig: float | None = None    # what is below (the top of the box) may be touched: go as deep as DIG says and this much deeper, mm. None: keep well clear of it
    close: bool = False         # the fingers may come as close to what is below as their round ends allow


@dataclass
class Way:
    """How to fetch it, worked out before anything moves."""
    handle: Handle
    lean: float
    hover: np.ndarray
    down: list
    height: float               # of the fingertips when gripping, mm over the desk
    to: tuple[float, float]     # where the handle goes: mm from the axis, degrees


def beside(r: float, local) -> float:
    """How many degrees farther left than straight towards a thing r mm away the hand leans, with the point local of it over the thing. It can only lean in the plane of the arm, and that passes beside what
    is between the fingers: by 26 mm when they are open for the box. Asked to lean straight towards it, the hand tilted sideways instead, one finger 3 mm lower than the other, and leaning more than 55 degrees
    there was no posture at all: 2 cm less reach, and 5 s of looking for one with the arm standing still (2027-01-01)."""
    return float(np.degrees(np.arcsin(np.clip(local[0] / r, -1.0, 1.0))))


class Tow:
    """The motion, for anything. gap_on_way(a, b) says how close other things are to a straight swing from a to b; clear(points) whether what is towed, and the hand, fit through there."""

    def __init__(self, robot, gap_on_way, sweep: float, high: float, things=lambda: ()):
        """things() lists what stands on the table, for Robot.unfold."""
        self.robot, self.arm, self.kin, self.things = robot, robot.arm, robot.kin, things
        self.gap_on_way, self.sweep, self.high = gap_on_way, sweep, high

    def able(self) -> bool:
        env = self.robot.env
        return env.far > env.ws["radius_mm"][1]

    # ---- working it out ----
    def solve(self, xy, height, lean, local, seed=None):
        """Without a seed, of the postures that do it the one farthest from the ends of the joints: from one at the very end of the elbow there was no way on with the bar in the hand."""
        (r, b), limits, best = polar(xy), self.kin.limits[1:4], None
        if self.robot._too_far(xy, height, lean, LONGER if lean else None):
            raise Unreachable("too far")
        plane = b + beside(r, local)
        for s in [np.asarray(seed, float)[:5] + n for n in NUDGES] if seed is not None else [(-b, *v, WRIST) for v in SEEDS]:
            try:
                q = self.robot._solve(xy, height, local, plane + 90.0, seed_deg=s, near=True, lean_deg=lean, max_tilt_deg=3.0, toward_deg=plane)
            except Unreachable:
                continue
            if seed is not None:
                if np.abs(q - np.asarray(seed, float)[:5]).max() < JUMP:
                    return q
                continue
            left = float(np.minimum(q[1:4] - limits[:, 0], limits[:, 1] - q[1:4]).min())
            if best is None or left > best[0] + 0.5:
                best = left, q
        if best is None:
            raise Unreachable("no posture")
        return best[1]

    def descent(self, xy, height, lean, local, b, gap: float) -> tuple:
        """(above xy, the way down from there). Leaning, only the shoulder moves, see Robot._raised."""
        robot = self.robot
        if not lean:
            hover = self.solve(xy, robot.travel, lean, local)
            return hover, robot._vertical(hover, xy, robot.travel, height, local, b + 90.0, lean)
        low = self.solve(xy, height, lean, local)
        return robot._raised(low, gap), [low]

    def line(self, q, stops, height, lean, local, halve: int = 0) -> list:
        """Through stops (distance, bearing), swinging round the axis, at one height with one lean, the closing direction straight across all the way. The first stop is where q is.
        A step that turns a joint by more than JUMP may be halved halve times: with the arm almost straight the elbow really turns that far for a few mm, while a posture with the elbow bent the other way stays as far off."""
        path = []
        for (r0, b0), (r1, b1) in zip(stops[:-1], stops[1:]):
            n = max(2, int(np.ceil(max(abs(r1 - r0), np.radians(abs(b1 - b0)) * max(r0, r1)) / 5)) + 1)

            def step(q, s0, s1, halve):
                try:
                    return [self.solve(at(r0 + s1 * (r1 - r0), b0 + s1 * (b1 - b0)), height, lean, local, q)]
                except Unreachable:
                    if not halve:
                        raise
                half = step(q, s0, (s0 + s1) / 2, halve - 1)
                return half + step(half[-1], (s0 + s1) / 2, s1, halve - 1)
            for s0, s1 in zip(np.linspace(0, 1, n)[:-1], np.linspace(0, 1, n)[1:]):
                path += step(q, s0, s1, halve)
                q = path[-1]
        return path

    @staticmethod
    def detours(start, end) -> list:
        """The direct way, first in and then round, first round and then in."""
        (r0, b0), (r1, b1) = start, end
        ways = [[start, end]]
        if abs(b1 - b0) > 8 and abs(r1 - r0) > 15:
            ways += [[start, (r1, b0), end], [start, (r0, b1), end]]
        return ways

    @staticmethod
    def points(stops) -> list:
        out = []
        for (r0, b0), (r1, b1) in zip(stops[:-1], stops[1:]):
            n = max(2, int(max(abs(r1 - r0), np.radians(abs(b1 - b0)) * max(r0, r1)) / 12))
            out += [at(r0 + s * (r1 - r0), b0 + s * (b1 - b0)) for s in np.linspace(0, 1, n)]
        return out

    def _aim(self, handle: Handle, lean: float) -> tuple:
        """Where the fingertips go with the hand leaning that much: (distance and bearing of the point between them, the same as the arm counts it, height over the desk)."""
        (r, b), slope = polar(handle.xy), np.tan(np.radians(lean))
        spare = OVER + lip(lean) if handle.dig is not None else 1.0 + (lip(lean) if handle.close else PAD_MM * np.sin(np.radians(lean)))             # the lower edge of the slanting fingers clears what is below by that
        height = min(max(handle.low + spare, 4.0), handle.top - 3.0)
        start = r + handle.shift + (min(handle.top, handle.hold) - height) / 2 * slope, b                       # the slanting pads cross the middle of what sticks out, not its top edge
        return start, at(*start) + self.robot.cam.still_short(handle.xy, lean), height

    def _gets_there(self, handle: Handle) -> bool:
        """Whether the fingertips get there at all; a quick answer, from how the hand leans where the arm is longest."""
        for lean in FURTHEST:
            _, spot, height = self._aim(handle, lean)
            if self.robot._too_far(spot, height, lean, LONGER - 3.5):           # leaning like that it is 10 at most
                continue
            try:
                self.solve(spot, height, lean, grasp_point(handle.width, handle.room))
                return True
            except Unreachable:
                continue
        return False

    def plan(self, handle: Handle, homes, clear, enough: float = 1.0) -> tuple[Way, list]:
        """The least lean that brings it to the best home, or within enough mm of it. Returns (way, stops). Raises SkillError if it cannot be fetched; nothing moves."""
        robot, homes, best, shut, reaches = self.robot, list(homes), None, False, False
        r, b = polar(handle.xy)
        if not homes:
            raise SkillError("crowded", "there is no free place in front of the arm to bring it to")
        local, held = grasp_point(handle.width, handle.room), grasp_point(handle.width)
        for lean in LEANS:
            start, spot, height = self._aim(handle, lean)
            try:
                hover, down = self.descent(spot, height - (0.0 if handle.dig is None else DIG * np.sin(np.radians(lean)) + handle.dig), lean, local, b, handle.width + 2 * handle.room)
                low = self.solve(spot, height + handle.up, lean, held, down[-1])
            except Unreachable:
                continue
            for n, to in enumerate(homes):
                for short in SHORT:
                    goal = max(to[0], min(to[0] + short, start[0] - 25.0)), to[1]
                    if best is not None and goal[0] + 4.0 * n >= best[0] - 5.0:             # not better than what a smaller lean does
                        break
                    try:
                        self.solve(at(*goal), height + handle.up, lean, held)               # the far end of the way first: that is where most fail
                    except Unreachable:
                        continue
                    stops = next((s for s in self.detours(start, goal) if clear(self.points(s))), None)
                    if stops is None:
                        shut = True
                        continue
                    reaches = True
                    try:
                        self.line(low, stops, height + handle.up, lean, held, 3)              # as in tow: stretched out the first few mm turn the elbow a lot
                    except Unreachable:
                        continue
                    best = goal[0] + 4.0 * n, Way(handle, lean, hover, down, height, goal), stops
                    break
                if best is not None and best[0] <= homes[0][0] + enough:
                    return best[1], best[2]
        if best is None:
            blocked = shut and not reaches
            raise SkillError("crowded" if blocked else "out_of_reach", f"at {r / 10:.0f} cm, {side_of(b)}: " + (
                "something is in the way of bringing it nearer" if blocked else "the hand cannot bring it nearer" if self._takes(handle) else "the hand cannot take hold of it there, even leaning"))
        return best[1], best[2]

    def _takes(self, handle: Handle) -> bool:
        """Whether the hand gets hold of it at all, whatever happens next."""
        for lean in LEANS:
            try:
                self.solve(handle.xy, handle.low + 10.0, lean, grasp_point(handle.width, handle.room))
                return True
            except Unreachable:
                continue
        return False

    # ---- doing it ----
    def above(self, way: Way, local) -> None:
        """Travel to above the handle, high enough to pass over other things if the direct way comes too close to them."""
        robot, usual = self.robot, self.robot.travel
        if robot.at_rest():
            robot.unfold_towards(way.handle.xy, self.things())
        path = None
        if self.gap_on_way(self.kin.point(robot._ref()[:5], local)[:2], way.handle.xy) < self.sweep:
            try:
                robot.travel = self.high
                high = robot._raised(way.hover, robot._gap(), self.high) if way.lean else self.solve(self.kin.point(way.hover, local)[:2], self.high, way.lean, local)
                path = robot._hover_path(high, local, way.lean) + [way.hover]
            except Unreachable:                                     # too far out to pass that high
                pass
            finally:
                robot.travel = usual
        robot._reach(path or robot._hover_path(way.hover, local, way.lean))

    def take(self, way: Way, fits, look=None) -> float | None:
        """Go there, down, and close. fits(gap) says which width it now holds, or None if it is not the thing. Returns that width. Raises SkillError, open and up again, if it missed.
        look, if given, is called above it: if that says no, the hand stays up there and None comes back."""
        robot, h = self.robot, way.handle
        local, wide = grasp_point(h.width, h.room), robot.gripper.pct(h.width + 2 * h.room)
        self.arm.grip(wide)
        try:
            self.above(way, local)
        except (SafetyError, Unreachable) as exc:
            raise SkillError("path", f"no feasible path out there: {exc}") from exc
        if look is not None and not look():
            return None
        done, height = robot._lower(way.down, h.top)
        if height > max(way.height + 6.0, 0.0 if h.dig is None else h.top + 1.5):       # a finger rests on something. On the end of the bar it may: it slides off as they close
            robot._back_up([way.hover] + way.down)
            raise SkillError("blocked", f"the fingers stopped {height:.0f} mm above the desk instead of {way.height:.0f}; they rest on something")
        if h.dig is not None:
            self.arm.comply()                                       # resting on what is below: no longer pressing on it while the fingers slide along
        self.arm.grip(0.0, 0.4)
        self.closed_to = gap = robot._gap()
        width = fits(gap)
        if width is None:
            self.arm.grip(wide, 0.4)
            robot._back_up([way.hover] + way.down)
            raise SkillError("missed", f"the fingers closed to {gap:.0f} mm apart, so it is not between them")
        self.arm.comply()
        return width

    def tow(self, way: Way, stops, width: float, least: float | None = None) -> dict:
        """Holding it, move it along stops and let go. The hand is open and up afterwards, still leaning; moving aside for the next photo sets it upright."""
        robot, h, held, q = self.robot, way.handle, grasp_point(width), self.robot._ref()[:5].copy()
        wide = robot.gripper.pct(h.width + 2 * h.room)
        start, jaw = self.kin.point(q, held), self.kin.jaw_yaw_deg(q)
        level = float(start[2] - robot.env.surface.z(start[0], start[1])) + h.up
        path, here, why = None, polar(start), None
        up, out = self.kin.pose(q)[1][:, 2], np.asarray(start[:2]) - at(0.0, 0.0)
        leans = -float(np.degrees(np.arcsin(up[:2] @ out / np.hypot(*out))))                  # how far it really leans now
        for more, lean in ((0.0, way.lean), (0.0, leans), (8.0, way.lean), (8.0, leans), (20.0, leans), (40.0, leans), (60.0, leans)):              # the last bit may be out of reach with this lean: then a bit less
            try:
                path, way_in = [self.solve(start[:2], level, lean, held, q)], [here, *stops[1:-1], (min(stops[-1][0] + more, here[0]), stops[-1][1])]
                try:
                    path += self.line(path[0], way_in, level, lean, held, 3)
                except Unreachable:                                 # at the very end of the reach the posture found for lifting can be a dead end: go on from the one it really is in
                    path += self.line(q, way_in, level, lean, held, 3)
                path = densify(np.vstack([robot._ref()[None, :5], *path]))
                robot.env.check(path, robot._gap())
                break
            except (Unreachable, SafetyError) as exc:
                path, why = None, exc
        if path is None:                                            # just let go. Taking hold may have turned it, so the next photo may show another way
            self.leave(held, wide, way.lean)
            raise SkillError("no_way", f"no path for bringing it nearer: {why}")
        status = self.arm.reach(path[1:], SPEED, FIRM).status              # also with the hand hardly leaning: at 28 cm the base joint is already hard to turn
        still, end = robot._gap() > (least or width) - 3.5, robot._ref()[:5].copy()               # least: it may have turned to its narrower side on the way
        self.leave(held, wide, way.lean)
        if not still:
            raise SkillError("dropped", "it slipped out of the fingers on the way")
        return {"to_mm": np.round(self.kin.point(end, held)[:2], 1).tolist(), "lean_deg": way.lean, "status": status, "turned_deg": float((self.kin.jaw_yaw_deg(end) - jaw + 180.0) % 360.0 - 180.0)}

    def leave(self, held, wide: float, lean: float) -> None:
        """Let go and lift straight up."""
        robot = self.robot
        self.arm.comply()
        self.arm.grip(wide, 0.4)
        q = robot._ref()[:5]
        p = self.kin.point(q, held)
        robot._glide(robot._up(q, p[:2], held, robot._gap(), lean) if lean else
                     robot._vertical(q, p[:2], float(p[2] - robot.env.surface.z(p[0], p[1])), robot.travel, held, self.kin.jaw_yaw_deg(q), lean), 0.5)


def side_of(b: float) -> str:
    return f"{abs(b):.0f} degrees to the {'left' if b > 0 else 'right'}"


# ---- the slot box ----
ROOM, TIGHT = 21.0, 10.0        # mm on each side of the bar while going down: enough for any heading; and for a bar pointing at the arm with something standing close by
SLANTED = 25.0                  # with only TIGHT room the bar may be turned this much
SHIFTS = (0.0, 0.0, 7.0, 7.0, -7.0, -7.0)                # mm farther out: where to take the bar, changed after every two misses (one for each slot)
OVER, DIG = 3.0, 8.0            # mm: the fingers pass this far over the top of the box, as near the arm (the moving one dips by 2 mm as it closes); less DIG times the sine of the lean, because a hand that leans
                                # is higher than it reads, the more the more it leans: 2 mm at 15 degrees, 4 to 6 at 50, and touching the desk does not show it (every touch leans alike). On the real arm
                                # (2027-01-01) the fingers closed above the bar, which sticks out of the box by 10.5 mm, five times in a row. Should they meet the box they rest on it
DEEPER, DEEPEST = 4.0, 8.0      # how they closed tells which way it was wrong. On nothing: too high, so much lower next time. On the side of the box, with one finger beside it or in the empty slot: too low
ENDS = 6.0                      # the gap after closing is the bar's length within this many mm: held by its two ends
ACROSS, INWARDS = 65.0, 250.0   # turned more than this (degrees) from pointing at the arm and farther out than this (mm): the box is turned first. Nearer it only swings round, along its long side, which is safe
TIPS = (-13.0, 8.0)             # mm: how far the two closed fingertips reach to the right (the moving one) and to the left of the fixed finger's inner face, seen from the arm
INSIDE, BEFORE, PAST, TIP_UP = (12.0, 8.0, 5.0), 8.0, 5.0, 10.0         # turning it: the tips push at least this far from the middle of the box (first, second, third try), go down this far in front of it,
                                # at least PAST at the height of its upper edge, and stay TIP_UP above the desk, mm: low enough for the box not to tip, high enough not to scrape along the desk far out
LEVER, LEFT = 42.0, 30.0        # that end moves about LEVER mm per radian. Stop when about LEFT degrees remain
VERY_FAR, ENOUGH = 370.0, 50.0  # the push moves the box a cm or two farther out. Beyond VERY_FAR mm stop when about ENOUGH degrees remain, or it ends up out of reach
HAUL_FROM, HAUL_TO, HAUL_NEAR = 355.0, 300.0, 35.0      # mm: beyond INWARDS the box itself is taken, not the bar: that does not depend on how high the hand really is, nor on which slot the bar is in. On the
                                # real arm (2027-01-01) the fingers closed above the bar five times in a row, and then the box was held at the first go. From beyond HAUL_FROM it is first carried in to
                                # HAUL_TO, or HAUL_NEAR short of that: looking on for a posture that gets it all the way took 5 s, with the arm standing still
DIAGONAL = 39.0, 51.5           # degrees from the plane of the arm, the outer end to the left: turned like this the box has its diagonal between the fingers, slides out 15 mm as they turn it square, and
                                # slips out if they come down 4 mm short. Take the bar then; that holds here, 4 mm short or too far, and the box at all other angles (2027-01-01, simulation with the real
                                # outline of the fingers and a slippery box; turned the other way the moving finger has the far corner, and it does not slide)
HAUL_LOW = 2.5                  # mm: the fingers stay this far from the desk, and a little more the more they lean. As low as that, because the hand may really be 5 to 8 mm higher than it reads: taken 4 mm
                                # higher, a light box was held by its top 7 mm only, and fell over when it was let go (1 of 80 layouts, simulation)
AIMS = (28.0, 6.0), (28.0, 3.0), (28.0, 0.0), (25.0, 0.0), (22.0, 0.0), (19.0, 0.0), (16.0, 0.0), (13.0, 0.0)           # where to aim at the box, the best first, the others for when that is out of reach:
                                # around half this height, mm, and this much farther out. Leaning, a finger runs across the side of the box like a slanting band, its tip farthest out, and touches with its
                                # last 10 mm only; so it should cross the middle of that side; and while the closing fingers turn a slanting box square it moves out by 5 to 15 mm. Aimed 8 to 12 mm less
                                # far out, the tip just got to the near corner, and the box went round it and shot out (real arm, 2027-01-01, 41 cm away)
HAUL_UP = 4.0                   # mm: carry it this high. So wide open the fingers are not parallel, they hold the box by its upper edges; sliding it like that it rears up, hanging it is steady
WIDEST = 68.0                   # mm: how far the fingers open for the box, as far as they can: its diagonal is 64
SWIVELS, NUDGE = 3, 45.0        # turn it at most this many times in a row. If the fingers do not reach that, tow it by the ends after all, but only this many mm


class BoxFetch(Tow):
    """Works with the hand of task 2 (swap_keep.Keeper), which knows the box, the bar and what else is on the desk."""

    def __init__(self, hand):
        from .swap_keep import HIGH, SWEEP
        super().__init__(hand.robot, hand._gap_on_way, SWEEP, HIGH[0], lambda: hand._things(hand.where))
        self.hand, self.geo = hand, hand.geo
        self.misses = 0                         # how often in a row it did not get hold of the bar
        self.swivels = 0                        # how often in a row the box was turned on the spot
        self.slipped = False                    # the box itself was taken last and not held
        self.saw: str | None = None             # the slot the hand itself has seen the bar in
        self.dig, self.closed_to = 0.0, 0.0     # deeper than DIG says, learned from how the fingers closed; how far apart they were the last time

    def _homes(self, view: BoxView, start):
        """Places to tow the bar to, best first: where the box can be swapped as it will stand there, then anywhere it can be seen."""
        crosswise = abs(turned(view.xy_mm, view.yaw_deg)) > 75.0
        ways = sorted(((abs(b - np.clip(start[1], -SIDEWAYS, SIDEWAYS)) + 0.5 * k, r, float(b)) for k, r in enumerate(HOMES) for b in np.arange(-SIDEWAYS, SIDEWAYS + 1, 6.0)))
        good, second = 0, []
        for _, r, b in ways:
            yaw = b + 90.0 if crosswise else b
            if self.hand._in_a_bad_spot(view, at(r, b), yaw):
                continue
            there = replace(view, xy_mm=at(r, b), yaw_deg=yaw)
            try:
                for side in ("left", "right"):
                    self.hand.plan(replace(there, bar=side), other(side))
            except SkillError:
                second.append((r, b))
                continue
            yield r, b
            good += 1
            if good == 3:
                return
        yield from second[:3]

    def bring(self, view: BoxView) -> dict:
        """Fetch the box. The hand is empty and up afterwards; take a new photo next. Raises SkillError, with the bar let go, if it did not work."""
        from .swap_keep import SPACE, leftward
        hand, geo = self.hand, self.geo
        if self.robot.holding:
            raise SkillError("holding", "already holding something")
        box = np.asarray(view.xy_mm, float)
        side = view.bar or self.saw or view.maybe or "left"         # from this far it may not be clear which slot the bar is in: try the likelier one first, then the other
        if self.misses % 2 and not self.saw:
            side = other(side)
        bar = box + leftward(view.yaw_deg) * geo.y(side)
        (r, b), turn, nudge = polar(bar), abs(turned(box, view.yaw_deg)), False
        if polar(box)[0] > INWARDS and not DIAGONAL[0] < self._lies(view) < DIAGONAL[1] and not self.slipped:
            try:
                return self.haul(view)
            except SkillError as exc:
                if exc.code not in ("out_of_reach", "crowded"):             # the box may have moved: look again, then try the bar
                    self.slipped = True
                    raise
        self.slipped = False
        across = turn > ACROSS + (8.0 if self.swivels else 0.0)                          # turned once already, a bit more will do: every push also moves it farther out
        if r > INWARDS and across:
            nudge, self.saw = True, None
            try:
                if self.swivels < SWIVELS:
                    return self.swivel(view)
            except SkillError as exc:
                if exc.code not in ("out_of_reach", "crowded"):
                    raise

        def grip(side: str) -> tuple:
            """How to take the bar in that slot and where to go with it: (way, stops, where the bar stands)."""
            bar = box + leftward(view.yaw_deg) * geo.y(side)
            (r, b), space = polar(bar), hand._room(bar)
            room = ROOM if space >= SPACE or turn > SLANTED else TIGHT
            if space < (SPACE if room == ROOM else SPACE - (ROOM - TIGHT)):
                raise SkillError("crowded", "something stands too close to the slot box for the fingers")
            first = min(space, SPACE)
            homes, clear = list(self._homes(view, (r, b))), lambda points: min(hand._room(p) for p in points) >= first - 1.0
            if nudge and r - NUDGE > HOMES[0]:
                homes = [(r - NUDGE, b)]
            handle = Handle(bar, geo.bar[1], room, geo.box[2], geo.box[2] + geo.proud, 2.0, SHIFTS[min(self.misses, len(SHIFTS) - 1)], dig=self.dig)
            try:
                return *self.plan(handle, homes, clear), bar
            except SkillError:
                if handle.shift <= 0.0:
                    raise
                return *self.plan(replace(handle, shift=0.0), homes, clear), bar                 # at the very end of the reach there is no farther out

        (way, stops, bar), instead, look = grip(side), None, None
        if not (view.bar or self.saw):                                              # both ways are worked out before the hand sets off, so that it does not stand still up there thinking
            try:
                instead, look = grip(other(side)), lambda: self._in_slot(view, side)
            except SkillError:
                pass
        (r, b), ends = polar(bar), lambda gap: abs(gap - geo.bar[0]) < ENDS
        fits = lambda gap: geo.bar[0] if ends(gap) else geo.bar[1] if geo.bar[1] - 3 < gap < geo.bar[1] + 5 else None
        hand.say(f"the box is {r / 10:.0f} cm out, {side_of(b)}: towing it in to {way.to[0] / 10:.0f} cm by the bar, the hand leaning {way.lean:.0f} degrees")
        self.misses += 1
        try:
            width = self.take(way, fits, look) if look else self.take(way, fits)
            if width is None:
                hand.say(f"from above the hand sees the bar in the other slot, {other(side)}")
                way, stops, bar = instead
                width = self.take(way, fits)
        except SkillError as exc:
            if exc.code == "missed":
                self.dig = float(np.clip(self.dig + (DEEPER if self.closed_to < geo.bar[1] - 3 else -DEEPER), -DEEPEST, DEEPEST))
            raise
        self.misses, self.swivels, self.saw = 0, 0, None
        lies = self.kin.jaw_yaw_deg(self.robot._ref()[:5]) + (0.0 if width == geo.bar[0] else 90.0)         # heading of the bar once squeezed; from there on it turns with the hand
        hand.facing = view.yaw_deg + (lies - view.yaw_deg + 90.0) % 180.0 - 90.0
        done = self.tow(way, stops, width)
        hand.facing += done.pop("turned_deg")
        return {"from_mm": np.round(bar, 1).tolist(), "held_by": "ends" if width == geo.bar[0] else "sides", **done}

    def _in_slot(self, view: BoxView, side: str) -> bool:
        """The open hand is above the bar, or above the empty slot: look down with the wrist camera. False if the bar is in the other slot; if it cannot tell, go on."""
        hand, got = self.hand, self.hand._shot()
        if got is None:
            return True
        lab, q = got
        p, r = self.kin.pose(q)
        box, a = np.asarray(view.xy_mm, float), np.radians(view.yaw_deg)
        along, left = np.array([np.cos(a), np.sin(a)]), self.geo.y("left")
        sign = float(np.sign(r[:2, 1] @ along)) or 1.0                         # the eye's box x axis points to the camera end of the hand
        y = hand.eye.full_slot(lab, r, p, [*box, float(self.robot.env.surface.z(*box)) + self.geo.box[2]], np.arctan2(*(sign * along)[::-1]), left * sign)
        if y is None:
            return True
        self.saw = "left" if y * sign * left > 0 else "right"
        return self.saw == side

    def _lies(self, view: BoxView) -> float:
        """How the box is turned against the plane the hand would lean in to take it, degrees."""
        return turned(view.xy_mm, view.yaw_deg) - beside(polar(view.xy_mm)[0], grasp_point(WIDEST))

    def haul(self, view: BoxView) -> dict:
        """Take the box itself, across its middle, and carry it in just above the desk. The closing fingers turn it square: then they hold it by its two ends or by its long sides, whichever is nearer.
        (Turning a box that lies crosswise by pushing moves it 2-5 cm farther out, and from very far out of reach.) The hand is empty and up afterwards; take a new photo next.
        Raises SkillError, with the box let go, if it did not work."""
        hand, geo, box = self.hand, self.geo, np.asarray(view.xy_mm, float)
        (r, b), (long, wide), way = polar(box), geo.box[:2], None
        held = long if abs(self._lies(view)) > np.degrees(np.arctan2(long, wide)) else wide            # on this side of its diagonal it is turned so that it is held by its two ends
        places, enough = iter([(HAUL_TO, b)]), HAUL_NEAR
        if r < HAUL_FROM:                                           # from here it gets all the way to where the bar can be swapped, pointing at the arm or lying crosswise
            places, enough = self._homes(replace(view, yaw_deg=b + (90.0 if held == long else 0.0)), (r, b)), 1.0
        homes, why = list(islice(places, 1)), SkillError("out_of_reach", f"at {r / 10:.0f} cm, {side_of(b)}: the hand cannot take hold of it there, even leaning")
        while homes and way is None:                                # the best place first: working out the others takes a second, and it mostly does
            for hold, farther in AIMS:
                handle = Handle(box, held, (WIDEST - held) / 2, HAUL_LOW, geo.box[2], HAUL_UP, farther, hold, close=True)
                if not self._gets_there(handle):
                    continue
                try:
                    way, stops = self.plan(handle, homes, lambda points: min(hand._room(p) for p in points) >= WIDEST / 2 + REACH, enough)            # room for the fingers on both sides
                    break
                except SkillError as exc:
                    why = exc
            homes = list(places)
        if way is None:
            raise why
        hand.say(f"the box is {r / 10:.0f} cm out, {side_of(b)}: taking the box itself and carrying it in to {way.to[0] / 10:.0f} cm, the hand leaning {way.lean:.0f} degrees")
        width = self.take(way, lambda gap: None if not wide - 5.0 < gap < np.hypot(long, wide) + 2.5 else min(held, long if gap > (long + wide) / 2 else wide))           # on its diagonal it is held as well
        lies = self.kin.jaw_yaw_deg(self.robot._ref()[:5]) + (0.0 if width == long else 90.0)           # the slots run along its long side
        hand.facing = view.yaw_deg + (lies - view.yaw_deg + 90.0) % 180.0 - 90.0
        done = self.tow(way, stops, width, wide)
        hand.facing += done.pop("turned_deg")
        return {"from_mm": np.round(box, 1).tolist(), "held_by": "box", **done}

    def _over(self, hover, low, local, height: float) -> float:
        """How much farther out the point between the fingers is when it passes height on the way down from hover to low than at the bottom, mm."""
        way = np.array([self.kin.point(low + (hover - low) * k, local) for k in np.linspace(0, 1, 25)])
        out, up = np.hypot(way[:, 0] - at(0.0, 0.0)[0], way[:, 1]), way[:, 2] - float(self.robot.env.surface.z(*way[0, :2]))
        return float(np.interp(height, up, out) - out[0])

    def swivel(self, view: BoxView) -> dict:
        """The box lies crosswise: turn it on the spot until the bar roughly points at the arm. The closed fingertips push one end of its near side outwards, low down. The bar stays in its
        slot. The hand is up afterwards; take a new photo next. Raises SkillError if they do not reach that (nothing has moved) or rest on something."""
        robot, geo, hand, turn, local = self.robot, self.geo, self.hand, turned(view.xy_mm, view.yaw_deg), grasp_point(0.0)
        (r, b), side, a = polar(view.xy_mm), 1.0 if turn > 0 else -1.0, np.radians(abs(turn))              # side: which end to push, 1 is the left one. Pushed outwards it comes round to the front
        inside = INSIDE[min(self.swivels, len(INSIDE) - 1)]
        aside = inside - TIPS[0] if side > 0 else inside + TIPS[1]                                       # of the point between the fingers, from the middle of the box
        face = -geo.box[1] / 2 * np.sin(a) + (inside - geo.box[1] / 2 * np.cos(a)) / np.sin(a) * np.cos(a)              # where the near side is there, farther out than the middle of the box
        spot = lambda out: at(r + face - PAD_MM - BEFORE + out, b) + side * aside * np.array([-np.sin(np.radians(b)), np.cos(np.radians(b))])
        left, way = ENOUGH if r > VERY_FAR else LEFT, None
        far = LEVER * (a - np.radians(left))
        for push in (far, 0.7 * far, 0.45 * far):
            for lean in LEANS:
                height, start = TIP_UP + PAD_MM * np.sin(np.radians(lean)), 0.0
                try:
                    hover, down = self.descent(spot(start), height, lean, local, polar(spot(start))[1], 0.0)
                    over = self._over(hover, down[-1], local, geo.box[2] + 1.0)
                    if over > BEFORE - PAST:                        # leaning, the tips come down on an arc, from farther out: they must be in front of the box when they pass its upper edge, not only at the bottom
                        start = BEFORE - PAST - over
                        hover, down = self.descent(spot(start), height, lean, local, polar(spot(start))[1], 0.0)
                    stops = [polar(spot(v)) for v in (start, BEFORE + push, BEFORE + push - 6.0)]
                    out = self.line(down[-1], stops[:2], height, lean, local)
                    back = self.line(out[-1], stops[1:], height, lean, local)                 # away from the box again before going up
                    robot.env.check(densify(np.vstack([hover, *down, *out, *back])), 0.0)
                except (Unreachable, SafetyError):
                    continue
                way = Way(Handle(spot(start), 0.0, 0.0, 0.0, 0.0, 0.0), lean, hover, down, height, stops[1])
                break
            if way is not None:
                break
        if way is None:
            raise SkillError("out_of_reach", f"at {r / 10:.0f} cm, {side_of(b)}: the box lies crosswise and the hand does not reach far enough to turn it")
        if min(hand._room(p) for p in self.points(stops[:2])) < 30.0:
            raise SkillError("crowded", "something stands right beside the slot box")
        hand.say(f"the box lies crosswise {r / 10:.0f} cm out, {side_of(b)}: turning it first, by pushing its {'left' if side > 0 else 'right'} end outwards")
        self.swivels += 1
        self.arm.grip(robot.rig["gripper"]["closed_pct"])
        try:
            self.above(way, local)
        except (SafetyError, Unreachable) as exc:
            raise SkillError("path", f"no feasible path out there: {exc}") from exc
        done, low = robot._lower(way.down, geo.box[2] + geo.proud)
        if low > way.height + 6.0:
            robot._back_up([way.hover] + way.down)
            raise SkillError("blocked", f"the fingers stopped {low:.0f} mm above the desk instead of {way.height:.0f}; they rest on something")
        for part in (out, back):
            self.arm.reach(densify(np.vstack([robot._ref()[None, :5], *part]))[1:], SPEED, FIRM)
        q = robot._ref()[:5]
        p = self.kin.point(q, local)
        robot._glide(robot._up(q, p[:2], local, robot._gap(), way.lean) if way.lean else
                     robot._vertical(q, p[:2], float(p[2] - robot.env.surface.z(p[0], p[1])), robot.travel, local, self.kin.jaw_yaw_deg(q), way.lean), 0.5)
        hand.facing = view.yaw_deg - side * (abs(turn) - left)                                   # it was turned knowingly: the slots keep their names
        return {"turned_from_deg": round(float(turn), 1), "lean_deg": way.lean}


# ---- the post of task 3 ----
POST_ROOM = 9.0                 # mm on each side of the rod, or of the ring on it, while going down
POST_SHIFTS = (0.0, 4.0, -4.0)  # mm farther out: where to take it, changed after a miss
REACH = 17.0                    # mm: how far a finger sticks out beyond its inner face
NEXT = 28.0                     # mm: a ring next to where the post is put must be this far from it, edge to edge, or the fingers have no room and the photo joins them


class PostFetch(Tow):
    """Works with the hand of task 3 (stack.Stacker)."""

    def __init__(self, hand):
        super().__init__(hand.robot, lambda a, b: np.inf, 0.0, hand.high, lambda: hand._things())                    # that hand always travels above everything standing
        self.hand, self.parts = hand, hand.parts
        self.misses = 0

    def _others(self, view) -> list:
        return [(np.asarray(p, float), self.parts.rings[n].outer / 2) for n, p in view.rings.items()] + self.hand._strangers()

    def _reach(self, view) -> float:
        """How far from the middle of the post its base, or a finger around it, sticks out."""
        from .unstack import handle
        return max(self.parts.base / 2, handle(self.parts, self.hand.feel, view.on)[0] / 2 + POST_ROOM + REACH)

    def lane(self, view) -> tuple[list, list]:
        """The way in that the fewest rings block. Returns (it, as (position, radius) of places to leave free; the rings standing on it)."""
        from .rings import PartsView
        hand, start, half, reach, best = self.hand, polar(view.peg), self.parts.base / 2, self._reach(view), None
        for b in np.arange(-SIDEWAYS, SIDEWAYS + 1, 12.0):
            spot = at(200.0, b)
            if hand._in_the_way(PartsView(spot, view.on, {})) or not hand.clear_views([spot]):
                continue
            points = self.points([start, (200.0, b)])
            if any(np.hypot(*(p - q)) <= reach + size + 2.0 for p in points for q, size in hand._strangers()):
                continue
            on = [n for n, p in view.rings.items() if np.hypot(*(p - spot)) < half + self.parts.rings[n].outer / 2 + NEXT or min(np.hypot(*(p - q)) for q in points) <= reach + self.parts.rings[n].outer / 2 + 2.0]
            if best is None or (len(on), abs(b - start[1])) < best[0]:
                best = (len(on), abs(b - start[1])), [(spot, half + 4.0), *((p, max(reach - 26.0, 2.0)) for p in points)], on                   # whoever looks for a free place adds 30 mm of room
        return best[1:] if best else ([], [])

    def _homes(self, view, start, clear):
        """Places to put the post: in front of the arm, where it can be stacked on, seen, and has room around it. First those with a free way in, clear(points) tells; the nearest of
        them all may be right behind a ring (2026-12-31, simulation: the post stopped short of a ring, with a free way 6 degrees beside it)."""
        from .rings import PartsView
        hand, half, good = self.hand, self.parts.base / 2, 0
        for *_, r, b in sorted((not clear(self.points([start, (r, float(b))])), abs(b - np.clip(start[1], -SIDEWAYS, SIDEWAYS)) + 0.5 * k, r, float(b))
                               for k, r in enumerate((200.0, 190.0, 210.0, 178.0)) for b in np.arange(-SIDEWAYS, SIDEWAYS + 1, 6.0)):
            spot = at(r, b)
            if any(np.hypot(*(spot - p)) < half + size + NEXT for p, size in self._others(view)):
                continue
            there = PartsView(spot, view.on, view.rings)
            if "post" in hand._in_the_way(PartsView(spot, view.on, {})) or not hand.clear_views([spot]) or "peg" in hand.out_of_reach(there):
                continue
            yield r, b
            good += 1
            if good == 3:
                return

    def way(self, view) -> tuple:
        from .unstack import LIGHTLY, handle
        width, low = handle(self.parts, self.hand.feel, view.on)
        top = self.parts.level(view.on[-1]) + self.parts.rings[view.on[-1]].height if view.on else self.parts.top
        h, reach = Handle(np.asarray(view.peg, float), width, POST_ROOM, low - 1.0, min(top, low + 14.0), LIGHTLY, POST_SHIFTS[min(self.misses, len(POST_SHIFTS) - 1)]), self._reach(view)
        others = self._others(view)
        clear = lambda points: all(np.hypot(*(p - q)) > reach + size + 2.0 for p in points for q, size in others)
        return self.plan(h, self._homes(view, polar(view.peg), clear), clear)

    def bring(self, view) -> dict:
        """Tow the post in. The hand is empty and up afterwards. Raises SkillError, with the post let go, if it did not work."""
        way, stops = self.way(view)
        h, (r, b) = way.handle, polar(view.peg)
        self.hand.say(f"the post is {r / 10:.0f} cm out, {side_of(b)}: towing it to {way.to[0] / 10:.0f} cm, the hand leaning {way.lean:.0f} degrees")
        self.misses += 1
        width = self.take(way, lambda gap: h.width if h.width - (10 if h.width > 33 else 5) < gap < h.width + 7 else None)            # readings are low when wide open
        self.misses = 0
        done = self.tow(way, stops, width)
        done.pop("turned_deg")
        return {"what": "post", **done}
