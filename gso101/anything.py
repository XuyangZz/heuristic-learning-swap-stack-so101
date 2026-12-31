"""Any object: pick it up and put it where asked. No need to know beforehand what it is, how big or how tall.

The overhead photo is split into separate objects (things.split). The hand hovers over the one wanted, looks at it once
with the wrist camera from another angle to measure how tall it is and what it covers,
then picks the narrowest direction the fingers can reach into. The motions are shared with the ring task: smooth, and
backing off on contact on the way down (stack.Stacker).
"""
from __future__ import annotations

import cv2
import numpy as np

from .kinematics import FIXED_FACE_X, PAN_AXIS_X, TIP_Z, Unreachable, grasp_point
from .safety import SafetyError, densify
from .skills import SkillError
from .stack import ASIDE, FINGER, Stacker
from .things import Thing, centre_of, measure, split
from .vision import Scene

WIDEST = 60.0           # wider than this many mm even at its narrowest, the gripper cannot straddle it (80 mm fully open, 10 spare each side)
SIDE = 10.0             # how far each finger stays from the object on the way down, mm. Photo and hand are not exactly aligned, so leave room
TIGHT = 6.0             # when things are crowded, leave at least this much on each side
PAD = 16.0              # the fingertips are flat for this many mm up, and can hold things there
LOWEST = 3.2            # the closest the fingertips come to the table, mm
NOTHING = 4.5           # fingers that close to less than this many mm apart have caught nothing
SLACK = 8.0             # grips less than this many mm wider than the narrowest one are all fine; among them prefer finger room and little wrist turn
ROLL = (-91.0, 91.0)    # range of wrist rotation (degrees)
APART = 6.0             # after putting down, keep at least this many mm edge to edge from other objects
LAND = 1.0              # after touching what is underneath, let go this high above it
SWING = 200.0           # when swinging about the base, pull in to this many mm from the axis; the hand can be higher there and clears other things
MOVED = 10.0            # another object that moved more than this many mm counts as bumped


def across(polygon, yaw: float) -> tuple[float, float]:
    """The two ends of a polygon along direction yaw (degrees)."""
    t = np.radians(yaw)
    s = np.asarray(polygon, float) @ [np.cos(t), np.sin(t)]
    return float(s.min()), float(s.max())


def gap_between(a, b) -> float:
    """Edge-to-edge distance of two convex polygons in mm, negative when they overlap."""
    a, b = (np.asarray(p, np.float32).reshape(-1, 1, 2) for p in (a, b))
    deep = max(cv2.pointPolygonTest(q, (float(x), float(y)), True) for p, q in ((a, b), (b, a)) for x, y in p[:, 0])
    if deep > 0 or cv2.intersectConvexConvex(a, b)[0] > 0.5:
        return -max(float(deep), 0.5)
    return -float(max(cv2.pointPolygonTest(q, (float(x), float(y)), True) for p, q in ((a, b), (b, a)) for x, y in _dense(p[:, 0])))


def _dense(p, step: float = 3.0) -> np.ndarray:
    """Points every few millimetres along the edges of a polygon."""
    out = []
    for a, b in zip(p, np.roll(p, -1, 0)):
        n = max(1, int(np.hypot(*(b - a)) // step))
        out.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.vstack(out)


class Mover(Stacker):
    def __init__(self, robot, task, say=lambda *_: None):
        super().__init__(robot, task, say)
        self.things: list[Thing] = []               # what the last photo showed
        self.label = ""                             # the name of the thing in the hand, or about to be picked up

    # ---- the few places where the ring code depends on its parts, replaced by versions that need none ----
    def _name(self) -> str:
        return self.label or "the object"

    def _hangs(self, on=None) -> bool:
        return False

    def _still_held(self):
        if self.robot._gap() < max(NOTHING, self.robot.holding["width_mm"] - 5):
            self.robot.holding, self.robot.travel = None, self.high
            raise SkillError("dropped", f"{self._name()} fell out of the gripper")

    # ---- moving ----
    def _highest(self, xy, want: float, local, turn: float, seed=None, least: float = 30.0):
        """The highest the point `local` of the hand can be above xy (at most want). Far out the hand cannot be raised much. Returns (height, posture)."""
        failed = None
        for h in np.arange(want, least - 0.1, -3.0):
            try:
                return float(h), self._reach(xy, h, local, seed=seed, turn=turn)
            except Unreachable as exc:
                failed = exc
        raise failed or Unreachable("cannot lift that high")

    def _over_to(self, xy, want: float, local, turn: float) -> float:
        """Bring the point `local` of the hand above xy: rise straight up and pull in, swing about the base, then reach out. Everywhere as high as possible but not above want. Returns the final height."""
        robot, q, path = self.robot, self.robot._ref()[:5], []
        if robot.at_rest():
            q = robot.ready_pose()
            path.append(q)
        desk = robot.env.surface

        def polar(p):
            return np.array([np.degrees(np.arctan2(p[1], p[0] - PAN_AXIS_X)), np.hypot(p[0] - PAN_AXIS_X, p[1])])

        p = self.kin.point(q, local)
        (b0, r0), (b1, r1), high = polar(p), polar(xy), float(p[2] - desk.z(p[0], p[1]))
        t0 = float((self.kin.jaw_yaw_deg(q) - b0 + 90) % 180 - 90)
        if abs(turn - t0) > 90 and abs(turn - t0 - 180 * np.sign(turn - t0)) <= abs(ROLL[0]):          # swapping the two fingers is the same direction, but not while holding something
            t0 = t0 if robot.holding else t0
        there = lambda b, r: np.array([PAN_AXIS_X + r * np.cos(np.radians(b)), r * np.sin(np.radians(b))])
        if high < want - 4:                                         # rise straight up first; if it will not go higher, never mind
            try:
                for h in np.arange(high + 4, want + 0.1, 4.0):
                    q = self._reach(p[:2], h, local, seed=q, turn=t0)
                    path.append(q)
            except Unreachable:
                pass
        round_ = min(max(min(r0, r1, SWING), 150.0), max(r0, r1))
        here = np.array([b0, r0, t0])
        for stop in ([b0, min(r0, round_), t0], [b1, round_, turn], [b1, r1, turn]):
            step = np.array(stop, float) - here
            for s in np.linspace(0, 1, max(1, int(np.ceil(np.max(np.abs(step) / [5.0, 12.0, 10.0])))) + 1)[1:]:
                b, r, t = here + s * step
                high, q = self._highest(there(b, r), want, local, t, q)
                path.append(q)
            here = np.array(stop, float)
        self._travel(path)
        self.reached = high
        return high

    def aside(self, other_side: bool = False, spots=None):
        """Raise the hand and pull it in before moving aside: far out it cannot reach travel height, and swinging straight round would sweep things."""
        robot = self.robot
        if not robot.at_rest():
            local = self.held if robot.holding else grasp_point(30)
            q = robot._ref()[:5]
            p = self.kin.point(q, local)
            if np.hypot(p[0] - PAN_AXIS_X, p[1]) > SWING + 5 or p[2] - robot.env.surface.z(p[0], p[1]) < robot.travel - 6:
                out, _ = self._out(p)
                t = float((self.kin.jaw_yaw_deg(q) - np.degrees(np.arctan2(out[1], out[0])) + 90) % 180 - 90)
                self._over_to(np.array([PAN_AXIS_X, 0]) + out * min(SWING, max(150.0, float(np.hypot(p[0] - PAN_AXIS_X, p[1])))), robot.travel, local, t)
        return super().aside(other_side, spots)

    # ---- photos ----
    def survey(self, both: bool = True):
        """Move the arm aside to each side and take a photo, fill what the arm hides from the other one, and return (photo without the arm, the separate objects). both=False takes only the side the arm is on now."""
        now, shots = -float(self.robot._ref()[0]), []
        sides = sorted(ASIDE[:2], key=lambda s: abs(s[0] - now))
        for s in sides if both else sides[:1]:
            shots.append(self.snap(self.aside(spots=[s])))
        image, seen = shots[0].image.copy(), shots[0].visible.copy()
        for more in shots[1:]:
            fill = (seen == 0) & (more.visible > 0)
            image[fill], seen[fill] = more.image[fill], 1
        scene = Scene(image, self.robot.cam, self.robot.rig, shadow=False)
        scene.visible = scene.visible & seen
        self.things, self.fresh = split(scene), True
        return scene, self.things

    def _look_down(self, thing: Thing) -> bool:
        """With the hand hovering over thing, look with the wrist camera to measure how tall it is and where it really is. True if it saw clearly."""
        if self.down is None:
            return False
        self.arm.idle(0.15)
        image = self._eye("wrist", self.arm.now())
        if image is None:
            return False
        at, turned = self.kin.pose(self._q())
        x, y = thing.xy
        return measure(thing, self.down, image, (at, turned), float(self.robot.env.surface.z(x, y)), self.wrist.fingers) >= 0.62

    # ---- how to grip ----
    def grips(self, thing: Thing, others=()) -> list[tuple]:
        """The possible grips, best first: (wrist rotation in degrees, width where gripped mm, room left on each side, where). others are the areas other objects cover (polygons)."""
        foot, out = thing.foot(), []
        middle, (away, left) = centre_of(foot), self._out(centre_of(foot))
        bearing = float(np.degrees(np.arctan2(away[1], away[0])))
        widths = {yaw: np.subtract(*across(foot, yaw)[::-1]) for yaw in np.arange(0.0, 180.0, 5.0)}
        least = min(widths.values())
        dips = {yaw for yaw in widths if widths[yaw] <= min(widths[(yaw + d) % 180.0] for d in (-10.0, -5.0, 5.0, 10.0)) + 0.3}         # the width has a local minimum here: the two fingers face two flat sides
        if least > WIDEST:
            raise SkillError("too_wide", f"even at its narrowest {self._name()} is {least:.0f} mm wide, more than the gripper can open")
        for yaw, wide in widths.items():
            if wide > WIDEST or wide > least + SLACK and yaw not in dips:           # grip a wider side only when neighbours block the narrow directions
                continue
            t = np.radians(yaw)
            along, aside = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
            low, high = across(foot, yaw)
            spot = along * (low + high) / 2 + aside * (middle @ aside)          # centred along the closing direction, and on the centre of mass in the other
            turn = next((k for k in sorted(((yaw - bearing + a) for a in (-360, -180, 0, 180)), key=abs) if ROLL[0] <= k <= ROLL[1]), None)
            if turn is None:
                continue
            for side in (SIDE, TIGHT):
                fingers = [np.array([spot + along * (s * (wide / 2 + d)) + aside * (e * FINGER[1]) for d, e in ((side - 2, -1), (side + FINGER[0], -1), (side + FINGER[0], 1), (side - 2, 1))]) for s in (-1, 1)]
                room = min([gap_between(f, o) for f in fingers for o in others] + [20.0])
                if room > 0.5:
                    out.append((min(room, 8.0) - 0.05 * abs(turn) - 0.6 * min(wide - least, 25.0) - (3.0 if side < SIDE else 0.0), float(turn), float(wide), side, spot))
                    break
        return [g[1:] for g in sorted(out, key=lambda g: -g[0])]

    def _tip(self, *_):                             # used by the ring task; not looked at here
        return None

    def reach_tip(self, height: float) -> float:
        """How far above the table the fingertips go for something this tall: the flat part of the pads faces its middle; for a low object, down to the table."""
        return float(np.clip(height / 2 - PAD / 2, LOWEST, 30.0))

    # ---- picking up ----
    def take(self, thing: Thing, label: str = "", others=None) -> dict:
        """Pick it up and lift to travel height. Raises SkillError if it misses or drops; the hand is then empty and up high."""
        robot, self.label = self.robot, label
        rest = [t for t in self.things if t is not thing] if others is None else others
        feet = [t.foot() for t in rest]
        x, y = thing.xy
        if not robot.env.allows_target(x, y):
            raise SkillError("out_of_reach", f"{self._name()} is at ({x:.0f}, {y:.0f}) mm, out of the arm's reach")
        robot.holding, robot.travel, self.held = None, self.high, None
        view = grasp_point(40.0)
        self.arm.grip(robot.gripper.pct(60.0))
        self._over_to((x, y), self.high, view, 0.0)
        clear = self._look_down(thing)
        self.log.append({"sure": round(thing.sure, 2), "height": thing.height, "xy": np.round(thing.xy, 1).tolist(), "wide": np.round(cv2.minAreaRect(thing.foot().astype(np.float32))[1], 1).tolist()})
        self.say(f"  {self._name()}: {'measured' if clear else 'not seen clearly, assuming'} height {thing.height:.0f} mm")
        failed, tried = None, 0
        for turn, wide, side, spot in self.grips(thing, feet):
            if tried == 2:
                break
            try:
                how = self._approach(thing, turn, wide, side, spot)
            except (Unreachable, SafetyError) as exc:
                failed = failed or SkillError("path", f"no posture reaches above {self._name()}: {exc}")
                continue
            tried += 1
            if how is None:
                return {"height_mm": thing.height, "width_mm": round(robot.holding["width_mm"], 1), "turn_deg": turn, "tries": tried}
            failed = SkillError("missed", how)
            self.say(f"  {how}")
        raise failed or SkillError("crowded", f"no room for the fingers next to {self._name()}; please move it a little away from other things")

    def _approach(self, thing: Thing, turn: float, wide: float, side: float, spot) -> str | None:
        """Go down and grip one way. Returns None if it is held and lifted, otherwise what went wrong; the hand is then back up high and open."""
        robot, tip = self.robot, self.reach_tip(thing.height)
        local = grasp_point(wide, side)
        high, hover = self._highest(spot, self.high, local, turn)
        down = self._line(hover, spot, high, tip, local, turn)
        robot.env.check(densify(np.vstack([hover, *down])), wide + 2 * side)
        self.arm.grip(robot.gripper.pct(wide + 2 * side))
        self._over_to(spot, high, local, turn)
        self._home_in(spot, high, local, 0.0, turn)
        down = self._line(robot._ref()[:5], spot + self._short(spot, local), high, tip, local, turn)
        self._glide(down, 0.8, mind=(thing.height,))
        height = robot.env.heights(self._q(), wide)[1]
        if height > tip + 5:
            self._back_up(spot, height, local, turn)
            return f"the fingers touched something {height:.0f} mm above the table on the way down"
        self.arm.grip(0.0, 0.5)
        gap = robot._gap()
        if gap < NOTHING:
            self.arm.grip(robot.gripper.pct(wide + 2 * side), 0.5)
            self._back_up(spot, height, local, turn)
            return f"the fingers closed to only {gap:.0f} mm apart, {self._name()} was not caught"
        self.arm.comply()
        self.turn, self.held = turn, np.array([FIXED_FACE_X + gap / 2, 0.0, TIP_Z - height])
        robot.holding = {"name": "thing", "width_mm": gap, "tip_mm": height, "side_mm": side, "off_mm": [0.0, 0.0]}
        robot.travel = self.high - height                           # from now on this is the height at which the bottom of the object travels
        self._glide(self._straight(self._bottom()[:2], 12.0), 0.5)
        self._still_held()
        self._lift()
        self._still_held()
        return None

    def _lift(self):
        """Lift the object straight up as high as it can go here."""
        x, y, z = self._bottom()
        high, _ = self._highest((x, y), self.robot.travel, self.held, self.turn, self.robot._ref()[:5], least=min(z, self.robot.travel - 3))
        if high > z + 3:
            self._glide(self._straight((x, y), high), 0.8)

    def _back_up(self, spot, height, local, turn):
        self.arm.comply()
        high, _ = self._highest(spot, self.high, local, turn)
        self._glide(self._line(self.robot._ref()[:5], spot, height, high, local, turn), 0.6)

    # ---- putting down ----
    def put(self, xy, how: str = "table") -> dict:
        """Put the held object at xy. how: table puts it on the table; into and onto put it into or onto another object: keep lowering and let go on contact. Returns the height above the table where it was let go."""
        robot, xy = self.robot, np.asarray(xy, float)
        high = self._over_to(xy, robot.travel, self.held, self.turn)
        self._still_held()
        self._settle_on(self._reach(xy, high, self.held), self.held)
        way = self._glide(self._straight(xy, 9.0 if how == "table" else 2.0), 0.6)
        level = float(self._bottom()[2])
        if way.status == "contact" and self.stops:
            met = float(self.stops[-1]["at_mm"][-1])                 # how high above the table its bottom was at contact
            if how == "table" and met > 16.0:
                self._lift()
                raise SkillError("blocked", f"putting {self._name()} on the table, it touched something {met:.0f} mm above the table")
            self._glide(self._straight(xy, max(met, 0.0) + LAND), 0.4)
            level = met
        elif how == "table":
            self._run(densify(np.vstack([robot._ref()[:5], *self._straight(xy, 0.0)])), 0.35, landing=True)
            level = float(self._bottom()[2])
        self._release()
        return {"at_mm": round(level, 1)}

    def _release(self):
        """Let go, move the fixed finger away a little too, and rise straight up as high as possible here."""
        robot, side = self.robot, self.feel["side_mm"]
        x, y, z = self._bottom()
        self._open()
        robot.travel, tip = self.high, robot.holding["tip_mm"]
        high, _ = self._highest((x, y), robot.travel - tip, self.held + [side, 0, 0], self.turn, robot._ref()[:5])
        path = self._apart(x, y, np.linspace(z, high, 10), side)
        robot.holding = None
        self._glide(path, 0.8)

    def _open(self):
        self.arm.comply()
        self.arm.grip(self.robot.gripper.pct(self.robot.holding["width_mm"] + 2 * self.feel["side_mm"]), 0.4)

    def give_up(self) -> None:
        """Still holding something with nowhere to put it: set it down gently where it is."""
        if self.robot.holding:
            self.put(self._bottom()[:2], "onto")

    # ---- where to put it ----
    def free_spot(self, foot, xy, others, near: float = 14.0) -> np.ndarray | None:
        """Would the object (bottom shape foot) placed at xy touch other things? If so shift it by up to near mm; None if that is not enough or it is out of reach."""
        shape, xy = np.asarray(foot, float) - centre_of(foot), np.asarray(xy, float)
        steps = [np.zeros(2)] + [r * np.array([np.cos(a), np.sin(a)]) for r in np.arange(3.0, near + 0.1, 3.0) for a in np.arange(0, 2 * np.pi, np.pi / 8)]
        for d in steps:
            spot = xy + d
            if self.robot.env.allows_target(*spot) and min([gap_between(shape + spot, o) for o in others] + [99.0]) >= APART:
                return spot
        return None
