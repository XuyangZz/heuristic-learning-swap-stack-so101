"""The motions for swapping slots: pull the white bar out of the slot it stands in and put it into the other one.

The box only stands on the table and slides at a touch, so "how hard the wall pushes back" cannot tell where it is. Its
sliding is used instead:
holding the bar, push to one side further than the clearance. The slot wall is then certainly against the bar, and the
middle of the slot is exactly one clearance from the bar. Shift one slot spacing from there to be above the mouth of the
other slot.

The clearance is only 1 mm per side, so before inserting, stop above the mouth and look down with the wrist camera: the
bottom edge of the bar and the mouth of the slot are in one picture, so the difference is measured directly.
Once aligned, drop gently and push a little inward, and only if the hand sinks carry on to the bottom. If it does not
sink, one end is resting on the mouth; the bar is still held, so lift, look again and retry.
The hand does not let go until the bar is confirmed to be fully in: otherwise it goes back into the original slot,
realigns and tries again. After several failed rounds it stays in the original slot; if it cannot even be put back, the
arm stops while holding it and waits for a person.

Near the box the elbow never moves; it moves only in the air above the box. Once the real arm's elbow has rested it takes
a lot of force to break loose, and when it does the hand jumps a few mm, the box shakes with it, and a bar that has just
entered the slot gets pulled out (measured from real-arm logs on 2026-12-26). The price of not using the elbow is that
the hand tilts a few degrees front to back, which does not matter.

Positions on the table are robot coordinates. Height is given two ways: "fingertips above the table", and "bottom edge of
the bar above the top of the box", where negative means inside the slot.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from .checks import base_shift
from .config import wrist_mount
from .drag import BoxTrack
from .kinematics import PAN_AXIS_X, Unreachable, grasp_point
from .safety import SafetyError, densify
from .skills import NOOK, READY_DEG, Robot, SkillError
from .slot_eye import SURE, SlotEye
from .slots import SIDE_NAMES, BoxView, Slots, look_at_box, turned
from .wrist import WristCam

MAX_TILT = 3.0          # the gripper may tilt at most this many degrees; more, and the bar cannot enter the slot
ROUNDS = 2              # rounds to try at most; each starts by going back to the original slot and realigning
ASIDE_DEG = 60.0        # the arm turns this way (left) for photos. The camera stand is on the left, and turning left is farthest from the box
NEAR_DEG = 2.5          # on long moves, joints within this many degrees count as arrived. Waiting for every joint to settle can take a second or two (task 3 moves the same way, fine on the real arm)
FEET_HIDDEN = (-17.0, 12.0)     # with the arm pointing this way (degrees, left positive) both feet of the base are hidden, so lifting cannot be seen
START_SWEEP = (226.0, 24.0)     # where the fingers sweep low when lifting from rest: this far straight ahead and this far to each side (mm), 14 mm margin included
# inserting: aim, drop gently onto the slot mouth, push a little inward, and go to the bottom only once the hand has sunk
OUT = 0.5               # aim this many mm further out (away from the base) than the slot centre when dropping; the hand still moves inward as it drops
SLIDE = 4.0             # after dropping onto the mouth, push this far inward (mm). If the far end rests on the mouth, the push gets it in; if already in, the box moves along
PRESS = 3.5             # while pushing, press the hand down this far (mm) below the slot mouth
SUNK = 2.4              # both ends are in only if the hand ends this far (mm) below the mouth. In doubt say not in: looking again is cheap, a bar wrongly taken as in gets twisted in the fingers
NEARLY, LIGHTLY = 0.8, 1.0      # deeper than the first (mm) it only needs one more push, going the second (mm) deeper. Of 317 pushes in simulation all beyond 2.0 mm were in and none below 1.6
TOUCH = 1.0             # while inserting, the hand suddenly lagging the command this much more (mm) means it hit the bottom: stop at once
WIDER = 12.0            # after pressing on the bar the fingers open wider next time, up to this many mm beside it
BUMP = 1.2              # while reaching to grip, a sudden extra lag this large (mm) means it presses on something: stop. The base lifts at about 2.7 N, and once lifted a contact cannot be seen
SPOTS = (0.0, 0.0, 1.0, -1.0)   # offset across the slot on each insertion (mm). Look again first each time; if two tries fail the measurement may be biased, so try a little to each side
BLIND = (0.0, 1.2, -1.2, 0.0)   # the same when the wrist camera does not show the slot: go by where the hand felt it, then a little to each side, and last where the photo puts it
ALONG = (0.0, 4.0, -3.0)        # one end was in and no camera shows the slot: along it, this far (mm) further out than the photo says on the next try, the one after that, and the last
STAYED = (10.0, 6.0)    # a new photo shows the box within this far (mm, degrees) of where the hand left it: it has not moved, that is how far off the photo is. Carried off by the bar it would be farther
ABOVE = 5.0             # move sideways with the bottom of the bar this far (mm) above the top of the box
HOVER = 3.0             # stop this high (mm) above the slot mouth to look down
CROSS = 0.2             # the arc dropping into the mouth is exactly on target this far (mm) below the mouth plane
PUSH = 6.0              # when stopping precisely, nudge by at most this many degrees
CARRY = 15.0            # when moving aside for a photo while holding the bar, lift this many mm higher than usual
SIDESTEP = 4.0          # a finger landed on the bar and the wrist camera is no help: try this far (mm) to one side of where the photo puts it, then to the other
BESIDE = 1.5            # before closing the hand may be this far (mm) off across the bar by the joint readings; if more, nudge it over first
SPARE = (3.0, 2.0)      # gripping this far (mm along the bar, degrees) off does not matter
SIGHT = (14.0, 8.0)     # looking down before gripping: photo and wrist camera may disagree by at most this much (mm, degrees); beyond it an edge was confused
# when pulling the bar out
SNUG = 3.0              # when pushing the box, go this far (mm) past first contact so the wall lies completely flat against the bar
KEEP_ON = 1.0           # keep pushing sideways this far (mm) while pulling up. More, and a light box on a sticky mat tips over


@dataclass
class Seat:
    """Where a slot is, and what the hand looks like with the bar fully in it."""
    xy: np.ndarray          # centre of the slot on the table, i.e. where the middle of the bar's bottom edge is when fully in
    yaw_deg: float          # closing direction of the gripper, i.e. perpendicular to the slot
    height: float           # height of the fingertips above the table when fully in
    lean_deg: float         # the hand's natural tilt with the bar lying flat on the slot floor. Holding the hand level would tilt the bar
    left: np.ndarray        # rough direction from the right slot to the left slot, from the photo

    @property
    def across(self):
        """Unit vector perpendicular to the slot, pointing from the right slot to the left one.

        The closing direction turned 180 degrees is the same, so the sign comes from the direction in the photo. The box may be turned a lot and cannot simply be assumed to face "left".
        """
        a = np.radians(self.yaw_deg)
        v = np.array([np.cos(a), np.sin(a)])
        return v if v @ self.left > 0 else -v

    @property
    def along(self):
        """Along the slot, towards the far end."""
        v = self.across
        return np.array([v[1], -v[0]])


class Swapper:
    def __init__(self, robot: Robot, task: dict, say=lambda *_: None):
        self.robot, self.arm, self.kin = robot, robot.arm, robot.kin
        self.task, self.feel, self.geo, self.say = task, task["feel"], Slots.from_task(task), say
        self.local = grasp_point(self.geo.bar[1])                                 # where the middle of the bar is on the hand, once gripped
        self.open_to(self.feel["side_mm"])
        self.travel = robot.travel = max(robot.rig["workspace"]["travel_mm"], self.geo.box[2] + self.geo.proud + 20)      # sideways moves must pass above the bar. Computed from config: if task 3 used this robot it raised travel, and task 2 could not reach that far
        self.tries = 0          # how many times the last insertion was retried
        self.stuck = False      # whether the last smooth move could not finish even with full force
        self.sunk: list[float] = []             # after each drop and push, how far below the mouth the hand was (mm); logged, to check SUNK on the real arm
        self.rock: list[float | None] = []      # each time it seemed fully in, how many pixels the base had lifted in the overhead picture: 0 none, None cannot tell. Logged too
        self.seen: list[list[float]] = []       # how far from the slot centre the bar was on each look down (mm): (outwards along the slot, leftwards); logged too
        self.seats: dict[str, Seat] = {}        # where the two slots are now
        view = robot.rig["cameras"]["wrist"].get("hand_eye")
        self.lens = np.array(wrist_mount(robot.rig)["at_mm"], float)         # centre of the wrist camera on the hand, to keep it off the base
        desk = getattr(robot.table, "wrist", None)                          # looking at things on the table has its own calibration (measured by tools/check_wrist.py); without it use the same one
        self.eye = SlotEye(WristCam(view), self.geo, WristCam({**view, **desk}) if desk else None) if view else None        # wrist camera. Without a calibration it is not used; only dead reckoning and the overhead photo are relied on
        self.bar = self.mark = None             # (rotation, translation) of the bar in camera coordinates and the middle of its bottom edge, seen right after gripping. Without them the wrist camera is no use
        self.foot = self.local                  # middle of the bar's bottom edge on the hand, computed when gripping
        self.away = ASIDE_DEG                   # which way the arm moves aside for photos; negative is to the right
        self.box: BoxView | None = None         # the box in the photo the last swap started from
        self.ahead = False                      # the last photo was taken with the hand up straight ahead: a bit of the arm shows beside the area counted as hidden
        self.guided = self.askew = False        # the last grip went by the wrist camera; that led a finger onto the bar, so from now on only the photo counts
        self.sighted: list[float] | None = None         # how far off the photo was as seen by the wrist camera before gripping: mm forward, mm left, degrees; logged too
        self.photo_off: tuple | None = None     # the same as felt by the hand after pulling the bar out, once a photo was taken since
        self.left_at = None                     # where it last let go: (middle of the bar, closing direction)
        self.facing: float | None = None        # heading of the box when last seen or dragged, so the slots keep their names, see slots.look_at_box

    # ---- helpers ----
    def open_to(self, side_mm: float) -> None:
        """How far each finger stays from the bar while going down. More room forgives a photo that is a few mm off, but the closing finger then pushes the box farther."""
        self.side_mm = float(side_mm)
        self.wide = grasp_point(self.geo.bar[1], self.side_mm)              # while the fingers are still open, straddling the bar

    def _q(self):
        return np.array(self.arm.state()["measured"][:5], float)

    def _calm(self):
        """Settled reading: the average of the last 0.2 s, so that a one-step encoder flicker does not matter."""
        way = self.arm.trail(self.arm.now() - 0.2)
        return way[:, 1:].mean(axis=0) if len(way) else self._q()

    def _here(self):
        """Motions with a still elbow start from here: the elbow is taken wherever it really stopped and is not pushed for a small difference. The other joints follow the command."""
        q = self.robot._ref()[:5].copy()
        q[2] = self._calm()[2]
        return q

    def _tip(self, q=None):
        return self.robot.env.heights(self._q() if q is None else q, self.geo.bar[1])[1]

    def _solve(self, xy, height, yaw, seed, local=None, lean=0.0):
        return self.robot._solve(xy, height, self.local if local is None else local, yaw, seed_deg=seed, near=True, max_tilt_deg=MAX_TILT, lean_deg=lean)

    def _line(self, q, xy, h_from, h_to, yaw, local=None, lean=0.0):
        path = []
        for h in np.linspace(h_from, h_to, max(2, int(np.ceil(abs(h_to - h_from) / 4)) + 1))[1:]:
            q = self._solve(xy, h, yaw, q, local, lean)
            path.append(q)
        return path

    def _lean(self, q) -> float:
        """How many degrees the hand leans outwards; the same meaning as lean_deg of Kinematics.solve."""
        up, out = self.kin.pose(q)[1][:, 2], self.kin.point(q, self.local)[:2] - [PAN_AXIS_X, 0]
        return -float(np.degrees(np.arcsin(up[:2] @ out / np.hypot(*out))))

    def _open(self):
        self.arm.grip(self.robot.gripper.pct(self.geo.bar[1] + 2 * self.side_mm), 0.4)

    # ---- photos ----
    def _find_box(self, scene) -> BoxView | None:
        view = look_at_box(scene, self.task, self.facing)
        if view is not None:
            self.facing = view.yaw_deg
        return view

    def forget(self) -> None:
        """A new run. Someone may have turned the box since: its slots are named afresh."""
        self.facing = None
        self.open_to(self.feel["side_mm"])

    def shadow(self, away: float | None = None):
        """The table hidden by the arm when moved aside: the two patches measured from real photos (base, arm). Without measurements the straight-ahead shadow is rotated about the axis, which is much bigger."""
        real, away = self.robot.rig.get("aside_shadow_mm"), self.away if away is None else away
        if real:                                                    # the two patches join into one polygon outside the picture (x = -40)
            parts = [real["left"], real["base"]] if away > 0 else [real["base"], real["right"]]
            return np.vstack([[[-40.0, p[0][1]], *p, [-40.0, p[-1][1]]] for p in parts]).tolist()
        a = np.radians(away)
        turn = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        arm = (np.array(self.robot.rig["arm_shadow_mm"], float) - [PAN_AXIS_X, 0]) @ turn + [PAN_AXIS_X, 0]
        base = np.array([[0, -75], [110, -75], [110, 75], [0, 75]], float)
        return cv2.convexHull(np.vstack([arm, base]).astype(np.float32)).reshape(-1, 2).tolist()

    def aside(self):
        """Turn the arm aside. From rest, first rise properly straight ahead and then turn, or the fingers would sweep across the top of the box before reaching height."""
        if self.robot.holding:
            raise SkillError("holding", "still holding something, cannot move aside for a photo")
        self._turn_away()

    def _turn_away(self):
        robot, b = self.robot, np.radians(self.away)
        r, local = robot.rig["arm"]["ready_radius_mm"], grasp_point(30)
        if robot.at_rest():
            robot._go(robot.ready_pose(local), tol=READY_DEG)
        pose = robot._solve((PAN_AXIS_X + r * np.cos(b), r * np.sin(b)), robot.travel, local, self.away, seed_deg=(-self.away, -30, 60, 60, 0))
        if np.abs(robot._ref()[:5] - pose).max() > 1.0:
            robot._go(self._approach(pose, local), tol=READY_DEG)

    def look(self, home: bool = False):
        """Take a photo that shows the box; returns (photo, what was seen).

        Folded, or in the ready pose on the way there, the arm hides only what is right in front of it. So the photo is taken from there, and
        the arm turns aside for another one only if this one does not show the box or which slot the bar is in: in ten scored
        runs on the real arm the second photo never changed anything (at most 1.4 mm and 2.5 degrees), it only cost two swings to the left.
        home says nothing is left to do but this check: fold the arm straight away and look from there.
        While still at rest, first make sure that raising the hand will not hit the slot box, and do not move if it would.
        """
        robot, start = self.robot, self.robot.at_rest()
        known = None if start else self.whereabouts()
        if known is not None and not robot.holding and self.seen_past_arm(known) and self._way_home_clear(known):
            robot.fold(self._things(known)) if home else robot.ready()
        elif not start:
            known = None                                            # from here it may be hidden: aside straight away
        self.ahead = known is not None and not robot.at_rest()
        if start or known is not None:
            scene = robot.snap(robot.rig["arm_shadow_mm"])
            view = self._find_box(scene)
            if start:
                self._noticed(scene, view)
                if view is None or self._in_the_way(view):
                    scene.notes.append("the arm has not moved. Please move the slot box a little away from the folded gripper, to the left or to the right")
                    return scene, None
            if view is not None and view.bar:
                return scene, view
        self.ahead = False
        self.aside()
        scene = robot.snap(self.shadow())
        return scene, self._find_box(scene)

    def whereabouts(self) -> BoxView | None:
        """Where the box was last known to be: by the hand's own reckoning after a swap, else in the photo before it."""
        if self.box is None or len(self.seats) < 2:
            return self.box
        left, right = self.seats["left"], self.seats["right"]
        return replace(self.box, xy_mm=(left.xy + right.xy) / 2, yaw_deg=float(np.degrees(np.arctan2(left.along[1], left.along[0]))))

    def _corners(self, view: BoxView) -> np.ndarray:
        a, (l, w, _) = np.radians(view.yaw_deg), self.geo.box
        turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        return np.array([[x, y] for x in (-l / 2, l / 2) for y in (-w / 2, w / 2)]) @ turn.T + np.asarray(view.xy_mm, float)

    def seen_past_arm(self, view: BoxView, margin: float = 5.0) -> bool:
        """Whether a box standing there is in full view of the overhead camera with the arm folded or in the ready pose, and out of the way of the fingers when it folds or rises."""
        hidden = np.array(self.robot.rig["arm_shadow_mm"], np.float32)
        return not self._in_the_way(view) and all(cv2.pointPolygonTest(hidden, (float(x), float(y)), True) < -margin for x, y in self._corners(view))

    def _way_home_clear(self, view: BoxView) -> bool:
        """Whether the arm may go from above the box to the ready pose. The unattended version checks other things on the table."""
        return True

    def _things(self, view: BoxView | None) -> list:
        """What stands on the table, for Robot.unfold: (x, y, radius, height). 5 mm added all round: the box is light and the photo may be that far off against the hand."""
        return [] if view is None else [(*view.xy_mm, float(np.hypot(*self.geo.box[:2])) / 2 + 5, self.geo.box[2] + self.geo.proud + 5)]

    def _approach(self, q_to, local) -> list:
        """The way to a point above q_to at travel height. From rest straight there, rising and turning at once, if that keeps clear of the box."""
        straight = self.robot.unfold(q_to, self._things(self.box)) if self.robot.at_rest() and self.box is not None else None
        return straight or self.robot._hover_path(q_to, local)

    def _noticed(self, scene, view: BoxView | None) -> None:
        """A picture taken while the arm is still folded and hides nothing. The unattended version uses it to note where other things are."""

    def _in_the_way(self, view: BoxView) -> bool:
        """Lifting from rest, the fingers sweep low across the area straight ahead. A box touching that patch is in the way."""
        a, (l, w, _), (far, half) = np.radians(view.yaw_deg), self.geo.box, START_SWEEP
        x, y = (v.ravel() for v in np.meshgrid(np.linspace(-l / 2, l / 2, 11), np.linspace(-w / 2, w / 2, 9)))
        px, py = view.xy_mm[0] + np.cos(a) * x - np.sin(a) * y, view.xy_mm[1] + np.sin(a) * x + np.cos(a) * y
        return bool(((px < far) & (np.abs(py) < half)).any())

    # ---- swapping slots ----
    def move(self, view: BoxView, to: str, until: str = "insert") -> dict:
        """Move the bar from view.bar to to. Returns data on success; on failure raises SkillError saying where the bar is now.

        until is for practising in stages on the real arm: pull only pulls it out, shift pulls it out and moves above the other slot; both then put it back.
        """
        if self.robot.holding:
            raise SkillError("holding", "already holding something")
        if view.bar is None:
            raise SkillError("unclear", view.note or "cannot tell which slot the bar is in")
        if to == view.bar:
            raise SkillError("same", f"the bar is already in the {SIDE_NAMES[to]}")
        self.box, self.seats = view, {}
        self._take(view, to)
        lowest, self.sunk, self.seen, self.rock = np.inf, [], [], []
        for turn in range(1, ROUNDS + 1):
            home, self.photo_off = self._draw(view, lowest), None
            lowest = home.height                                    # put back it may not go fully down; the lowest reading counts
            self.seats = {view.bar: home, to: replace(home, xy=home.xy + home.across * self.geo.pitch * (1 if to == "left" else -1))}
            if until == "shift":
                self._aim(self.seats[to])
                self.arm.idle(1.0)
            if until == "insert" and self._try(to):
                over = self._tip() - home.height
                self._release(to)
                return {"from": view.bar, "to": to, "rounds": turn, "tries": self.tries, "above_seat_mm": round(float(over), 1)}
            if until == "insert":
                self.say(f"round {turn} did not get into the {SIDE_NAMES[to]}; putting it back into the {SIDE_NAMES[view.bar]} to realign")
            if not self._try(view.bar):
                raise SkillError("stuck", "cannot put it back into the original slot; the bar is still held, not released")
            if until != "insert":
                self._release(view.bar)
                return {"from": view.bar, "to": view.bar, "practice": until}
            self.arm.comply()
        self._release(view.bar)
        raise SkillError("not_in", f"could not get into the {SIDE_NAMES[to]} in {ROUNDS} rounds; put it back into the {SIDE_NAMES[view.bar]}")

    def plan(self, view: BoxView, to: str):
        """Work out how to grip the bar; raises SkillError if it cannot be reached or the wrist cannot turn that far. Computes only, no motion. Returns (grip point, closing direction, hover pose)."""
        robot, geo = self.robot, self.geo
        a = np.radians(view.yaw_deg)
        left = np.array([-np.sin(a), np.cos(a)])
        xy, there = (np.asarray(view.xy_mm, float) + left * geo.y(side) for side in (view.bar, to))
        far = f"the slot box is at ({view.xy_mm[0]:.0f}, {view.xy_mm[1]:.0f}) mm, where the arm cannot reach it or cannot stay upright; please move it towards about 22 cm straight ahead of the arm"
        if not robot.env.allows_target(*xy) or not robot.env.allows_target(*there):
            raise SkillError("out_of_reach", far)
        yaw, wrist = view.yaw_deg + 90, self._wrist_side(view.yaw_deg, ((xy, 2.0), (there, 2.0)))
        bearing = np.degrees(np.arctan2(xy[1], xy[0] - PAN_AXIS_X))
        try:
            hover = self._solve(xy, robot.travel, yaw, (-bearing, 15, 45, 60, self._wrist_guess(wrist, xy, view.yaw_deg)), self.wide)
            low = self._line(hover, xy, robot.travel, geo.box[2] + self.feel["above_mm"], yaw, self.wide)[-1]
            above = self._keep_elbow(xy, robot.travel - geo.box[2], yaw, low, self.wide)            # from here on the elbow need not move; going straight down is enough to grip
            # both slots must be reachable with margin: once gripped, position and tilt drift a little, and it must not turn out to be unreachable only then
            for p in (xy, there):
                q, out = self._solve(p, robot.travel, yaw, hover), (p - [PAN_AXIS_X, 0]) / np.hypot(*(p - [PAN_AXIS_X, 0]))
                self._line(q, p, robot.travel, geo.box[2], yaw)
                for lean in (-2.5, 2.5):
                    self._solve(p + 6 * out, robot.travel, yaw, q, lean=lean)
            near = min(self._to_base(self._keep_elbow(p, self.feel["above_mm"], yaw, above, self.wide)) for p in (xy, there))
        except Unreachable as exc:
            raise SkillError("out_of_reach", far) from exc
        if near < NOOK[0]:
            raise SkillError("too_close", f"the slot box is too close to the base: lowering the hand would hit the base with the wrist camera; please move it out by {np.ceil((NOOK[0] - near) / 10) + 1:.0f} cm")
        return xy, yaw, above

    def _to_base(self, q) -> float:
        """How far the wrist camera is from the base axis in this posture, mm. While the camera is high it cannot hit the base: infinity."""
        p, r = self.kin.pose(q)
        x, y, z = p + r @ self.lens
        return float(np.hypot(x - PAN_AXIS_X, y)) if z < NOOK[1] else np.inf

    def _take(self, view: BoxView, to: str) -> None:
        """Grip the bar; when a finger comes down on it instead, lift and try again elsewhere at once, the hand is right above it. Going down in the same place again would end the same way."""
        aside = [0.0, 0.0, SIDESTEP, -SIDESTEP]                 # mm across the bar from where the photo puts it; the second time with the fingers open wider, see open_to
        while True:
            off = aside[0]
            a = np.radians(view.yaw_deg)
            try:
                return self._grasp(replace(view, xy_mm=np.asarray(view.xy_mm, float) + off * np.array([-np.sin(a), np.cos(a)])), to)
            except SkillError as exc:
                if exc.code not in ("blocked", "missed"):
                    raise
                if self.guided:                                 # the wrist camera led it there; it may have been knocked askew: from now on go by the photo
                    self.askew, why = True, "Trying once more where the photo puts the box: the wrist camera may have been knocked askew"
                else:
                    aside.pop(0)
                    if not aside:
                        raise
                    why = f"Trying {SIDESTEP:.0f} mm to the {'left' if aside[0] > 0 else 'right'} of there" if aside[0] else "Trying again with the fingers open wider"
                self.say(f"{exc}. {why}")

    def _grasp(self, view: BoxView, to: str, way=None):
        """Grip the part of the bar that sticks out of the box. The moving finger pushes the bar, box and all, against the fixed finger, so the box moves a few mm. way is an already computed (grip point, closing direction, hover pose)."""
        robot, geo, f = self.robot, self.geo, self.feel
        xy, yaw, hover = way or self.plan(view, to)
        path = [*self._approach(hover, self.wide), hover]        # finally, in the air, set the elbow to its gripping angle; it need not move again on the way down
        self.arm.grip(robot.gripper.pct(geo.bar[1] + 2 * self.side_mm))
        try:
            robot._go(path, tol=NEAR_DEG)       # straighten out what little remains on the way down
        except SafetyError as exc:
            raise SkillError("path", f"no feasible path to above the slot box: {exc}") from exc
        self.guided = False
        if way is None and not self.askew and (seen := self._sight(view)) is not None:
            try:
                xy, yaw, hover = self.plan(seen, to)
                self.guided = True
            except SkillError:                  # at the edge of the reach: stay with the photo
                pass

        def back_off():
            q = robot._ref()[:5]
            robot._go(self._line(q, xy, self._tip(q), robot.travel, yaw, self.wide), 0.5)

        self.above = hover          # the posture above the box, used to find it again when coming back from elsewhere
        tip = geo.box[2] + f["above_mm"]
        low, touch, start, now = (xy, f["above_mm"]), (self._rise(self.wide), BUMP), self._here(), self._calm()
        start[[0, 4]] = now[[0, 4]]             # base rotation and wrist roll often stop a degree short from friction, putting the hand 2-3 mm sideways. Start where they really are and correct on the way down
        at = self._slide(yaw, (xy, robot.travel - geo.box[2]), low, point=self.wide, press=touch, start=start)
        if at > geo.box[2] + geo.proud + 3:     # stopped above the top of the bar: a joint probably snagged in the air; rise and come down again. Stopping at the top of the bar means a finger is on it: no retry
            at = self._slide(yaw, (xy, self._up(point=self.wide) + 5), low, point=self.wide, press=touch)
        if at > tip + 4:                        # resting on the top of the bar would be over 7 mm high; a mm or two short is just not quite arrived and still grips
            self.arm.comply()
            back_off()
            self.open_to(min(self.side_mm + 5.0, WIDER))          # the photo may be off by more than the room beside the bar: more room next time
            raise SkillError("blocked", f"the fingers stopped {at:.0f} mm above the table instead of the planned {tip:.0f} mm; they may be pressing on the bar or the box")
        self.mark = self.bar = None
        across = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw))])
        beside = (self.kin.point(self._q(), self.wide)[:2] - xy) @ across
        if abs(beside) > BESIDE:                # a joint stopped short: a finger would close on the box or push it along
            try:
                self.arm.settle(self._keep_elbow(xy, f["above_mm"], yaw, self._here(), self.wide), 0.3, 1.0, PUSH)
            except Unreachable:
                pass
        self.arm.grip(0.0, 0.4)
        gap = robot._gap()
        if not geo.bar[1] - 3 < gap < geo.bar[1] + 5:
            self._open()
            back_off()
            raise SkillError("missed", f"the fingers closed to {gap:.0f} mm apart but the bar is {geo.bar[1]:.0f} mm thick, not gripped properly")
        robot.holding = {"name": "white bar", "width_mm": geo.bar[1], "tip_mm": tip, "side_mm": self.side_mm, "y_mm": 0.0}
        self.arm.comply()           # do not leave force on the hand

    def _sight(self, view: BoxView) -> BoxView | None:
        """With the open hand above the box, look down once: where the box is as the hand sees it. None if it cannot tell, or if it is too far from where the photo put it to be true.

        Ten scored runs on 2026-12-30: photo and hand disagreed by 4 to 6 mm (a calibration made for task 3 had squeezed the picture sideways), and there are only 5 mm beside each finger.
        Once a joint stopped short on top of that, and a finger came down on the bar.
        Across the bar the wrist camera is believed in full, there the room is short. Along the bar and in heading the photo is good enough, so only what goes beyond SPARE is
        taken over: a wrist camera pulled askew by its cable then does less harm.
        """
        self.sighted = None
        if self.eye is None:
            return None
        got = self._shot()
        if got is None:
            return None
        image, q = got
        p, r = self.kin.pose(q)
        a, centre = np.radians(view.yaw_deg), np.asarray(view.xy_mm, float)
        along = np.array([np.cos(a), np.sin(a)])
        sign = float(np.sign(r[:2, 1] @ along)) or 1.0                         # the eye's box x axis points to the camera end of the hand
        found = self.eye.above(image, r, p, [*centre, float(self.robot.env.surface.z(*centre)) + self.geo.box[2]], np.arctan2(*(sign * along)[::-1]), self.geo.y(view.bar) * sign)
        if found is None:
            self.say("the wrist camera cannot see the box clearly before gripping; going by the photo")
            return None
        at, yaw = found
        off, turned = at[:2] - centre, (np.degrees(yaw) - view.yaw_deg + 90) % 180 - 90
        self.sighted = [round(float(v), 1) for v in (*off, turned)]
        if np.hypot(*off) > SIGHT[0] or abs(turned) > SIGHT[1]:
            self.say(f"the wrist camera puts the box {np.hypot(*off):.0f} mm and {turned:.0f} degrees from where the photo does; not trusting it")
            return None
        less = lambda v, spare: np.sign(v) * max(abs(v) - spare, 0.0)
        across = np.array([-along[1], along[0]])
        shift = across * (off @ across) + along * less(off @ along, SPARE[0])
        return replace(view, xy_mm=centre + shift, yaw_deg=view.yaw_deg + less(turned, SPARE[1]))

    def _wrist_side(self, yaw: float, places) -> int:
        """Which way to turn the wrist for gripping. The angle is about plus or minus 90 degrees plus how far the slot is off "facing the base", and must stay within the limits.

        places is a list of (position, how much further the wrist must turn there). If neither way works, tell the user which way to turn the box and by how much.
        """
        over = {}
        for side in self.task["wrist_sides"]:
            turns = [(side * turned(xy, yaw) + 110) % 180 - 110 + more for xy, more in places]        # crosswise the wrist is about straight, a little past it either way will do
            over[side] = 91.5 + max(turns) - self.kin.limits[4, 1]
            if over[side] <= 0:
                return side
        side = min(over, key=over.get)
        raise SkillError("turn_box", f"the wrist would hit its limit; please turn the slot box about {np.ceil(over[side] + 1):.0f} degrees {'clockwise' if side > 0 else 'counter-clockwise'} (seen from above)")

    @staticmethod
    def _wrist_guess(side: int, xy, yaw: float) -> float:
        """Roughly how far the wrist will be turned (degrees) to grip a bar whose long side heads yaw, turning towards side. Where the solver starts looking."""
        turn = (side * turned(xy, yaw) + 110) % 180 - 110
        return side * (83.0 if turn > -60 else 90.0 + turn)

    def _draw(self, view: BoxView, lowest: float = np.inf) -> Seat:
        """Pull the bar out and, while doing so, find out where the original slot is now.

        The bar stands on the slot floor at this moment: note the height, then do it all in one go: lift halfway at a slant while pushing along the slot, then push across, and finally pull out while pushing gently sideways.
        Pushed further than the clearance, the slot wall is certainly against the bar, which pins down where the box is. If a crooked hand then drags the box along, that can be computed from the path travelled.
        """
        q, a, geo = self._calm(), np.radians(view.yaw_deg), self.geo
        tip = min(lowest, self._tip(q))
        self.foot = self.local - [0, 0, tip - geo.box[2] + geo.slot[2]]
        seat = Seat(self.kin.point(q, self.foot)[:2], self.kin.jaw_yaw_deg(q), tip, self._lean(q), np.array([-np.sin(a), np.cos(a)]))
        track = BoxTrack(geo, view.bar, *self._bar_pose(q, seat))
        if self.mark is None:                                       # no need to look again in the second round: the bar was never let go, so what was measured still holds
            self._first_look(seat, view.bar)
        since = self.arm.now()
        ends = seat.along * (1 if np.hypot(seat.xy[0] - PAN_AXIS_X, seat.xy[1]) < 190 else -1)      # push towards the reachable side
        side = seat.across * np.sign(self.kin.pose(q)[1][:2, 0] @ seat.across)                      # closing the gripper drags the box towards the fixed finger; push it back here
        far, wide, half = seat.xy + ends * (2 * geo.end_gap + SNUG), seat.xy + ends * (geo.end_gap + SNUG) + side * (2 * geo.side_gap + SNUG), -geo.slot[2] / 2
        try:
            # keep pushing gently sideways while pulling up, so the bar stays on the wall until it leaves the mouth. Pulling straight, a small front-back wobble twists the box
            self._slide(seat.yaw_deg, (far, half), (wide, half), (wide + side * KEEP_ON, ABOVE))
        except (SkillError, SafetyError, Unreachable):
            if self.robot.holding:
                self._let_go()                                      # with no path nothing has moved, the bar is still in its slot and it is safe to let go
            raise
        self._still_held("pulling it up")
        way = self.arm.trail(since)[:, 1:]
        for k in range(len(way)):
            at = way[max(k - 2, 0):k + 3].mean(axis=0)
            if self._up(at) > -0.3:                                 # once the bottom edge is out of the mouth the box no longer moves
                break
            track.move(*self._bar_pose(at, seat))
        centre, yaw, _ = track.slot()
        q = self._calm()
        return replace(seat, xy=centre, yaw_deg=self.kin.jaw_yaw_deg(q) + float(np.degrees(yaw - self._bar_pose(q, seat)[1])))

    def _bar_pose(self, q, seat: Seat) -> tuple[np.ndarray, float]:
        """Middle of the bar's bottom edge on the table, and the heading of its long side (radians)."""
        yaw, a = np.radians(self.kin.jaw_yaw_deg(q)) + np.pi / 2, np.arctan2(seat.along[1], seat.along[0])
        return self.kin.point(q, self.foot)[:2], a + (yaw - a + np.pi / 2) % np.pi - np.pi / 2

    def _glide(self, path, firm: float = 3.5, speed: float | None = None, press=None) -> float:
        """How to move close to the box: continuous, smooth and slow, so the hand does not bob and the box does not shake. With press given, stop on touching the bottom. Returns the final fingertip height."""
        path = densify(np.vstack([self.robot._ref()[:5], np.atleast_2d(path)]))
        self.robot.env.check(path, self.robot._gap(), moving=True)
        self.stuck = self.arm.glide(path[1:], speed or self.feel["speed"], firm, press).status == "stuck"
        return self._tip()

    def _way(self, q, yaw: float, *stops, point=None) -> list:
        """From posture q, elbow still, go in straight lines through several places in turn. Each is (table position, height above the box top), meaning the middle of the bar's bottom edge; with an empty hand, point says which point of the hand."""
        here, up, path = self.kin.point(q, self.foot if point is None else point)[:2], self._up(q, point), [q]
        for xy, height in stops:
            far = np.asarray(xy, float) - here
            for part in np.linspace(0, 1, max(2, int(np.ceil(max(np.hypot(*far), abs(height - up)) / 2)) + 1))[1:]:
                path.append(self._keep_elbow(here + far * part, up + (height - up) * part, yaw, path[-1], point))
            here, up = here + far, height
        return path[1:]

    def _slide(self, yaw: float, *stops, firm: float = 3.5, speed: float | None = None, point=None, press=None, start=None) -> float:
        """The way to move near the box: elbow still, through several places in one go without stopping. Returns the final fingertip height."""
        return self._glide(self._way(self._here() if start is None else start, yaw, *stops, point=point), firm, speed, press)

    def _up(self, q=None, point=None) -> float:
        """How far the bar's bottom edge is above the box top; negative means inside the slot. point is another point of the hand."""
        x, y, z = self.kin.point(self._q() if q is None else q, self.foot if point is None else point)
        return float(z - self.robot.env.surface.z(x, y)) - self.geo.box[2]

    def _swing(self, q, up: float) -> np.ndarray:
        """From posture q, turn only the shoulder until the bar's bottom edge is up above the box top.

        With a single joint the hand follows a fixed arc; however much friction, it only stops and starts and never strays. With three joints moving, the hand sways towards whichever breaks loose first.
        """
        q = np.array(q[:5], float)
        for _ in range(4):
            step = np.array([0, 0.5, 0, 0, 0])
            q[1] += (up - self._up(q)) / (self._up(q + step) - self._up(q - step))
        return np.clip(q, *self.kin.limits.T)

    def _still_held(self, doing: str):
        if self.robot._gap() < self.geo.bar[1] - 3:
            self._open()
            self.robot.holding = None
            raise SkillError("dropped", f"the bar slipped out of the fingers while {doing}")

    def _try(self, side: str) -> bool:
        """Try to put it into the slot on side. Running out of reach or past a limit on the way also counts as not in, so it can still go back to the original slot instead of hanging in mid-air with the bar."""
        try:
            return self._insert(side)
        except (SafetyError, Unreachable) as exc:
            self.say(f"no path: {exc}")
            return False

    def _insert(self, side: str) -> bool:
        """Move above the slot mouth, look down to aim, and insert to the bottom. If it does not go in, lift, look again and retry. Returns True once fully in; otherwise lifts back above the mouth and returns False."""
        if self._up() < ABOVE - 2:                  # the bar is still in a slot or resting on the box top: lift straight up before moving across
            self._lift(self.seats[side])
        near = 0
        for n, off in enumerate(SPOTS):
            self.tries, clear, felt = n, False, None
            if n:
                self.say(f"not in (the hand sank only {self.sunk[-1]} mm); lifting to look again before retrying")
                self._lift(self.seats[side])
                near = near + 1 if NEARLY < self.sunk[-1] <= SUNK else 0    # one end was in: the bar is in line with the slot and only too far out or in
            if not near:
                blind = BLIND[n]
            if self.mark is not None:
                self._aim(self.seats[side], off)
                clear = self._glance(side)
            elif not n:                                                     # nothing to see: go by where the hand felt the slot
                self._aim(self.seats[side])
            if not clear and (n or self.mark is not None):                  # missed, or looking down from above the mouth the box is not where it should be: move aside and see whether it was carried away
                felt = self._look_again(side, missed=n, near=near)
                self._aim(self.seats[side], blind)
                clear = self.mark is not None and self._glance(side)
            self._adjust(self.seats[side], off if clear else blind)         # correct according to what was just seen
            seat, flat = self.seats[side], self._top()
            deep = self._drop(seat)
            self.sunk.append(round(float(deep), 1))
            if deep > SUNK and self._follow_slot(seat):
                if self._rocked(flat):
                    self._jammed(seat)
                self._still_held("inserting")
                return True
        self._still_held("inserting")
        self._lift(self.seats[side])
        if felt and not clear:                                              # the last try went by the photo: back to where the hand felt the slots
            self.seats = felt
        return False

    def _top(self, since: float = 0.0):
        """A picture from the overhead camera taken after since, None if none can be had. Only used to watch the base; the hand need not stand still."""
        for _ in range(10):
            try:
                image, stamp = self.arm.frame("top")
            except (KeyError, OSError, RuntimeError, TimeoutError):
                return None
            if stamp >= since:
                return image
            self.arm.idle(0.03)
        return None

    def _rocked(self, flat) -> bool:
        """Look whether the base has lifted before letting go; flat is the overhead picture from before going down.

        With one end of the bar on the slot wall, pushing down tips the base up while the joint readings keep going down, looking as if it were fully in. If it cannot be told, assume it has not lifted; it is felt again after letting go.
        """
        x, y, _ = self.kin.point(self._q(), self.foot)
        hidden = FEET_HIDDEN[0] < np.degrees(np.arctan2(y, x - PAN_AXIS_X)) < FEET_HIDDEN[1]
        now = None if hidden or flat is None else self._top(self.arm.now())
        shift = None if now is None else base_shift(flat, now, self.robot.cam)
        self.rock.append(None if shift is None else round(shift, 1))
        return bool(shift)

    def _jammed(self, seat: Seat):
        """One end of the bar has caught on the slot wall and it has twisted in the fingers: lift and stop, still holding. Going on would only twist it more, and it might be let go crooked while believed to be in."""
        try:
            self._lift(seat)
        except (SafetyError, Unreachable):
            pass
        raise SkillError("stuck", "one end of the bar caught on the slot wall while inserting and it twisted in the fingers; cannot go on. The bar is still held, not released")

    def _lift(self, seat: Seat):
        """Lift the bar straight up above the box top."""
        self._slide(seat.yaw_deg, (self.kin.point(self._q(), self.foot)[:2], ABOVE))

    # ---- wrist camera: look down at how far the bar is off the slot ----
    def _picture(self, seat: Seat, side: str):
        """Take a picture looking down once the hand is still. Returns (picture, hand orientation, hand position, where the box top centre should be, slot heading, 1 if the camera end is the far one and -1 if the near one, joints at the time).

        Returns None if the camera is not calibrated or cannot be read: the hand is holding the bar and must not stop there because of one missed look.
        """
        got = self._shot()
        if got is None:
            return None
        image, q = got
        p, r = self.kin.pose(q)
        centre = seat.xy - seat.across * self.geo.y(side)
        centre = [*centre, float(self.robot.env.surface.z(*centre)) + self.geo.box[2]]
        return image, r, p, centre, np.arctan2(seat.along[1], seat.along[0]), float(np.sign(r[:2, 1] @ seat.along)), q

    def _shot(self):
        """A wrist picture taken once the hand is still, ready for the eye, and the joint readings at the time. None if there is no calibrated camera or it cannot be read."""
        if self.eye is None:
            return None
        still = self.arm.now()
        self.arm.idle(0.1)
        for _ in range(10):
            try:
                image, stamp = self.arm.frame("wrist")
            except (KeyError, OSError, RuntimeError, TimeoutError):
                return None
            if stamp >= still:                                              # must be taken after the hand has stopped
                return self.eye.paint(image), self._calm()
            self.arm.idle(0.03)
        return None

    def _first_look(self, seat: Seat, side: str):
        """Right after gripping, with the bar still on the slot floor, look once and note its position in camera coordinates; it stays there while held. How crooked the camera sits is measured at the same time.

        If it cannot see clearly nothing is noted and the wrist camera is not used this time.
        """
        got = self._picture(seat, side)
        if got:
            *view, sign, _ = got
            got = self.eye.calibrate(*view, seat.height, self.geo.y(side) * sign)
        if not got:
            self.say("the wrist camera cannot see the box clearly; relying on dead reckoning and the overhead photo this time")
            return
        turn, at, x, self.bar = got
        self.mark = turn @ [x, sign * self.geo.y(side), self.geo.proud - self.geo.bar[2]] + at

    def _glance(self, side: str) -> bool:
        """Stop above the slot on side, look down once and update both slots to where the box is now. True if it saw clearly."""
        seat, y = self.seats[side], self.geo.y(side)
        got = self.mark is not None and self._picture(seat, side)
        if not got:
            return False
        *view, sign, q = got
        box = self.eye.look(*view, seat.height, y * sign)
        if box is None:
            return False
        (turn, at), foot = box, self.kin.point(q, self.foot)[:2]
        r, t, clear = self.eye.find_foot(view[0], *self.bar, box, y * sign, turned=bool(self.sunk))
        if clear > SURE:                                                    # look directly at how far the bar's bottom edge is from the slot centre: outwards, leftwards
            self.bar = r, t
            along, across = sign * (turn.T @ (r @ [0.0, 0.0, -self.geo.bar[2]] + t - at))[:2] - [0.0, y]
        else:                                                               # the bottom edge is unclear: along the slot use the position noted when gripping, across it use the joint readings
            along, across = sign * (turn.T @ (self.mark - at))[0], (foot - seat.xy) @ seat.across
        self.seen.append([round(float(along), 1), round(float(across), 1)])
        move = foot - seat.along * along - seat.across * across - seat.xy                       # the slot is really here, this far from where it was computed
        self.seats = {s: replace(old, xy=old.xy + move) for s, old in self.seats.items()}
        return True

    def _look_again(self, side: str, missed: int = 0, near: int = 0) -> dict[str, Seat]:
        """Move aside holding the bar, take another photo, update both slot positions from it, and come back above the slot on side. If the box cannot be seen, keep the computed positions.

        The hand felt where the slots are to a mm or two when it pulled the bar out; the photo is off by several. So as long as the box still stands where it was left, the photo only says that it does,
        and from then on how far it has been pushed. After a miss the hand's reckoning is in doubt: along the slot, where a few mm do not matter, go half way towards the photo; when nothing else has worked
        take the photo at its word, corrected by what the wrist camera saw before gripping. Returns the positions by the hand's reckoning, for the way back to the other slot.
        near is how many tries in a row ended with one end of the bar in: across the slot nothing is wrong then; along it go by the photo, and if that was not it either, a little to either side (ALONG).
        (2026-12-31, simulation, photo 4 mm off, no look above the slot: going by the photo right away 11 of 48 went in and the bar stayed in the hand; going by the hand 47.)
        """
        robot, felt = self.robot, self.seats
        self._lift(self.seats[side])
        self._carry(self._turn_away)
        view = self._find_box(robot.snap(self.shadow()))
        if view is not None:
            seat, centre = self.seats[side], np.asarray(view.xy_mm, float)

            def shifted(off, turn) -> dict[str, Seat]:
                yaw = np.radians(view.yaw_deg + turn)
                left = np.array([-np.sin(yaw), np.cos(yaw)])
                return {s: replace(old, xy=centre + off + left * self.geo.y(s), yaw_deg=view.yaw_deg + turn + 90, left=left) for s, old in self.seats.items()}

            off, turn = seat.xy - seat.across * self.geo.y(side) - centre, (seat.yaw_deg - view.yaw_deg) % 180 - 90
            if self.photo_off is None and np.hypot(*off) < STAYED[0] and abs(turn) < STAYED[1]:
                self.photo_off = off, turn
            seen = (np.array(self.sighted[:2]), self.sighted[2]) if self.sighted else (np.zeros(2), 0.0)
            off, turn = self.photo_off or seen
            felt = shifted(off, turn)
            if near:
                self.seats = shifted(seat.across * (off @ seat.across) + seat.along * (seen[0] @ seat.along + ALONG[near - 1]), turn)
            else:
                self.seats = shifted(*seen) if missed >= len(SPOTS) - 1 else shifted(off - seat.along * (off @ seat.along) / 2, turn) if missed and self.photo_off else felt
        seat = self.seats[side]
        self._carry(lambda: robot._go(self._approach(self._solve(seat.xy, robot.travel, seat.yaw_deg, self.above, lean=seat.lean_deg), self.local), tol=NEAR_DEG))
        return felt

    def _carry(self, go):
        """Travel a stretch holding the bar. It hangs below the hand, so lift higher to pass over the box; if the box is far and that height cannot be reached, travel at the usual height."""
        travel = self.robot.travel
        try:
            self.robot.travel = travel + CARRY
            go()
        except Unreachable:                                 # nothing has moved yet; recompute at another height
            self.robot.travel = travel
            go()
        finally:
            self.robot.travel = travel

    def _follow_slot(self, seat: Seat) -> bool:
        """Both ends are in the mouth: carry on down and stop on touching the bottom. Returns whether it got there. The box gives way by itself, so once properly in it goes smoothly.

        With the elbow still, the hand slowly tilts inward, about three degrees at the bottom: the far end touches the slot floor first, the other stays a mm or two high and settles by itself after release.
        """
        for firm in self.feel["firm"]:
            if self._tip() - seat.height <= self.feel["seated_mm"]:
                return True
            self._slide(seat.yaw_deg, (self.kin.point(self._here(), self.foot)[:2], -self.geo.slot[2] - 2.0), firm=firm, press=(self._rise(), TOUCH))
        return self._tip() - seat.height <= self.feel["seated_mm"]

    def _keep_elbow(self, xy, up: float, yaw: float, seed, point=None) -> np.ndarray:
        """Elbow still, using base, shoulder, wrist pitch and wrist roll, bring the middle of the bar's bottom edge (or point on the hand) to (xy, up above the box top) with the heading unchanged. The hand tilt changes by a few degrees."""
        q, free, point = np.array(seed[:5], float), [0, 1, 3, 4], self.foot if point is None else point

        def at(q):
            return np.r_[self.kin.point(q, point)[:2], self._up(q, point), (self.kin.jaw_yaw_deg(q) - yaw + 90) % 180 - 90]

        for _ in range(8):
            off = np.r_[np.asarray(xy, float), up, 0.0] - at(q)
            if np.abs(off).max() < 0.01:
                break
            turn = np.array([(at(q + d) - at(q - d)) for d in np.eye(5)[free] * 0.5]).T
            q[free] += np.clip(np.linalg.solve(turn, off), -8, 8)
        if np.abs(off).max() > 0.3 or np.any(q < self.kin.limits[:, 0]) or np.any(q > self.kin.limits[:, 1]):
            raise Unreachable("out of reach without moving the elbow")
        return q

    def _aim(self, seat: Seat, off: float = 0.0):
        """Move above the slot mouth so that dropping by turning only the shoulder lands the bar's bottom edge in the mouth (OUT further out, offset off across).

        Set the elbow in the air and do not move it again. Work backwards from the posture after the push, where the bar is level. So on the way down the hand tilts a degree or two and the inner end goes down first.
        """
        xy = seat.xy + seat.along * OUT + seat.across * off
        end = self._solve(xy - seat.along * SLIDE, self.geo.box[2] - PRESS, seat.yaw_deg, self.robot._ref()[:5], self.foot, seat.lean_deg)
        self._glide([self._swing(self._keep_elbow(xy, -CROSS, seat.yaw_deg, end), HOVER)])

    def _adjust(self, seat: Seat, off: float = 0.0):
        """Already above the mouth, correct a little more. Where it will land follows from the current readings; each joint is slightly off, adding up to nearly 1 mm, while the clearance is also only 1 mm per side."""
        xy = goal = seat.xy + seat.along * OUT + seat.across * off
        for n in range(4):
            q = self._calm()
            miss = xy - self.kin.point(self._swing(q, -CROSS), self.foot)[:2]
            if abs(miss @ seat.across) < 0.3 and abs(miss @ seat.along) < 0.6:
                return
            goal = goal + 0.8 * miss if n else goal
            self.arm.settle(self._swing(self._keep_elbow(goal, -CROSS, seat.yaw_deg, q), HOVER), 0.13, 1.0, PUSH)     # the smooth motion cannot fix errors this small; give one or two short nudges

    def _drop(self, seat: Seat) -> float:
        """From the aiming point, drop into the mouth by turning only the shoulder, without stopping, then push a little inward. Returns how far the bar's bottom edge ends below the box top, mm: the hand can sink only if both ends are in.

        Ending between NEARLY and SUNK it is as good as in: the outer end still lies on the wall, where the pressing held up the push, or both ends are in and a stiff joint stopped the hand a mm short.
        Push once more, further inwards and pressing only lightly until the push is done: the end on the wall slides in, or the box moves along and the hand goes on sinking. With joints as stiff as the
        real ones a third of the bars that were in were lifted out again, and in the end one stayed in the hand (2026-12-31, simulation). A bar that sank less lies on top: pushing on twists it in the fingers.
        """
        for firm in self.feel["firm"]:
            first = self._swing(self._here(), -PRESS)
            inner = self.kin.point(first, self.foot)[:2] - seat.along * SLIDE
            self._glide([first, *self._way(first, seat.yaw_deg, (inner, -PRESS))], firm)
            if not self.stuck or self._up() < 0:
                break                           # a joint is stuck and it has not dropped yet: add force and try again
        deep = -self._up()
        if NEARLY < deep <= SUNK:
            q = self._calm()
            inner = self.kin.point(q, self.foot)[:2] - seat.along * SLIDE
            self._slide(seat.yaw_deg, (inner, -deep - LIGHTLY), (inner, -PRESS - LIGHTLY), firm=self.feel["firm"][1], start=q)
            deep = -self._up()
        return deep

    def _rise(self, point=None) -> np.ndarray:
        """How many mm the bar's bottom edge (or point on the hand) rises for 1 degree of each joint."""
        q = self._here()
        return np.array([self._up(q + d, point) - self._up(q - d, point) for d in np.eye(5) * 0.5])

    def _let_go(self) -> bool:
        """Let go and lift straight up to travel height. Returns whether the bar really was fully in.

        Rise to just above the top of the bar and close the gripper once: if it is fully in, the fingers close on nothing; a crooked bar, or one resting on the box, stands over a centimetre higher and is certainly caught.
        This is more reliable than a photo, since from above a crooked bar looks much like a properly inserted one.
        """
        robot = self.robot
        self.arm.comply()           # take off the downward force so the fingers do not spring down on release
        self._open()
        robot.holding = None
        q = robot._ref()[:5]
        xy, yaw = self.left_at = self.kin.point(q, self.local)[:2], self.kin.jaw_yaw_deg(q)

        def rise(up, speed=None):
            try:
                self._slide(yaw, (xy, up), speed=speed, point=self.local)
            except Unreachable:                                 # cannot lift that high with the elbow still; let it move too
                self._glide(self._line(robot._ref()[:5], xy, self._tip(), self.geo.box[2] + up, yaw), speed=speed)

        rise(self.geo.proud + 6)
        self.arm.grip(robot.rig["gripper"]["closed_pct"], 0.5)
        seated = robot._gap() < self.geo.bar[1] - 1.5          # closing on nothing reads 3-4 mm; holding the bar reads 9-10 mm
        if not seated:
            self._open()
        rise(robot.travel - self.geo.box[2], 0.4)
        return seated

    def _release(self, side: str):
        if not self._let_go():
            raise SkillError("not_seated", f"felt after letting go: the bar in the {SIDE_NAMES[side]} is not fully in, please straighten it by hand")

    def drop_into_hand(self):
        """Open the fingers. Call only after a person has taken hold of the bar."""
        self._open()
        self.robot.holding = None
