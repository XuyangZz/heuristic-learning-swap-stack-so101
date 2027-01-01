"""Swapping slots over and over with nobody there: drag the box back when it is badly placed, stand the bar on the table
to straighten it when it has twisted, and when all else fails leave it standing on the table.

Dragging the box: while the bar is still in its slot it is a ready-made handle. Grip it, do not pull it out, lift a mm or
two and move level: the box follows along the table and turns with it.
Levelling the bar: with one end resting on the slot wall, the bar turns a dozen degrees between the fingers, and
inserting again only twists it more. Take it to free table space, set it down gently and open the fingers three
millimetres;
it stands itself upright (the fingers on both sides stop it falling). By then it has slid along its long edge by a few mm
to a cm, so move the hand away, take a photo to see where it stands, and grip it again in the middle.
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .kinematics import PAN_AXIS_X, Unreachable, grasp_point
from .safety import SafetyError, densify
from .skills import SkillError
from .slot_eye import SURE
from .fetch import BoxFetch
from .slots import SIDES, BoxView, at, other, polar, turned
from .swap import BUMP, CARRY, NEAR_DEG, NOOK, START_SWEEP, Seat, Swapper
from .vision import _clean, _silhouette, outline_points

NEAR_FAR = (168.0, 220.0)       # with the box centre in this range of distance from the base axis (mm), a few mm of drift during swaps still leaves it reachable
LEAST_TURN, MOST_TURN = 4.0, 48.0           # slot long side turned from "facing the base" towards the side the wrist has room for. Too little: wrist near its limit; too much: box so slanted it is hard to see and swap
FAR_OUT = (250.0, 55.0)         # beyond this distance (mm) or direction (degrees) the box is not dragged by the upright hand but fetched by the leaning one
SPARE = 10.0                    # when only one swap is wanted, drag it just far enough: to where it could stand this many mm farther in or out and still be swapped
HOME = (197.0, 25.0)            # where to drag the box: distance (mm) and turn (degrees), leaving over 20 degrees and 20 mm to drift either way
WIDEST = 45.0                   # keep the box within this many degrees left and right
SWEEP = 42.0                    # at travel height the hand keeps at least this far (mm) from other things
HIGH = (80.0, 105.0)            # fingertip height (mm) to pass over other things: empty / holding the bar. Tallest thing is the 64 mm ring stack of task 3; a crooked bar reaches 3+ cm below the fingertips
SPACE = 55.0                    # the box centre must be this far (mm) from other things for the fingers to get down
TOW_UP, TOW_SPEED = 2.0, 0.35   # while dragging, the bar is raised this many mm (the slot is nearly 2 cm deep, it stays in); speed: 0.35 is about 3-4 cm/s
BESIDE = 66.0                   # the place for levelling the bar is at least this far (mm) from the box centre
CLEAR = 45.0                    # the place for levelling the bar is at least this far (mm) from other things
LOOSEN = 3.0                    # how far (mm) the fingers open while levelling
BAR_HALF = 26.0                 # half the bar is 19 mm, plus margin: it must be this far from what the arm hides to be photographed
GROUND, ROOMY = 8.0, 9.0        # gripping the bar on the table: first go down to this fingertip height (mm), leaving this much room (mm) beside each finger
TRIES = 3                       # if the bar does not go in, level and retry at most this many times


def others(scene, view: BoxView | None, geo, reach: float = 0.0) -> np.ndarray:
    """Where on the table there are things other than the slot box, whatever they are (post, rings, cubes...); all must be avoided. Returns points (x, y) in robot coordinates.
    reach: how far from the base axis the hand gets, mm."""
    cam = scene.cam
    mask = cv2.morphologyEx(_clean(scene.unlike > 1.3), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)) & scene.visible        # thin things do not count: with the arm to the right, a stretch of black cable shows next to the base
    if view is not None:
        own = np.zeros(mask.shape, np.uint8)
        shape = {"type": "box", "size_mm": [geo.box[0], geo.box[1], geo.box[2] + geo.proud]}
        cv2.fillConvexPoly(own, np.round(_silhouette(cam, outline_points(shape), *view.found.xy_mm, view.found.yaw_deg)).astype(np.int32), 1)
        mask = mask & (cv2.dilate(own, np.ones((25, 25), np.uint8)) == 0)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    v, u = np.nonzero(np.isin(labels[::3, ::3], [i for i in range(1, n) if stats[i, 4] > 120]))
    if not len(u):
        return np.zeros((0, 2))
    p = cam.to_robot(cam.to_table(np.c_[u, v] * 3.0))
    return np.unique(np.round(p[np.hypot(p[:, 0] - PAN_AXIS_X, p[:, 1]) < max(340.0, reach + 40.0)] / 4) * 4, axis=0)             # one point per 4 mm cell is enough


def leftward(yaw: float) -> np.ndarray:
    """With the long side of the slot heading yaw, the direction from the right slot to the left slot."""
    return np.array([-np.sin(np.radians(yaw)), np.cos(np.radians(yaw))])


class Keeper(Swapper):
    def __init__(self, robot, task: dict, say=lambda *_: None):
        super().__init__(robot, task, say)
        self.clutter = np.zeros((0, 2))         # where the other things on the table are
        self.before = np.zeros((0, 2))          # what was on the table while the bar was still in a slot; none of it counts when looking for the bar
        self.where: BoxView | None = None       # where the box was in the last photo
        self.stood = None                       # where the bar last stood on the table
        self.fetch = BoxFetch(self)                # brings the box in when it stands beyond the upright hand
        self.unattended = False                 # swapping over and over with nobody there, see swap_cycles.py

    # ---- photos ----
    def look(self, home: bool = False):
        scene, view = super().look(home)
        if view is not None:
            self._noticed(scene, view)
        return scene, view

    def _noticed(self, scene, view) -> None:
        """Note where the box and other things are, then decide which side the arm moves aside to: nothing may be swept on the way; if both will do, go left."""
        if not self.ahead:                      # with the hand up straight ahead, part of the arm itself would count as another thing: what was there before still holds
            self.clutter = others(scene, view, self.geo, self.robot.env.far)
        if view is not None:
            self.where = view
            if view.bar:
                self.before = self.clutter
            sides = [a for a in (abs(self.away), -abs(self.away)) if not self._hides(view.xy_mm, a)] or [abs(self.away)]
            self.away = max(sides, key=lambda a: min(self._side_gap(view.xy_mm, a), SWEEP))        # if both are wide enough, go left; if neither, take the wider one

    def _way_home_clear(self, view) -> bool:
        """With nobody there to help, between swaps the photo has to show the whole table, a dropped bar included: from the ready pose the arm would hide part of it and be taken for another thing itself. Then turn aside.
        Otherwise go straight home, if nothing else stands on the way or where the hand folds."""
        here = self.kin.point(self.robot._ref()[:5], self.local)[:2]
        return not self.unattended and not self._ahead() and self._gap_on_way(here, at(self.robot.rig["arm"]["ready_radius_mm"], 0.0)) >= SWEEP

    def _ahead(self) -> bool:
        """Whether something other than the box stands where the fingers sweep low when the arm folds or unfolds straight ahead."""
        far, half = START_SWEEP[0] - 8, START_SWEEP[1] - 4              # that area had 14 mm of margin; here edges of objects are measured, so use up some of it
        return bool(len(self.clutter) and ((self.clutter[:, 0] < far) & (np.abs(self.clutter[:, 1]) < half)).any())

    def _things(self, view) -> list:
        """The box and everything else on the table; how high the others are is not known, so as high as the tallest thing of the three tasks."""
        return super()._things(view) + [(x, y, 4.0, HIGH[0] - 15.0) for x, y in self.clutter]

    def _hides(self, xy, away: float, half: float = 36.0) -> bool:
        """Whether the arm, moved aside towards away, hides something standing at xy. half is how far that thing extends from its middle, plus some margin; the default is for the box."""
        return cv2.pointPolygonTest(np.array(self.shadow(away), np.float32), (float(xy[0]), float(xy[1])), True) > -half

    def _gap_on_way(self, a, b) -> float:
        """Smallest distance to other things (mm) while the hand swings about the base from a to b at travel height. Their heights are unknown, so all count as obstacles."""
        if not len(self.clutter):
            return np.inf
        (r0, b0), (r1, b1), k = polar(a), polar(b), np.linspace(0, 1, 25)
        r, turn = r0 + k * (r1 - r0), np.radians(b0 + k * (b1 - b0))
        way = np.c_[PAN_AXIS_X + r * np.cos(turn), r * np.sin(turn)]
        return float(np.hypot(*(way[:, None] - self.clutter[None]).transpose(2, 0, 1)).min())

    def _side_gap(self, xy, away: float) -> float:
        """Moving the arm aside towards away, the smallest distance to other things on the way: going over the box, and swinging there after lifting from the folded position.
        In the latter the wrist is straight and the fingers closed, so it takes less room and may come 12 mm closer."""
        r = self.robot.rig["arm"]["ready_radius_mm"]
        return min(self._gap_on_way(xy, at(r, away)), self._gap_on_way(at(r, 0.0), at(r, away)) + 12.0)

    def _swept(self, xy, away: float) -> bool:
        return self._side_gap(xy, away) < SWEEP

    def _approach(self, q_to, local) -> list:
        """Go above q_to at travel height. If the way does not stay far enough from other things, lift higher than all of them and pass over."""
        robot, here = self.robot, self.kin.point(self.robot._ref()[:5], local)[:2]
        if robot.at_rest() or self._gap_on_way(here, self.kin.point(q_to, local)[:2]) >= SWEEP:
            return super()._approach(q_to, local)
        usual, robot.travel = robot.travel, HIGH[1] if robot.holding else HIGH[0]
        try:
            return [*robot._hover_path(q_to, local), q_to]
        except Unreachable:                                     # too far to lift that high: travel at the usual height
            robot.travel = usual
            return super()._approach(q_to, local)
        finally:
            robot.travel = usual

    def _room(self, p) -> float:
        """Smallest distance from p to other things, mm."""
        return float(np.hypot(*(self.clutter - p).T).min()) if len(self.clutter) else np.inf

    # ---- is the box well placed ----
    def misplaced(self, view: BoxView) -> str:
        """Why the bar cannot be swapped where the box stands now, for a person to read; empty if it can."""
        if self.fetch.able() and self.far_out(view):
            return "is far out"
        try:
            for bar in [view.bar] if view.bar else SIDES:
                self.plan(replace(view, bar=bar), other(bar))
        except SkillError as exc:
            return {"turn_box": "is turned so that the wrist would hit its limit", "too_close": "is too close to the base"}.get(exc.code, "is out of the upright hand's reach")
        return ""

    def far_out(self, view: BoxView) -> bool:
        """Too far, or too far to the side, for the upright hand to do anything with the box."""
        r, b = polar(view.xy_mm)
        return r > FAR_OUT[0] or abs(b) > FAR_OUT[1]

    def awkward(self, view: BoxView) -> str:
        """What is wrong with where the box is: it cannot be swapped now, or would no longer be after drifting a few mm or degrees. Returns an empty string if nothing is wrong."""
        bad = self._bad(view, np.asarray(view.xy_mm, float), view.yaw_deg)
        if bad:
            return bad
        try:
            for bar in (view.bar, other(view.bar)):                 # swapping there and back must both be reachable
                self.plan(replace(view, bar=bar), other(bar))
        except SkillError:
            return "does not have both slots within reach"
        return ""

    def _bad(self, view: BoxView, xy, yaw: float, slack: float = 0.0, fussy: bool = True) -> str:
        """slack is extra margin (mm and degrees) when choosing a new place. With fussy=False only check that swapping works and the photo sees it, not how folding the arm would go."""
        r, b = polar(xy)
        turn, side = turned(xy, yaw), self.task["wrist_sides"][0]     # the angle the first-choice wrist side likes: just short of straight it hits the limit; turned 20-30 degrees outwards is the roomiest
        if not LEAST_TURN + slack / 2 <= -turn * side <= MOST_TURN - slack:
            return f"has its slots turned {turn:.0f} degrees, the wrist is close to its limit"
        if not NEAR_FAR[0] + slack <= r <= NEAR_FAR[1] - slack:
            return "is too close to the base" if r < 190 else "is too far from the base"
        if abs(b) > WIDEST - slack:
            return "is too far to the side"
        return self._in_a_bad_spot(view, xy, yaw, slack, fussy)

    def _in_a_bad_spot(self, view: BoxView, xy, yaw: float, slack: float = 0.0, fussy: bool = True) -> str:
        """What is around that place: whether the arm would hide the box there or touch it when unfolding, or something else is in the way. An empty string if it is fine."""
        if fussy and any(self._in_the_way(replace(view, xy_mm=xy + [0.0, d], yaw_deg=yaw)) for d in (-6.0 - slack, 6.0 + slack)):
            return "is right in front of the folded gripper"
        l, w, _ = self.geo.box
        x, y = (v.ravel() for v in np.meshgrid((-l / 2, 0, l / 2), (-w / 2, 0, w / 2)))
        a = np.radians(yaw)
        edge = np.c_[xy[0] + np.cos(a) * x - np.sin(a) * y, xy[1] + np.sin(a) * x + np.cos(a) * y]

        def hidden(area):
            return max(cv2.pointPolygonTest(np.array(area, np.float32), (float(p[0]), float(p[1])), True) for p in edge) > -4 - slack / 2

        if fussy and hidden(self.robot.rig["arm_shadow_mm"]):
            return "is hidden by the folded arm, so it could not be seen after a rest"
        r = self.robot.rig["arm"]["ready_radius_mm"]
        if all(hidden(self.shadow(away)) or self._gap_on_way(xy, at(r, away)) < SWEEP for away in (self.away, -self.away)):        # either side will do, as long as one works
            return "would be hidden by the arm in photos, or something is in the arm's way aside"
        return "is right next to something else" if self._room(xy) < SPACE + slack / 2 else ""

    def _homes(self, view: BoxView, side: int):
        """Good places to drag the box to when gripping with the wrist turned towards side, one by one as (position, heading): roomiest first, and among equals the nearest.

        If side is not the first choice, the wrist at its limit can only turn the slot a little; turn that far, and drag again with the first choice next time.
        """
        best = self.task["wrist_sides"][0]
        for slack in (16.0, 12.0, 8.0, 5.0, None) if side == best else (1.0, None):         # the box drifts slowly while swapping: prefer places with room all round, to avoid dragging again and again
            out = []
            for b in np.arange(-38.0, 39.0, 2.0):
                for r in (HOME[0], HOME[0] + 8, HOME[0] - 8):
                    for turn in (HOME[1],) if side == best else (8.0, 6.0):
                        xy, yaw = at(r, b), b - best * turn
                        if not self._bad(view, xy, yaw, 1.0 if slack is None else slack, slack is not None):
                            out.append((float(np.hypot(*(xy - view.xy_mm))) + 0.5 * abs(r - HOME[0]), tuple(xy), yaw))
            for _, xy, yaw in sorted(out):
                near = view.yaw_deg + (yaw - view.yaw_deg + 90) % 180 - 90          # the box may head either way there: turn it the shorter way, or if the wrist cannot, the longer
                yield np.array(xy), near
                if abs(near - view.yaw_deg) > 45:
                    yield np.array(xy), near + (180 if near < view.yaw_deg else -180)

    def _nearest(self, view: BoxView, _side: int):
        """Where the box could stand for this one swap, headed as it is, straight in or out from here: the least move first."""
        r0, b = polar(view.xy_mm)
        for r in sorted(np.arange(NEAR_FAR[0], FAR_OUT[0] + 1.0, 5.0), key=lambda r: abs(r - r0)):
            try:
                for d in (SPARE, 0.0, -SPARE):
                    self.plan(replace(view, xy_mm=np.array(at(r + d, b))), other(view.bar))
            except SkillError:
                continue
            if not self._in_a_bad_spot(view, np.array(at(r, b)), view.yaw_deg, 4.0):
                yield np.array(at(r, b)), view.yaw_deg

    # ---- dragging the box ----
    def _handle(self, view: BoxView, side: int):
        """Grip only the bar, as a handle, with the wrist turned towards side. At the wrist limit it may be a few degrees off: closing the gripper turns the box with the fingers. Returns (grip point, closing direction, hover pose)."""
        robot, geo, f = self.robot, self.geo, self.feel
        xy = np.asarray(view.xy_mm, float) + leftward(view.yaw_deg) * geo.y(view.bar)
        for bend in (0.0, -3.0, 3.0, -6.0, 6.0, -9.0, 9.0):
            yaw = view.yaw_deg + 90 + bend
            try:
                hover = self._solve(xy, robot.travel, yaw, (-polar(xy)[1], 15, 45, 60, self._wrist_guess(side, xy, view.yaw_deg)), self.wide)
                low = self._line(hover, xy, robot.travel, geo.box[2] + f["above_mm"], yaw, self.wide)[-1]
                above = self._keep_elbow(xy, robot.travel - geo.box[2], yaw, low, self.wide)
                if hover[4] * side > -20 and self._to_base(self._keep_elbow(xy, f["above_mm"], yaw, above, self.wide)) >= NOOK[0]:
                    return xy, yaw, above
            except Unreachable:
                continue
        raise Unreachable("cannot reach the bar")

    def _tow(self, q, view: BoxView, to, to_yaw: float) -> list:
        """Joint path that, from posture q (bar already held, standing on the slot floor), drags the box to to and turns the slot to to_yaw. Swings about the base rather than going straight."""
        (r0, b0), (r1, b1), turn = polar(view.xy_mm), polar(to), to_yaw - view.yaw_deg
        off = self.kin.point(q, self.foot)[:2] - (np.asarray(view.xy_mm, float) + leftward(view.yaw_deg) * self.geo.y(view.bar))       # the box moves a few mm as the gripper closes
        jaw, height, first = self.kin.jaw_yaw_deg(q), self.geo.box[2] - self.geo.slot[2] + TOW_UP, self._room(view.xy_mm)
        n, path = int(np.ceil(max(abs(r1 - r0) / 4, abs(b1 - b0) / 57.3 * r1 / 4, abs(turn) / 3, 1))), []
        for s in np.linspace(0, 1, n + 1):
            box, yaw = at(r0 + s * (r1 - r0), b0 + s * (b1 - b0)), view.yaw_deg + s * turn
            if self._room(box) < min(first, SPACE) - 1:
                raise Unreachable("something is in the way")
            q = self._solve(box + leftward(yaw) * self.geo.y(view.bar) + (1 - s) * off, height, jaw + s * turn, q, self.foot)
            path.append(q)
        return path

    def drag(self, view: BoxView, once: bool = False) -> dict:
        """The box is badly placed or has drifted far: grip the bar standing in it as a handle, without pulling it out, drag the box to the nearest good place and let go. A new photo is needed afterwards.
        once: only one swap is wanted there, so drag it no farther than that needs and turn it only if it must be; else to where it also has room to drift.
        Beyond the upright hand it is fetched with the hand leaning, see fetch.py, if workspace.far_mm allows that."""
        if self.fetch.able() and self.far_out(view):
            return self._brought(view, self.fetch.bring(view))
        if self.robot.holding or view.bar is None:
            raise SkillError("unclear", view.note or "something is in the hand, cannot drag the box")
        geo, chosen, why = self.geo, None, "cannot reach the bar"
        self.foot = self.local - [0, 0, self.feel["above_mm"] + geo.slot[2]]           # plan with the usual grip first; after gripping use what it really is
        for places, side in [*((self._nearest, side) for side in self.task["wrist_sides"] if once), *((self._homes, side) for side in self.task["wrist_sides"])]:
            try:
                way = self._handle(view, side)
                low = self._keep_elbow(way[0], self.feel["above_mm"], way[1], way[2], self.wide)
            except Unreachable:
                continue
            why = "no suitable free space nearby, or something is in the way"
            for to, yaw in places(view, side):
                try:
                    self.robot.env.check(np.vstack([low, *self._thin(low, self._tow(low, view, to, yaw))]), geo.bar[1])
                    chosen = way, to, yaw
                    break
                except (Unreachable, SafetyError):
                    continue
            if chosen:
                break
        if not chosen and self.fetch.able():
            return self._brought(view, self.fetch.bring(view))
        if not chosen:
            raise SkillError("out_of_reach", f"the slot box is at ({view.xy_mm[0]:.0f}, {view.xy_mm[1]:.0f}) mm and cannot be dragged back: {why}" + ("" if self.fetch.able() else ". To let the hand lean out farther see the README, Reaching farther"))
        way, to, yaw = chosen
        self.say(f"holding the bar as a handle, dragging the box to ({to[0]:.0f}, {to[1]:.0f})" + (f", turning {yaw - view.yaw_deg:+.0f} degrees" if abs(yaw - view.yaw_deg) >= 1 else ""))
        self._grasp(view, view.bar, way)
        q = self._calm()
        tip = self._tip(q)
        self.foot = self.local - [0, 0, tip - geo.box[2] + geo.slot[2]]
        seat = Seat(self.kin.point(q, self.foot)[:2], self.kin.jaw_yaw_deg(q), tip, self._lean(q), leftward(view.yaw_deg))
        try:
            self._glide(self._tow(q, view, to, yaw), 3.5, TOW_SPEED)
        except (Unreachable, SafetyError) as exc:                       # nothing has moved, the bar is still properly in: just let go
            self._let_go()
            raise SkillError("path", f"no path for dragging the box: {exc}") from exc
        self._still_held("dragging the box")
        q = self._here()
        seat = replace(seat, xy=self.kin.point(q, self.foot)[:2], yaw_deg=self.kin.jaw_yaw_deg(q), left=leftward(yaw))
        self.seats = {view.bar: seat, other(view.bar): replace(seat, xy=seat.xy + seat.across * geo.pitch * (1 if other(view.bar) == "left" else -1))}
        self.sunk, self.seen, self.rock = [], [], []
        self._follow_slot(seat)
        self._release(view.bar)
        self.facing = yaw                                               # it was turned knowingly: the slots keep their names
        self.box, self.seats = replace(view, xy_mm=np.asarray(to, float), yaw_deg=yaw), {}
        return {"to_mm": np.round(to, 1).tolist(), "turn_deg": round(yaw - view.yaw_deg, 1)}

    def _brought(self, view: BoxView, done: dict) -> dict:
        """The leaning hand towed the box by its bar, or turned it where it stands: note about where it is now, so that the next photo can be taken without turning aside if it is seen past the arm."""
        yaw = view.yaw_deg if self.facing is None else self.facing
        xy = np.asarray(done["to_mm"], float) - leftward(yaw) * self.geo.y(view.bar or view.maybe or "left") if "to_mm" in done else view.xy_mm
        self.box, self.seats = replace(view, xy_mm=np.asarray(xy, float), yaw_deg=yaw), {}
        return done

    @staticmethod
    def _thin(q, path) -> list:
        """Fill in points between path points, for checking."""
        return list(densify(np.vstack([q, *path]))[1:])

    # ---- the bar twisted in the fingers, or did not go in ----
    def _tail(self) -> float:
        """With the bar held level, how far its bottom edge is below the fingertips, mm."""
        return float(self.local[2] - self.foot[2])

    def _spot(self, final: bool = False) -> tuple:
        """Free table space next to the box that fits the hand and the bar. Places that do not block folding the arm come first; otherwise, only for a temporary stop (not final), straight ahead is allowed too.
        Returns (position, closing direction, posture with the bar's bottom edge 3 cm above the table)."""
        (r0, b0), box = polar(self.where.xy_mm), np.asarray(self.where.xy_mm, float)
        side, tip, spots = 1 if self.robot._ref()[4] > 0 else -1, self._tail(), []
        for b in np.arange(-48.0, 49.0, 4.0):
            for r in (195.0, 180.0, 210.0):
                p = at(r, b)
                ahead = p[0] < START_SWEEP[0] + 25 and abs(p[1]) < START_SWEEP[1] + 25
                if np.hypot(*(p - box)) >= BESIDE and self._room(p) >= CLEAR and not (final and ahead):
                    if not any(self._sees_both(p, away) for away in (self.away, -self.away)):
                        continue                                                 # hidden whichever way the arm moves aside: a photo could not find it
                    near = min(self._gap_on_way(box, p), self._gap_on_way(p, at(self.robot.rig["arm"]["ready_radius_mm"], self.away))) < SWEEP
                    spots.append((200 * ahead + 100 * near + 120 * (abs(b) > 38) + abs(b - b0) * 3 + abs(r - r0) / 2, b, tuple(p)))         # photos measure places far to the side poorly
        for _, b, p in sorted(spots):
            yaw = b + 90 - 15 * side
            try:
                low = self._solve(p, tip + 0.5, yaw, (-b, 15, 45, 60, 70 * side), self.local)
                above = self._keep_elbow(p, 30.0 - self.geo.box[2], yaw, low)
                self._solve(p, self.robot.travel, yaw, above, self.local)
                if self._to_base(low) >= NOOK[0]:
                    return np.array(p), yaw, above
            except Unreachable:
                continue
        raise SkillError("crowded", "no free space nearby to put the bar")

    def _sees_both(self, p, away: float) -> bool:
        """Whether, with the arm moved aside towards away, both the box and the bar standing at p can be photographed."""
        return not self._hides(p, away, BAR_HALF) and not self._hides(self.where.xy_mm, away)

    def _down(self, yaw: float, xy, up: float, free: float, point=None) -> float:
        """Reach straight down, stop on touching anything, and return the fingertip height above the table where it stopped. up and free are mm above the box top.
        There is certainly nothing above free: stopping up there means a joint snagged in the air, so rise a bit and come down again, rising more each time."""
        for lift in (5.0, 8.0, 12.0, 0.0):
            self._slide(yaw, (xy, up), point=point, press=(self._rise(point), BUMP))
            if not lift or self._up(point=point) <= free:
                break
            self._slide(yaw, (xy, self._up(point=point) + lift), point=point)
        return self._tip()

    def _stand(self, final: bool = False) -> np.ndarray:
        """The bar has twisted in the fingers: take it to free table space, set it down gently, open a little so it stands up by itself, and leave. Returns roughly where it stands."""
        robot, desk = self.robot, 0.4 - self.geo.box[2]                          # desk: how far above the box top the bar's bottom edge is when it just touches the table
        self._raise_clear()
        p, yaw, above = self._spot(final)
        self._carry(lambda: robot._go([*self._approach(above, self.local), above], tol=NEAR_DEG))
        self._down(yaw, p, desk, desk + 15)                                      # the low end touches the table first: stop on contact. It is at most 14 mm lower than usual
        if self._up() > desk + 15:
            raise SkillError("blocked", "stopped half way while putting the bar down; not released")
        self.arm.comply()
        self.arm.grip(robot.gripper.pct(robot._gap() + LOOSEN), 0.4)             # holding the bar, the reading is 2-3 mm above its thickness, so add to the reading
        self.arm.idle(0.3)
        self._leave(yaw)
        self.stood = p
        return p

    def _raise_clear(self) -> None:
        """Lift the crooked bar straight up first: its low end is over a cm lower than usual, so lift more to clear the slot."""
        q = self._here()
        xy, up = self.kin.point(q, self.foot)[:2], self._up(q)
        if up < 22.0:
            self._slide(self.kin.jaw_yaw_deg(q), (xy, 22.0))

    def _leave(self, yaw: float) -> None:
        """Let go and leave the bar standing on the table: open the fingers, move a few mm towards the fixed finger, then lift, or it gets knocked over."""
        robot = self.robot
        self._open()
        robot.holding = None
        q = robot._ref()[:5]
        x, now, up = self.kin.pose(q)[1][:2, 0], self.kin.jaw_yaw_deg(q), self._up(q, self.local)
        clear = self.kin.point(q, self.local)[:2] - x / np.hypot(*x) * 0.6 * self.side_mm
        self._slide(now, (clear, up), (clear, up + 22.0), point=self.local)
        q = robot._ref()[:5]
        self._glide(robot._vertical(q, clear, self._tip(q), robot.travel, self.local, now, lean=self._lean(q)), speed=0.5)

    def find_bar(self, scene, near=None):
        """The bar standing on the table in the photo: (centre, heading of the long side), robot coordinates. near is roughly where it should be; without it, only a very good likeness counts. None if not seen.

        If it was very crooked it may land on its short end and stand upright, and would then stick out of the slot. If the photo looks more like that, treat it as not seen and do not insert it.
        """
        cam, (l, w, h), best = scene.cam, self.geo.bar, {}
        px = None if near is None else cam.project([[*cam.from_robot(near), 15.0]])[0]
        notes = len(scene.notes)
        for name, size in (("lengthwise", [l, w, h]), ("on end", [h, w, l])):
            shapes = [{"type": "box", "size_mm": size, "top_only": top} for top in (False, True)]
            best[name] = max(filter(None, (scene.find("white bar", {"colour": "white", "min_score": 0.5, "shape": shape}, near_px=px) for shape in shapes)), key=lambda f: f.score, default=None)
        del scene.notes[notes:]
        found, end = best["lengthwise"], best["on end"]
        if found is None or found.score < (0.85 if near is None else 0.7) or end is not None and end.score > found.score:
            return None
        xy = np.asarray(cam.to_robot(found.xy_mm), float)
        if len(self.before) and np.hypot(*(self.before - xy).T).min() < 14:
            return None
        return xy, found.yaw_deg + cam.turn_deg(found.xy_mm)

    def _pick_up(self, xy, along: float) -> None:
        """Pick up the bar standing on the table. along is the heading of its long side.

        In the end it must be held a few mm below its top face, as when taken out of the slot, or it cannot go back in. But gripping at the top straight away, a 2-3 mm error knocks it over,
        so first go low with the fingers wide, close once on its lower middle to straighten and centre it, then open a little, come up and grip.
        """
        robot, geo, f, chosen = self.robot, self.geo, self.feel, None
        tip, b, xy = f["above_mm"] + geo.slot[2], polar(xy)[1], np.asarray(xy, float)
        for bend in (0.0, -4.0, 4.0, -8.0, 8.0, -13.0, 13.0, -18.0, 18.0):       # a slanted grip is fine: standing on the table it turns square as the gripper closes
            wide = grasp_point(geo.bar[1], ROOMY)
            for side in self.task["wrist_sides"]:
                yaw = along + 90 + bend
                try:
                    low = self._solve(xy, GROUND, yaw, (-b, 15, 45, 60, 83 * side), wide)
                    above = self._keep_elbow(xy, GROUND + 38 - geo.box[2], yaw, low, wide)
                    self._solve(xy, robot.travel, yaw, above, wide)
                    if low[4] * side > 0 and self._to_base(low) >= NOOK[0]:
                        chosen = yaw, above, wide
                        break
                except Unreachable:
                    continue
            if chosen:
                break
        if not chosen:
            raise SkillError("out_of_reach", f"the bar stands at ({xy[0]:.0f}, {xy[1]:.0f}) mm and cannot be reached")
        yaw, above, wide = chosen
        self.arm.grip(robot.gripper.pct(geo.bar[1] + 2 * ROOMY))
        robot._go([*self._approach(above, wide), above], tol=NEAR_DEG)

        def fail(code, why):
            self.arm.grip(robot.gripper.pct(geo.bar[1] + 2 * ROOMY), 0.4)
            self._slide(yaw, (xy, 25.0), point=wide)
            raise SkillError(code, why)

        def close(what):
            self.arm.grip(0.0, 0.4)
            gap = robot._gap()
            if not geo.bar[1] - 3 < gap < geo.bar[1] + 5:
                fail("missed", f"gripping the bar on the table, {what}the fingers closed to {gap:.0f} mm apart, not caught")

        height = self._down(yaw, xy, GROUND - geo.box[2], geo.bar[2] + 4 - geo.box[2], wide)
        if height > GROUND + 5:
            fail("blocked", f"reaching for the bar on the table, the fingers stopped {height:.0f} mm above the table")
        close("at the low point ")
        self.arm.comply()
        self.arm.grip(robot.gripper.pct(robot._gap() + LOOSEN), 0.4)
        q = self._here()
        self._slide(self.kin.jaw_yaw_deg(q), (self.kin.point(q, self.local)[:2], tip - geo.box[2]), point=self.local)
        close("")
        self.arm.comply()
        q = self._calm()
        tip = self._tip(q)
        robot.holding = {"name": "white bar", "width_mm": geo.bar[1], "tip_mm": tip, "side_mm": f["side_mm"], "y_mm": 0.0}
        self.foot, self.stood = self.local - [0, 0, tip], None
        if len(self.clutter):                                                    # it is in the hand now; where it stood is empty
            self.clutter = self.clutter[np.hypot(*(self.clutter - xy).T) > 34]
        self._remember_bar(tip + geo.box[2] - geo.slot[2])

    def _remember_bar(self, height: float) -> None:
        """The bar has been gripped anew and sits differently in the wrist picture. While it stands on the table with only mat behind it, measure it again; if unclear, the wrist camera is not used this time."""
        self.bar = self.mark = None
        if self.eye is None:
            return
        still = self.arm.now()
        self.arm.idle(0.1)
        for _ in range(10):
            try:
                image, stamp = self.arm.frame("wrist")
            except (KeyError, OSError, RuntimeError, TimeoutError):
                return
            if stamp >= still:
                break
            self.arm.idle(0.03)
        else:
            return
        first = self.eye.held(height)
        r, t, clear = self.eye.fit(self.eye.paint(image), self.eye._top_lines(), *first, self.eye.fingers)
        off = first[0].T @ (t - first[1])
        if clear > SURE and abs(off[0]) < 12 and np.hypot(off[1], off[2]) < 5:
            self.bar, self.mark = (r, t), r @ [0.0, 0.0, -self.geo.bar[2]] + t

    def touch(self, view: BoxView, along: float = 0.0) -> bool:
        """The photo shows the bar in slot view.bar, but the hand has not felt it, and it may be resting crooked on top: close the gripper 6 mm above its top; only closing on nothing means it is fully in.
        along is how far (mm) along the slot to feel."""
        robot, geo, way = self.robot, self.geo, None
        for side in self.task["wrist_sides"]:
            try:
                way = self._handle(view, side)
                break
            except Unreachable:
                continue
        if way is None:
            raise SkillError("out_of_reach", "cannot reach the bar to feel whether it is fully in")
        xy, yaw, above = way
        self._open()
        robot._go([*self._approach(above, self.wide), above], tol=NEAR_DEG)
        xy = xy + along * np.array([np.cos(np.radians(view.yaw_deg)), np.sin(np.radians(view.yaw_deg))])
        self._slide(yaw, (xy, geo.proud + 6), point=self.wide, press=(self._rise(self.wide), BUMP))
        high = self._up(point=self.wide) > geo.proud + 9                         # it will not go down: it is pressing on the raised end
        self.arm.grip(robot.rig["gripper"]["closed_pct"], 0.5)
        seated = not high and robot._gap() < geo.bar[1] - 1.5
        self._open()
        self.left_at = xy, yaw
        self._slide(yaw, (xy, robot.travel - geo.box[2]), point=self.wide)
        return seated

    def _regrab(self) -> None:
        """The bar rests crooked on the slot: go back where it was let go and pick it up again. It leans a few mm sideways too, so go down with the fingers wider; it may have slid along the slot, so if nothing is caught, shift towards each end and retry."""
        robot, geo, f = self.robot, self.geo, self.feel
        if self.left_at is None:
            raise SkillError("lost", "do not know where the bar is")
        centre, yaw = self.left_at
        wrist, along, wide = 1 if robot._ref()[4] > 0 else -1, leftward(yaw), grasp_point(geo.bar[1], ROOMY)
        for off in (0.0, 9.0, -9.0, 15.0, -15.0):
            xy = centre + along * off
            try:
                hover = self._solve(xy, robot.travel, yaw, (-polar(xy)[1], 15, 45, 60, 83 * wrist), wide)
                low = self._line(hover, xy, robot.travel, geo.box[2] + f["above_mm"], yaw, wide)[-1]
                above = self._keep_elbow(xy, robot.travel - geo.box[2], yaw, low, wide)
            except Unreachable:
                continue
            self.arm.grip(robot.gripper.pct(geo.bar[1] + 2 * ROOMY), 0.4)
            robot._go([*self._approach(above, wide), above], tol=NEAR_DEG)
            height = self._slide(yaw, (xy, f["above_mm"]), point=wide, press=(self._rise(wide), BUMP))
            self.arm.grip(0.0, 0.4)
            gap = robot._gap()
            if geo.bar[1] - 3 < gap < geo.bar[1] + 5:
                self.arm.comply()
                robot.holding = {"name": "white bar", "width_mm": geo.bar[1], "tip_mm": height, "side_mm": f["side_mm"], "y_mm": 0.0}
                self.foot = self.local - [0, 0, f["above_mm"] + geo.slot[2]]
                return
            self.arm.grip(robot.gripper.pct(geo.bar[1] + 2 * ROOMY), 0.4)
            self._slide(yaw, (xy, robot.travel - geo.box[2]), point=wide)
        raise SkillError("lost", "went back for the bar and did not catch it")

    def rescue(self, side: str) -> dict:
        """The bar did not go in: it may be twisted in the hand, or resting crooked on slot side after release. Stand it on the table to straighten it, photograph it and the box, pick it up again and insert into side.

        Returns data on success, with the hand empty; if TRIES attempts fail, the bar is left standing on the table and SkillError("gave_up") is raised.
        """
        note, near = "", None
        for n in range(1, TRIES + 1):
            try:
                if near is None or self.robot.holding:
                    if not self.robot.holding:
                        self._regrab()
                    self.say(f"standing the bar on the table to level it, then inserting again (attempt {n})")
                    near = self._stand()
                return {**self.reinsert(side, near), "levelled": n}
            except (SkillError, SafetyError, Unreachable) as exc:
                note = str(exc)
                self.say(f"  {note}")
                if getattr(exc, "code", "") == "lost":
                    break
                if getattr(exc, "code", "") == "not_seated":
                    near = None                                                 # resting crooked on the slot again: pick it up first next time
        self.put_down()
        raise SkillError("gave_up", f"levelled and retried several times without success: {note}")

    def reinsert(self, side: str, near=None) -> dict:
        """With the bar standing on the table: take a photo to see where it and the box are, pick it up and insert it into side. near is roughly where it is."""
        if near is not None and self.where is not None and not self._sees_both(near, self.away) and self._sees_both(near, -self.away):
            self.away = -self.away
        geo, (scene, view) = self.geo, self.look()
        if view is None:
            raise SkillError("unclear", "the slot box is not seen clearly: " + "; ".join(scene.notes))
        bar = self.find_bar(scene, near)
        if bar is None:
            raise SkillError("lost", "no standing bar found on the table")
        self.sunk, self.seen, self.rock = [], [], []
        self._pick_up(*bar)
        q, left = self._calm(), leftward(view.yaw_deg)
        height, lean = self._tip(q) + geo.box[2] - geo.slot[2], self._lean(q)
        self.seats = {s: Seat(np.asarray(view.xy_mm, float) + left * geo.y(s), view.yaw_deg + 90, height, lean, left) for s in (side, other(side))}
        self._glide(self._way(self._here(), self.kin.jaw_yaw_deg(q), (self.kin.point(self._here(), self.foot)[:2], 5.0)), speed=0.4)
        self._over(self.seats[side])
        if not self._try(side):
            raise SkillError("not_in", "still did not go in")
        over = self._tip() - self.seats[side].height
        self._release(side)
        return {"to": side, "above_seat_mm": round(float(over), 1)}

    def _over(self, seat: Seat) -> None:
        """Carry the bar from elsewhere to right above the slot of seat."""
        robot, b, last = self.robot, polar(seat.xy)[1], None
        for side in self.task["wrist_sides"]:
            try:
                pose = self._solve(seat.xy, robot.travel, seat.yaw_deg, (-b, 15, 45, 60, 83 * side), self.local, seat.lean_deg)
                if pose[4] * side > 0:
                    self._carry(lambda: robot._go(self._approach(self._solve(seat.xy, robot.travel, seat.yaw_deg, pose, self.local, seat.lean_deg), self.local), tol=NEAR_DEG))
                    return
            except Unreachable as exc:
                last = exc
        raise last or Unreachable("cannot reach above the slot")

    def put_down(self) -> None:
        """Still holding the bar: stand it on free table space and let go. With no free space, lower it where it is and let go."""
        if not self.robot.holding:
            return
        try:
            self._stand(final=True)
        except (SkillError, SafetyError, Unreachable) as exc:
            self.say(f"  no room nearby ({exc}), putting it down where it is")
            if self.robot.holding:
                q = self._here()
                xy, yaw = self.kin.point(q, self.foot)[:2], self.kin.jaw_yaw_deg(q)
                try:
                    self._slide(yaw, (xy, 2.0), press=(self._rise(), BUMP))
                except (SafetyError, Unreachable):
                    pass
                self._open()
                self.robot.holding = None
                q = self.robot._ref()[:5]
                self.robot._go(self._line(q, self.kin.point(q, self.local)[:2], self._tip(q), self.robot.travel, yaw), 0.4)

    # ---- finishing ----
    def rest(self) -> bool:
        """Fold back to the rest position. If something in front would be touched while folding, stay aside and return False."""
        if self.robot.at_rest():
            return True
        if self.where is None or self._in_the_way(self.where) or self._ahead():
            self.say("something is in front that folding would touch, so the arm stays aside")
            self.aside()
            return False
        self.robot.rest()
        return True
