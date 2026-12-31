"""The motions for the ring task: grab a ring from the table, put it on the post and let it drop all the way down.

The hole and the post differ by only half a millimetre per side, finer than the hand can aim; and the base weighs only a
dozen grams and tilts at a touch. So instead of aiming, the hole is used to "scoop up" the post:
the ring is held tilted, its low side below the top of the post, and pulled outwards from the inner side while swaying
left and right; the low side of the hole acts like part of a cup and catches the post inside it. Then the ring is levelled
and lowered gently a little.
By then the post is usually pulled crooked and the ring will not go down; pulling back a little lets the post slowly stand
straight, and once straight the ring goes down.
Once the hole is on the post, do not press: open the fingers a little and the ring drops to the bottom on its own. The
arm's base only stands on the table, and pressing a bit hard lifts its front:
the readings then say the bottom is reached while the ring is stuck half way, crooked, and slipping in the fingers
(recorded on the real arm while putting on the tall ring, 2026-12-25).
When lowering stops there are two cases: the ring rests on top of the post, or it is already a few mm on and wedged by the
crooked post. In the first the fingers must not open; in the second the ring drops as soon as they do.
They are told apart by looking (checks.py): if the base has not lifted in the overhead picture, the readings are true; if
the ring has not tipped in the fingers in the wrist picture, its bottom is still level. With both true, and below the top
of the post, it is really on.
Whether it dropped is found by rising above the ring and closing on nothing: catching nothing means it is on. Otherwise
the ring is put back on the table, gripped again and, after a photo, tried again.
All heights are above the table.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .checks import base_shift, ring_kept
from .fetch import PostFetch
from .kinematics import FIXED_FACE_X, PAN_AXIS_X, TIP_Z, Unreachable, grasp_point
from .seek import Seek
from .rings import STRANGER, Parts, PartsView, look_at_parts, merged, not_mat, on_edge, strangers
from .safety import SafetyError, densify
from .skills import Robot, SkillError
from .vision import Scene
from .wrist import TurnedRing, WristCam, anchored, post_beside, ring_in_hand, ring_turned, standing_seen

BACK_OFF, OVER_TOP = (26.0, 20.0), 8.0         # not on and retrying above the post: back off only this far, after first rising OVER_TOP mm above the top of the post
STARTS, DOWN, END = (40.0, 30.0, 20.0), 15.0, -4.0      # the hole's low side starts 40 mm inside the post (nearer if no posture near the base), slants down as it goes, is in place 15 mm from the post, and pulls to 4 mm past it
                            # the hand may be 4-5 mm off front to back, hence margin at both ends. Lowering straight first then pulling fails: the elbow snags when changing direction and the edge rises just at the post
LEVEL_DEEP = 3.0            # how far (mm) the ring's bottom is below the top of the post once levelled. Too shallow, and a slightly high hand lets it come off and rest on top
                            # it must stop to look before starting, and after a rest the elbow snags first: start farther from the post and reach it once moving
SWEEP = 0.6                 # speed of the scoop, 1 is normal. It cannot be slow: at 5-6 deg/s the elbow stutters, the hand bobs 5 mm and the post slips off the edge of the hole;
                            # at twice the speed it is smooth (measured frame by frame over six real scoops on 2026-12-26; same in simulation with an equally stiff elbow)
TILTS = (1.0, 0.75, 0.5)    # near the base the hand cannot tilt that much; try smaller tilts in turn
BACK = 4.0                  # when on a little and wedged by the post, pull back this many mm and wait for the post to straighten
PECKS, PECK = 9, (np.arange(-4.0, 4.1, 1.0), np.arange(-4.0, 4.1, 1.0))       # ring resting on the post, not on: nudge at most this often; offsets (outwards, left) in mm to try, in the order chosen by seek.Seek
IN_A_BIT = 6.5              # already this far (mm) below the top at contact means wedged in the hole, not resting on top (readings run 5-6 mm low)
UNLOAD = 1.5                # rise this many mm while moving, so as not to press on the post
LEANING = 2.0               # ring stopped this far (mm) above the post top: the post is badly crooked (it stands higher then). Pushing would tip the base; lift and let it straighten
LIGHT = 0.2                 # most push while lowering, N·m (force x distance to the base's back edge); 0.8 N at 235 mm. At 0.5-0.7 the front of the base lifts
TAPPED = 4.0                # the most force when tapping the top of the ring with the fingertips (units: see motion.glide)
# downward motions meant to touch nothing go by feel (motion._Feel): if off, back up BACK_UP mm and retry slowly. A stop at about the same height again (< SAME lower, < HIGHER higher: the faster first pass reads lower) is a real contact;
# passing it and stopping elsewhere means a joint snagged by itself: carry on, at most STOPS times. A stop within LANDED mm of the end counts as arrived: back off OFF mm and do not press.
# 2026-12-27, real arm: a ring stuck on the post took it along; lowering to the table had no limit and pushed hard for 4 s. A first limit failed: the base lifts, joints keep going down, contact is not seen.
BACK_UP, SAME, HIGHER, STOPS, LANDED, OFF = 10.0, 2.5, 5.0, 7, 4.0, 1.5
NEARLY = 8.0                # slow down this many mm before the end
CLEAR_AIR = 20.0            # coming down from travel height nothing is in the first mm of this span, and just-started joints stop falsely: there, stop only on a clear hit
DEEPER = 8.0                # when testing "back off on contact", let the hand go this many mm below the table
FALL, CREEP, AGAIN = 45.0, 28.0, 28.0       # top descent speed (mm/s): usual / near a height that may be touched / passing it again after a stop. Slower, the joints stutter and false stops increase
FREE = 2.0                  # count at most this much force measured in the air. If it was pushing on something while measuring, the number is large, and as baseline it would mean no limit
AT_LEAST = 0.0              # if the force measured in the air is below the computed one, use the computed one: real slanted descents read ~3.5 low, and a limit from that would report contact on every lowering after levelling
STIFF = 0.21                # servo stiffness, N·m per degree
THREADED = 4.5              # base not lifted: the ring is on the post once the hole is this far (mm) below the top, and may be released. Readings are off 2-3 mm; margin included
PIERCED = 2.5               # with the ring crooked, it must be this much lower (mm) than "edge resting on the post" before the post counts as through the hole
DEEP = 6.5                  # with nothing touched, lower to this depth. All 63 real successes on 2026-12-26 reached 6.8+; the one released at 5.5 sat on a crooked post and rolled away
TOPPLES, SAFER = 20.0, 2.0  # a ring taller than TOPPLES mm, released wrongly, falls on its side and the arm cannot stand it up: go SAFER mm deeper first, and press flat before putting it back
BLIND = 6.0                 # when it cannot be told whether the base lifted, release only this far down and only if nothing was touched
UNSEEN, FURTHER = 9.5, 6.0  # without the wrist picture (camera broken) the ring counts as on only UNSEEN mm below the top; else lower FURTHER mm more. Resting on top, real readings are at most 6.4 low,
                            # with the camera the picture tells; without it only depth can. A ring really on can be lowered all the way
INWARD = 4.0                # without the wrist picture the post most likely pushes the inner half of the ring (17 times in simulation, 3-9 mm inside the hole centre): nudge from this far further in
FLIPPED = 25.0              # tipped this many degrees after the scoop: do not level and lower any more
ASIDE_STEP = 3.0            # the ring got tipped; next time move this many mm towards the raised side: whichever side rose is where the post pushes
LEVEL, TURNED, SLID = 10.0, 14.0, 4.5       # ring angle from the wrist picture: within LEVEL degrees not tipped, over TURNED tipped; slid up SLID mm or more is bad too. Real: within 5 deg when fine, 23 when tipped
MATCH = 0.35                # the outline must match at least this much for the measured angle to count
BESIDE, UNSURE = 9.0, 6.8   # measured once before release: post over BESIDE mm from the hole centre means outside the ring, do not release; if not yet DEEP, do not release above UNSURE.
                            # all 63 real successes were within 6.1; the one failure was 7.6 and only 5.5 deep. With parts 3% off in size, successes also measure 7-9
NUDGE = 5.0                 # did not drop: with the fingers loosely caging the ring, push this many mm in and out to knock a wedged ring straight
CAGE = 2.5                  # gap (mm) between each finger and the ring when opening: it can drop but cannot fall over
ABOVE = 6.0                 # for the test pinch the fingertips are this many mm above where the ring lands
SHUT = 7.0                  # the test pinch closes this many mm narrower than the ring. If it gets there, the hand is empty and the ring went down
HELD = 4.5                  # a reading less than this many mm under the ring width means still holding it. Real arm holding 29 mm reads 26.6 (2026-12-25), 2.4 low
TOO_HOT = 55                # if the servos get this hot while trying one ring, stop trying for now
ROUNDS = 10                 # if not on, retry in place above the post, at most this many times
SURE, NEARBY = 0.6, 9.0     # trust the wrist picture only if the outline matches this well and is within NEARBY mm of where the photo said
AGREE, CROWD = 6.0, 50.0    # before grabbing, move to the wrist camera's position only if within AGREE mm of the photo's (or of what that camera usually reads, see _over); with other things within CROWD mm, half that
SQUARE = 2.0                # before closing on a ring, turn the pan if the joint readings put the hand more than this (mm) to one side of it
SPOT_ON = 0.8               # once aimed, go down only when the hand (by joint readings) is this close (mm) to where it should be. Stiff joints often stop 1 degree off: 3 mm at 200 mm
TIGHT = (0.4,)              # regrip once when the scoop reaches here (0-1): about a second before touching the post; the gripper holds full force only 1.6 s, see motion.Executor.regrip
SCOOP = 14.0                # the scoop is fast and the measured force noisy; the limit is relaxed to this
SMOOTH, PLAIN = 0.2, 0.1    # if the wrist picture cannot see the ring well, on only if force < SMOOTH (real failures 2026-12-27: 0.6, 0.8, 1.4; successes < -1); a flat ring tipped only if PLAIN clearer
EASY, FREELY = 1.5, 0.5     # force over the last mm of lowering (motion.glide units, ~0.16 N). With the post in the hole there is no resistance: 95% of 81 real successes < -0.4, all 207 simulated < -0.6;
                            # pushing against something gives 1.9+. Over EASY it is not on; under FREELY the ring cannot have slid in the fingers, even if the picture says so
GONE = 6.5                  # after scooping and levelling, hole centre this far (mm) left or right of the post means not caught: do not lower, back off and retry
DOUBT, CLOSE_BY, FULL = 7.0, 4.5, 8.8       # after scooping, hole over DOUBT mm outwards of the post foot: slid off the top or really caught (they overlap). Below FULL depth, release only if the post is within CLOSE_BY mm
                            # recheck the same ring like this at most twice, so as not to keep refusing to release a ring that is in fact on
LEARN, RECENT = 2.0, 15     # the wrist camera has a fixed left-right bias of a mm or two, measured at each success. Discounted at first (as LEARN extra zeros), only the last RECENT used
CROOKED = 7.0               # a ring crooked more than this in the fingers (degrees) is first flattened on the table
# when the wrist picture is unclear and it must move aside to photograph again: offsets to the left in turn; if it hit the post top last time, how much deeper
OVER = 14.0                 # pass at least this high above the post. Stiff joints: moving fast, the hand runs well below the command
ASIDE = ((60.0, 150.0), (-60.0, 150.0), (68.0, 185.0), (-68.0, 185.0))        # where the arm moves aside for photos: direction (degrees) and distance from the axis (mm)
AHEAD = (0.0, 150.0)        # the ready pose, straight ahead: on the way to wherever comes next, if it hides none of the parts
FINGER = (17.0, 11.0)       # how far the fingers reach out along the closing direction, and their half width (mm), to judge whether they would hit neighbours
# lifting from rest or folding back, the arm sweeps low: this far straight ahead and this far each side (mm). Edges of objects must not enter either
START_SWEEP = (226.0, 24.0)
TALL_SWEEP = (250.0, 30.0)      # with the tall ring on too it is higher: stay farther


def remember(robot: Robot, path) -> None:
    """Real arm: how far left or right the wrist camera is off, as learned, is kept at path and used again next time."""
    robot.learned_file = Path(path)
    robot.learned = [float(v) for v in json.loads(robot.learned_file.read_text(encoding="utf-8"))["left_mm"]] if robot.learned_file.exists() else []


def _is_real(arm) -> bool:
    try:
        return bool(arm.info()["real"])
    except (AttributeError, KeyError, TypeError):
        return False                                                # simulation uses the executor directly, which has no info


class Stacker:
    def __init__(self, robot: Robot, task: dict, say=lambda *_: None):
        self.robot, self.arm, self.kin = robot, robot.arm, robot.kin
        self.task, self.feel, self.say = task, task["feel"], say
        self.parts = Parts.from_task(task) if "peg" in task else None              # only the motions are borrowed; when moving other things there is no post or rings, see anything.Mover
        last = self.parts.order[-1] if self.parts else None
        self.high = max(robot.travel, self.parts.top + OVER, self.parts.level(last) + self.parts.rings[last].height + OVER) if self.parts else float(self.feel["travel_mm"])        # fingertips travel this high with an empty hand, clear of a full stack
        robot.travel = self.high        # changes to the height of the ring's bottom when holding a ring, see pick and _release
        self.reached = np.inf                   # how high the hand really travels coming over (far out it cannot reach high)
        self.fetch = PostFetch(self) if self.parts else None         # brings the post in from beyond the upright hand
        self.held, self.turn = None, 0.0        # centre of the ring's bottom on the hand; how far the wrist is turned beyond "fingers inside and outside"
        self.view: PartsView | None = None
        self.strange = robot.__dict__.setdefault("strange", [])      # where other things on the table are, see rings.strangers. Stays with the robot for the next round
        self.ground = None              # photo taken while holding a ring, to find free space to put it back
        self.felt = None                # the rings the hand has felt going on, bottom to top
        self.keep = lambda image: None  # every photo is handed to it to be saved
        self.ahead = False              # the last photo was taken from straight ahead, see aside
        self.fresh = False              # the arm has not moved since the photo, so what was seen still holds
        self.expect = None              # to check on the way to the next ring: which rings should be on the post, see _glance
        eye = robot.rig["cameras"]["wrist"].get("hand_eye")
        self.wrist = WristCam(eye) if eye else None                                 # for looking at the ring in the hand
        self.anchor = None          # self.wrist as it sees the ring now in the hand, see took and inhand
        self.down = WristCam({**eye, **robot.table.wrist}) if eye else None         # for looking at things on the table, see table.Table
        judged = self.wrist and _is_real(self.arm) and robot.rig["cameras"]["wrist"].get("turned_classifier")
        self.judge = TurnedRing() if judged else None        # on the real arm, for whether the flat ring has tipped (see config/rig.yaml)
        self.gripped = None             # wrist picture when the ring was just gripped and level; later ones are compared with it; once measured, replaced by (degrees tipped, mm slid)
        self.seen = None                # the last clearly seen ring: (wrist picture, sideways offset, slid, tipped)
        self.log = []                   # the numbers of each attempt on the last ring
        self.credit = {}                # for each ring, which tries in which memories the last "on" was recorded as, to correct them if the photo disagrees, see disown
        self.learned = robot.__dict__.setdefault("learned", [])      # at each success, how far left of the truth (mm) the wrist camera saw the post. Stays with the robot; the real arm saves it too
        self.tilt = None                # from the last look at the wrist picture: the held ring (degrees tipped, mm slid, mm off sideways)
        self.falls = []                 # every lowering of this attempt: from where to where, and the force along the way
        self.stops = []                 # how often going down stopped, where, and whether something was really touched, see _run
        self.journal = None             # given a file name, every descent appends a line there, see _note

    # ---- helpers ----
    @property
    def inhand(self) -> WristCam | None:
        """The wrist camera for looking at the ring in the hand."""
        return self.anchor or self.wrist

    def _q(self):
        return np.array(self.arm.state()["measured"][:5], float)

    @staticmethod
    def _out(xy):
        """Unit vector from the base axis towards xy, and the unit vector to its left."""
        v = np.asarray(xy, float)[:2] - [PAN_AXIS_X, 0]
        v = v / np.hypot(*v)
        return v, np.array([-v[1], v[0]])

    def _reach(self, xy, height, local, lean=0.0, seed=None, turn=None):
        """Joint angles with the fingers inside and outside. local is the point of the hand to bring to xy, lean how many degrees the fingertips lean outwards, turn how much further the wrist turns (the current value if not given)."""
        out, _ = self._out(xy)
        b, turn = float(np.degrees(np.arctan2(out[1], out[0]))), self.turn if turn is None else turn
        return self.robot._solve(xy, height, local, b + turn, seed_deg=(-b, 15, 45, 60, turn) if seed is None else seed, near=True, lean_deg=lean, max_tilt_deg=6.0)

    def _line(self, q, xy, h_from, h_to, local, turn=None):
        """Straight up and down right above xy."""
        path = []
        for h in np.linspace(h_from, h_to, max(2, int(abs(h_to - h_from) / 5) + 1))[1:]:
            q = self._reach(xy, h, local, seed=q, turn=turn)
            path.append(q)
        return path

    def _glide(self, path, speed=None, firm=3.5, press=None, mind=(), soft=False, tight=()):
        self.fresh, path = False, densify(np.vstack([self.robot._ref()[:5], np.atleast_2d(path)]))
        self.robot.env.check(path, self.robot._gap(), moving=True)
        return self._run(path, speed or self.feel["speed"], firm, press, mind, soft=soft, tight=tight)

    def _run(self, path, speed, firm=3.5, press=None, mind=(), landing=False, soft=False, tight=()):
        """Follow a path whose first posture is the current one. Going down it feels its way and returns contact only on really touching something; the hand has then backed off a little and is not pressing.
        mind lists heights above the table where something may be: go slower near them. landing is a path meant to touch the table: stop only on a hard hit and do not retry.
        press is the limit a path meant to touch something brings along, see motion.glide; with soft too, back off OFF mm on contact and do not retry."""
        local = self.held if self.robot.holding else grasp_point(0.0)
        x, y, high = np.array([self.kin.point(q, local) for q in path]).T
        if press and not soft or np.max(np.maximum.accumulate(high) - high) < 3.0:
            return self.arm.glide(path[1:], speed, firm, press, None, tight)
        desk, some = float(self.robot.env.surface.z(x[-1], y[-1])), np.unique(np.r_[0:len(path):3, len(path) - 1])
        high = high - desk
        level, feel = high[some], (path[some], np.array([self._pushes(path[i], local) for i in some]))
        if press:
            return self.arm.glide(path[1:], speed, firm, press, (*feel, None, 1.0, (999.0, OFF, OFF)))
        rest = (3.0, (999.0, OFF, OFF)) if landing else (1.0, (LANDED, OFF, BACK_UP))
        above = min(self.robot.travel if self.robot.holding else self.high, self.reached)
        sure = max([high[0] - CLEAR_AIR, *[h + 5.0 for h in mind]]) if high[0] > above - 6.0 else high[0] - 4.0           # certainly nothing above this
        slow = (level < high[-1] + NEARLY) | np.any([np.abs(level - h - 3.0) < 7.0 for h in [*mind, -99.0]], 0)
        done, stops = self.arm.glide(path[1:], speed, firm, None, (*feel, np.where(slow, CREEP, FALL), *rest, sure - high[-1])), []
        tracks = [done.trace]
        while done.status == "contact":
            z = float(self.kin.point(done.felt_deg, local)[2]) - desk
            real = any(-SAME < z - s < HIGHER for s in stops) or len(stops) == STOPS - 1
            stops.append(z)
            if real or landing or z - high[-1] < LANDED:
                break
            k = int(np.abs(path - self._q()).max(1).argmin())
            done = self.arm.glide(path[k + 1:], speed, firm, None, (*feel, np.where((level > z - 6.0) & (level < z + BACK_UP + 2.0), AGAIN, FALL), *rest, min(z + 6.0, sure) - high[-1]))
            tracks.append(done.trace)
        if stops:
            self.stops.append({"at_mm": np.round(stops, 1).tolist(), "end_mm": round(float(high[-1]), 1), "real": done.status == "contact"})
        self._note({"from_mm": round(float(high.max()), 1), "end_mm": round(float(high[-1]), 1), "status": done.status, "stops": np.round(stops, 1).tolist(), "tracks": tracks})
        return done

    def _note(self, one: dict) -> None:
        """One line per descent: from what height to what height, where it stopped, and per cycle [mm above the end, degrees behind]. Used to check on the real arm whether the thresholds are right."""
        if self.journal:
            with open(self.journal, "a", encoding="utf-8") as f:
                f.write(json.dumps({"at": round(self.arm.now(), 2), "deg": np.round(self._q(), 1).tolist(), **one}, ensure_ascii=False) + "\n")

    def _pushes(self, q, local) -> np.ndarray:
        """At this posture, how far (mm) the point local of the hand moves in three directions for 1 degree of each joint: up tilted inwards, straight up, up tilted outwards. Friction can be up to sixty percent of the push."""
        out, moves = self._out(self.kin.point(q, local))[0], np.array([self.kin.point(q + d, local) - self.kin.point(q - d, local) for d in np.eye(5) / 2])
        return np.array([moves[:, 2] + k * moves[:, :2] @ out for k in (-0.6, 0.0, 0.6)])

    def _travel(self, path):
        """A big move in the air. More follows, so arriving roughly is enough; no need to wait for the joints to settle."""
        self.fresh = False
        return self.robot._go(path, tol=2.5)

    def _bottom(self) -> np.ndarray:
        """Where the centre of the ring's bottom is now (x, y, height above the table), by the readings."""
        x, y, z = self.kin.point(self._q(), self.held)
        return np.array([x, y, z - float(self.robot.env.surface.z(x, y))])

    def _name(self) -> str:
        return self.parts.names[self.robot.holding["name"]]

    # ---- photos ----
    def _shadow(self, bearing: float, radius: float):
        """The table hidden with the arm here, plus the base: the two patches measured from real photos (fingertips 60 degrees left/right, 150 mm from the axis), rotated and stretched for other angles and distances.
        Without measurements the straight-ahead shadow of the folded arm is rotated with the hand, which is much bigger."""
        a, real = np.radians(bearing), self.robot.rig.get("aside_shadow_mm")
        if (bearing, radius) == AHEAD:
            return np.array(self.robot.rig["arm_shadow_mm"], np.float32)
        if real:
            side = 1 if bearing > 0 else -1
            more, arm = a - side * np.radians(60.0), np.array(real["left" if side > 0 else "right"], float) - [PAN_AXIS_X, 0]
            arm = arm @ np.array([[np.cos(more), np.sin(more)], [-np.sin(more), np.cos(more)]])
            far = np.hypot(*arm.T)[:, None]
            arm = arm * (1 + np.where(far > 100, radius - 150.0, 0.0) / far) + [PAN_AXIS_X, 0]
            base, out = np.array(real["base"], float)[::-side], -40.0                    # the base and arm patches join into one polygon outside the picture (x = out)
            ends = lambda p: np.vstack([[out, p[0, 1]], p, [out, p[-1, 1]]])
            return np.vstack([ends(base), ends(arm if (arm[0, 1] - arm[-1, 1]) * side < 0 else arm[::-1])]).astype(np.float32)
        far, turn = self.robot.rig["arm"]["ready_radius_mm"], np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        arm = np.array(self.robot.rig["arm_shadow_mm"], float) - [PAN_AXIS_X, 0]
        arm[arm[:, 0] > 100, 0] += radius - far
        arm = arm @ turn + [PAN_AXIS_X, 0]
        return cv2.convexHull(np.vstack([arm, [[0, -75], [110, -75], [110, 75], [0, 75]]]).astype(np.float32)).reshape(-1, 2)

    def _known(self) -> list:
        """Positions of the parts already known."""
        v = self.view
        return [] if v is None else [*v.rings.values(), *([v.peg] if v.peg is not None else [])]

    def clear_views(self, places, spots=ASIDE) -> list:
        """The spots where the arm does not hide any of places."""
        return [s for s in spots if all(cv2.pointPolygonTest(self._shadow(*s), (float(p[0]), float(p[1])), True) < -28 for p in places)]

    def aside(self, other_side: bool = False, spots=None):
        """Move the arm out of the way for a photo; returns the hidden table. Straight ahead if it is known where all the parts are and that hides none; otherwise to the side that hides no part and turns least.
        With spots, only among those. From rest, first rise properly straight ahead, then turn."""
        robot = self.robot
        local = self.held if robot.holding else grasp_point(30)
        now = -float(robot._ref()[0])
        self.ahead = not (spots or other_side or robot.holding or robot.at_rest()) and self.view is not None and self.view.whole(self.parts) and bool(self.clear_views(self._known(), (AHEAD,)))
        spots = [AHEAD] if self.ahead else spots or ([s for s in ASIDE if s[0] * now < 0] if other_side else self.clear_views(self._known()))
        if robot.at_rest():
            self._travel(robot.ready_pose(local))
        for straighten in (False, True):
            if straighten:                          # swinging round with the wrist turned, the fingers may brush the workspace edge: straighten in place first
                here = self.kin.point(robot._ref()[:5], local)[:2]
                self._travel([self._reach(here, robot.travel, local, turn=0.0)])
            for b, r in sorted(spots or ASIDE, key=lambda s: abs(s[0] - now)):
                a = np.radians(b)
                pose = robot._solve((PAN_AXIS_X + r * np.cos(a), r * np.sin(a)), robot.travel, local, b, seed_deg=(-b, 15, 45, 60, 0))
                try:
                    if np.abs(robot._ref()[:5] - pose).max() > 1.0:
                        self._travel(robot._hover_path(pose, local))
                    return self._shadow(b, r)
                except SafetyError as exc:
                    failed = exc
        raise failed

    def snap(self, hidden):
        """Take a photo. hidden is the table the arm hides."""
        scene = self.robot.snap(hidden)
        self.keep(scene.image)
        return scene

    def look(self, home: bool = False):
        """Take a photo with the arm hiding no part; returns (photo, what was seen).

        At rest, shoot as it is; it counts only if all is clear and raising the hand sweeps nothing. Otherwise the arm does not move and the view is None, with the reason in the photo's notes.
        home says nothing is left to do but this check: fold the arm straight away and look from there, instead of swinging it aside first and folding afterwards.
        """
        robot, start = self.robot, self.robot.at_rest()
        if home and not start and not robot.holding:
            self._fold_away()
        aside = not robot.at_rest()
        if not aside:
            scene = self.snap(robot.rig["arm_shadow_mm"])
            view = look_at_parts(scene, self.parts, self.felt)
            low = self._in_the_way(view)
            if view.whole(self.parts):                              # only the ring order is wrong: positions are still known, so do not hide them when moving aside
                self.view = view
            if start and (low or view.note):
                scene.notes.append(f"in front of the folded gripper: {', '.join(low)}. Raising the hand would hit it; please move it a few cm left or right" if low else f"{view.note}. It may be hidden by the folded arm; please move it to where it can be seen")
                return scene, None
            from .upright import can_rise                           # not at the top: upright builds on this module
            aside = bool(view.note) and can_rise(self, scene)       # just folded and it does not look finished: another look from the side, if the hand can rise
        if aside:
            scene = self.snap(self.aside())
            view = look_at_parts(scene, self.parts, self.felt)
            if view.note and not robot.holding:                     # the arm may just have been hiding it; look from the other side
                other = self.snap(self.aside(other_side=True))
                again = look_at_parts(other, self.parts, self.felt)
                if not again.note or again.whole(self.parts) and not view.whole(self.parts):        # one that recognised everything, only with the order wrong, is also more trustworthy than one that missed something
                    scene, view = other, again
                elif (both := merged(view, again, self.parts)) is not None:         # something hidden on each side: put the two photos together
                    view = both
            for _ in range(2):
                if robot.holding or not view.note or not self._push_flat(scene, view):
                    break
                scene = self.snap(self.aside())
                view = look_at_parts(scene, self.parts, self.felt)
        if view.whole(self.parts) and not robot.holding and not (aside and self.ahead):            # with all three recognised, the rest is other things. Do not update otherwise, or fallen parts would be counted; nor from straight ahead, where a bit of the arm shows
            self._remember_strangers(scene, view)
        self.view, self.ground, self.fresh = view, scene if robot.holding else None, True
        return scene, view

    def _things(self, view: PartsView | None = None) -> list:
        """What stands on the table, for Robot.unfold: (x, y, radius, height)."""
        view, parts = view or self.view, self.parts
        out = [(*p, STRANGER, parts.top) for p in self.strange]
        if view is not None:
            out += [(*p, parts.rings[n].outer / 2, parts.rings[n].height) for n, p in view.rings.items()]
            if view.peg is not None:
                out.append((*view.peg, parts.base / 2, max([parts.top] + [parts.level(n) + parts.rings[n].height for n in view.on])))
        return out

    def _fold_away(self) -> None:
        """Fold the arm straight from above the post, if the camera sees all the parts past the folded arm and nothing is in the way. Otherwise it stays where it is."""
        if self.view is None or self.view.peg is None:
            return
        on, robot = tuple(self.felt or ()), self.robot
        seat = (self.log or [{}])[-1].get("seat_mm")
        now = PartsView(np.asarray(self.view.peg if seat is None else seat, float), on, {n: p for n, p in self.view.rings.items() if n not in on})
        hidden = np.array(robot.rig["arm_shadow_mm"], np.float32)
        spots = [(now.peg, self.parts.base / 2), *((p, self.parts.rings[n].outer / 2) for n, p in now.rings.items())]
        things = self._things(now)
        clear = robot.unfold(robot._ref()[:5], things) is not None or not self._in_the_way(now)
        if clear and all(cv2.pointPolygonTest(hidden, (float(p[0]), float(p[1])), True) < -r - 5 for p, r in spots):
            self.fresh = False
            robot.fold(things)

    def _remember_strangers(self, scene, view) -> None:
        """Note where other things on the table are. What the arm hides this time is kept as last seen; what is visible but gone has been taken away."""
        bodies = [(self.parts.loose(n), p) for n, p in view.rings.items()] + ([(self.parts.solids(view.on), view.peg)] if view.peg is not None else [])
        cam, now = scene.cam, strangers(scene, [p for _, p in bodies], bodies)
        h, w = scene.visible.shape

        def hidden(p):
            u, v = np.round(cam.project([[*cam.from_robot(p), 0.0]])[0]).astype(int)
            near = scene.visible[max(v - 25, 0):min(v + 26, h), max(u - 25, 0):min(u + 26, w)]
            return near.size == 0 or not near.all()

        self.strange[:] = now + [p for p in self.strange if hidden(p) and min([np.hypot(*(p - q)) for q in now] + [99.0]) > 8]

    def _strangers(self) -> list:
        """Other things on the table, as (position, radius)."""
        return [(p, STRANGER) for p in self.strange]

    def edge(self, scene, view: PartsView):
        """Whether the flat ring not found is standing on its edge like a coin. Returns (name, centre, axis direction, other things' positions), or None.
        Do not guess when other things are not all recognised either: the post may have fallen; upright.py handles that."""
        if view.peg is None or sum(n not in view.on and n not in view.rings for n in self.parts.order) != 1:
            return None
        others = [*view.rings.values(), *([view.peg] if view.peg is not None else []), *self.strange]
        for name in self.parts.order:
            ring = self.parts.rings[name]
            if ring.height <= TOPPLES and name not in view.on and name not in view.rings and (seen := on_edge(scene, ring, others)):
                return name, *seen, others
        return None

    def _push_flat(self, scene, view: PartsView) -> bool:
        """A ring released after tipping past ninety degrees stands on the table like a coin and cannot be grabbed. Fingers together, come from the side near its top and push it over. Returns whether it pushed."""
        found = self.edge(scene, view)
        return found is not None and self.push_flat(*found)

    def push_flat(self, name: str, xy, axis, others, again: int = 0) -> bool:
        """Push over the flat ring standing at xy; axis is its axis direction. again counts the pushes that failed so far: push lower and farther. Returns whether it pushed."""
        middle = np.asarray(xy, float)
        robot, ring, closed = self.robot, self.parts.rings[name], grasp_point(0.0)
        high, gap, label = max(0.72 - 0.14 * again, 0.44) * ring.outer, ring.height / 2 + FINGER[0] + 8, self.parts.names[name]
        end = 6.0 + 9.0 * min(again, 2)

        def room(a):                                                # how far the place it falls on is from other things; do not let it fall too far to the side
            to = xy + a * (ring.height + ring.outer) / 2
            return min([np.hypot(*(to - p)) for p in others] + [90.0]) - 4 * max(0.0, abs(np.degrees(np.arctan2(to[1], to[0] - PAN_AXIS_X))) - 40)

        ways = [(a, back, over) for over in (robot.travel, 50.0) for back in (0.0, 9.0) for a in sorted((axis, -axis), key=room, reverse=True)]
        for a, back, over in ways:                                  # too far to reach the middle: push from the near side; failing that, pass lower, a dozen mm above the ring is enough
            xy = middle - self._out(middle)[0] * back
            try:
                hover = self._reach(xy - a * gap, over, closed, turn=0.0)
                down = self._line(hover, xy - a * gap, over, high, closed, 0.0)
                path = [down[-1]]
                for s in np.linspace(0, 1, 16)[1:]:
                    path.append(self._reach(xy - a * gap + a * s * (gap + end), high, closed, seed=path[-1], turn=0.0))
                up = self._line(path[-1], xy + a * end, high, over, closed, 0.0)
                robot.env.check(densify(np.vstack([hover, *down, *path, *up])), 5.0)
                way = robot._hover_path(hover, closed)
                robot.env.check(densify(np.vstack([robot._ref()[:5], *way])), 5.0)
            except (Unreachable, SafetyError) as exc:
                failed = exc
                continue
            self.say(f"  the {label} is standing on its edge; pushing it over")
            self.arm.grip(robot.rig["gripper"]["closed_pct"])
            self._travel(way)
            self._glide(down, 0.8)
            self._glide(path[1:], 0.4)
            self._glide(up, 0.8)
            return True
        self.say(f"  the {label} is standing on its edge and the arm cannot reach to push it: {failed}")
        return False

    def _in_the_way(self, view: PartsView) -> list[str]:
        """Lifting from rest, or folding back, the arm sweeps low across the area straight ahead. Which things it would touch."""
        parts, full = self.parts, view.on == self.parts.order
        spots = [(parts.names[n], p, parts.rings[n].outer / 2, START_SWEEP) for n, p in view.rings.items()]
        spots += [("post", view.peg, parts.base / 2, TALL_SWEEP if full else START_SWEEP)] if view.peg is not None else []
        return [n for n, p, r, (far, half) in spots if p[0] - r < far and abs(p[1]) - r < half]

    def rest(self) -> bool:
        """Return to rest. If folding would hit something, do not: stay aside and return False."""
        if self.robot.at_rest():
            return True
        view = self.view if self.fresh else self.look()[1]
        low = self._in_the_way(view)
        if low or view.note:
            self.fresh = False          # someone will move things, so photograph again next time
            self.say(f"did not return to rest: {', '.join(low) + ' straight ahead would be hit while folding' if low else view.note}. Clear the table and run python -m gso101.service rest")
            return False
        self.robot.rest()
        return True

    # ---- put one ring on ----
    def stack(self, view: PartsView, name: str) -> dict:
        """Put the ring name from the table onto the post. Returns data on success; raises SkillError on failure, saying where the ring is now."""
        parts, start = self.parts, self.arm.now()
        if self.robot.holding:
            raise SkillError("holding", f"already holding the {self._name()}")
        self._check(view, name)
        view = self._bring_in(view, name)
        self.felt, turn = view.on, self.plan(view, name)
        self.pick(name, view.rings[name], turn)
        self.log = log = []
        home, label, peg, before, near, failed, seek = view.rings[name], parts.names[name], view.peg, None, False, [], self._seek(name)
        others = [*(p for n, p in view.rings.items() if n != name), *self.strange]
        for n in range(ROUNDS):
            if n and self._hottest() >= TOO_HOT:
                self.say(f"  a servo has reached {self._hottest()} degrees; not trying for now, putting it back on the table")
                break
            side, deep = seek.next(failed)
            try:
                state, seen = self.hang(peg, side, deep, before, 0.0, near)
            except (SafetyError, Unreachable) as exc:
                if near:                                            # cannot back off in place: lift high and come again
                    near = False
                    self._lift()
                    continue
                self.say(f"no path: {exc}")
                break
            log.append(seen)
            seek.add(side, deep, state == "on")
            if state == "on":
                self.credit[name] = [(seek, side, deep), *seen.pop("pecked", [])]
                self._learn(seen)
                self.felt = (*parts.order[:parts.order.index(name)], name)
                return {"ring": name, "tries": n + 1, "log": log, "seconds": round(self.arm.now() - start, 1)}
            self._still_held()
            failed.append((side, deep))
            if state == "stuck":                                    # stuck while scooping: probably too deep with the post under the ring's bottom face: do not try deeper either
                failed.append((side, deep + 1.5))
            if tip := self._lifted(seen):                           # the post pushed the ring crooked: whichever side rose is where the post is, so do not try the other side
                failed.append((side - 2.0 * np.sign(tip), deep))
            before, near = seen, seen.get("near", False)
            peg = np.asarray(seen.get("peg_mm", peg), float)        # if the post was dragged along, start next time from where it was just seen
            if n + 1 == ROUNDS:
                break
            why = {"blocked": "resting on top of the post", "turned": "the ring twisted in the fingers", "beside": "the post is not inside the ring", "jammed": "did not drop after opening", "stuck": "a joint got stuck", "missed": "did not catch the post"}[state]
            crooked = state in ("turned", "jammed") or abs(seen.get("turn_deg") or 0.0) > CROOKED
            self.say(f"  try {n + 1} did not go on ({why}), " + ("putting it down nearby to settle level, then trying again" if crooked else "trying another spot right here"))
            if crooked:
                near = False
                if not self._level(peg, home, others):              # nowhere to set it down, neither by the post nor where it came from
                    self._put_back(home)
            if self.robot.holding and "peg_mm" in seen:
                continue
            _, view = self.look()                                   # the wrist picture does not show the post, or the ring is back on the table: move aside and take a new overhead photo
            near = False
            if view.peg is None or not self.robot.holding and name not in view.rings:
                self.say(f"the new photo is not clear: {view.note}")
                break
            peg, before = view.peg, None
            if not self.robot.holding:
                home = view.rings[name]
                self.pick(name, home, self.plan(view, name))
        if self.robot.holding:
            self._put_back(home)
        raise SkillError("not_on", f"tried {len(log)} times without success; the {label} is back on the table")

    def _hottest(self) -> float:
        """Temperature of the hottest servo. Simulation has none: 0."""
        return max(getattr(self.arm, "health", dict)().get("temperature_c", {}).values(), default=0.0)

    def _seek(self, name: str) -> Seek:
        """The memory of tries for this ring. Stays with the robot; the real arm also saves it (next to wrist_learned.json) for next time."""
        all_ = self.robot.__dict__.setdefault("seek", {})
        if name not in all_:
            file = getattr(self.robot, "learned_file", None)
            file = file.with_name(f"seek_{name}.json") if file else None
            all_[name] = Seek(file, PECK, (1.5, 1.5)) if name.startswith("peck") else Seek(file)
        return all_[name]

    def disown(self, name: str) -> None:
        """Reported on but not in the photo: that try did not actually succeed, so correct the memory."""
        for memory, *where in self.credit.pop(name, []):
            memory.take_back(*where)

    def _learn(self, seen: dict) -> None:
        """Success: the hole is on the post now, so the joint readings give its true position. Compare with what the wrist camera saw before the scoop and note how far left or right that was off."""
        if "raw_mm" not in seen or "seat_mm" not in seen:
            return
        left = self._out(seen["seat_mm"])[1]
        off = float((np.array(seen["raw_mm"]) - seen["seat_mm"]) @ left)
        seen["learned_mm"] = [round(off, 2), round(self._bias(), 2)]
        if abs(off) < 6.0:
            self.learned.append(round(off, 2))
            if file := getattr(self.robot, "learned_file", None):
                file.write_text(json.dumps({"left_mm": self.learned[-2 * RECENT:]}, indent=1), encoding="utf-8")

    @staticmethod
    def _lifted(seen: dict) -> float:
        """How many degrees the ring tipped this time, by the last clear look. 0 if never clear; then try the next spot as usual."""
        if "turn_deg" in seen:
            return seen["turn_deg"]
        return next((f["turn_deg"] for f in reversed(seen.get("falls", [])) if f.get("match", 0) >= MATCH and abs(f["turn_deg"]) >= LEVEL), 0.0)

    def practice(self, view: PartsView, name: str, until: str):
        """Staged practice for the first times on the real arm: pick grabs it and puts it back; hover grabs it, holds it tilted above the inner side of the post for two seconds, then puts it back."""
        self._check(view, name)
        turn = self.plan(view, name)
        self.pick(name, view.rings[name], turn)
        try:
            if until == "hover":
                start, *_ = self._catch_path(name, view.peg, 0.0, 0.0)
                self._travel(self.robot._hover_path(start[0], self.held) + start)
                self.arm.idle(2.0)
                self.turn = 0.0
        except (SafetyError, Unreachable) as exc:
            self.say(f"no path: {exc}")
        self._put_back(view.rings[name])

    def touch_desk(self, view: PartsView, count: int = 6) -> list[dict]:
        """Try this on the real arm before first using a new "back off on contact": fingers together, at each of count empty spots go down twice. First to 4 mm above the table, where it should not stop; then DEEPER mm below the table, where it should back off on contact.
        Returns for each spot {xy, air: stopped by mistake in the air or not, felt_mm: height read at contact, ok}."""
        robot, closed, out = self.robot, grasp_point(0.0), []
        solid = [np.asarray(p, float) for p in [*view.rings.values(), *([view.peg] if view.peg is not None else []), *self.strange]]
        spots = [np.array([PAN_AXIS_X + r * np.cos(np.radians(b)), r * np.sin(np.radians(b))]) for r in (200, 150, 240, 175, 220) for b in (20, -20, 0, 40, -40)]         # near and far, left and right
        self.arm.grip(robot.rig["gripper"]["closed_pct"])
        for xy in spots:
            if len(out) == count:
                break
            if min([np.hypot(*(xy - q)) for q in solid] + [99.0]) < 48 or min([np.hypot(*(xy - d["xy"])) for d in out] + [99.0]) < 45:
                continue
            try:
                hover = self._reach(xy, robot.travel, closed, turn=0.0)
                down = self._line(hover, xy, robot.travel, 4.0, closed, 0.0)
                deep = self._line(down[-1], xy, 4.0, -DEEPER, closed, 0.0)
                self._travel(robot._hover_path(hover, closed))
            except (Unreachable, SafetyError):
                continue
            one = {"xy": np.round(xy).tolist(), "stops": []}
            for low in (down, [*down, *deep]):
                self.fresh, before = False, len(self.stops)
                path = densify(np.vstack([robot._ref()[:5], *low]))
                robot.env.check(path, robot._gap(), -DEEPER - 1.0)
                one["stops"].append([self._run(path, 0.8).status, *[s["at_mm"] for s in self.stops[before:]]])
                self._glide([hover], 0.6)
            (air, *_), (touch, *felt) = one["stops"]
            one.update(air=air, felt_mm=felt[-1][-1] if felt else None, ok=air == "done" and touch == "contact" and abs(felt[-1][-1]) < 5.0)
            out.append(one)
            self.say(f"  ({xy[0]:.0f}, {xy[1]:.0f}): in the air {'no stop' if air == 'done' else 'stopped by mistake'}; going further down " + (f"it backed off on contact, reading {one['felt_mm']:+.1f} mm" if touch == "contact" else "the contact with the table was not recognised"))
        return out

    def _check(self, view: PartsView, name: str):
        parts, label = self.parts, self.parts.names[name]
        if view.peg is None or name not in view.rings:
            raise SkillError("unclear", view.note or f"the {label} was not found")
        if name != parts.order[len(view.on)]:
            raise SkillError("order", f"the {parts.names[parts.order[len(view.on)]]} goes on next, not the {label}")

    def room(self, xy, radius, turn: float, others) -> float:
        """With the wrist turned turn degrees and the fingers open, going down at xy: how close (mm) the fingers come to neighbours, negative means they hit. others are (position, radius)."""
        (out, left), a = self._out(xy), np.radians(turn)
        across, along = out * np.cos(a) + left * np.sin(a), left * np.cos(a) - out * np.sin(a)
        reach, half = radius + self.feel["reach_mm"] + FINGER[0], FINGER[1]
        away = ((np.asarray(p, float) - xy, r) for p, r in others)
        return min((float(np.hypot(max(abs(d @ across) - reach, 0), max(abs(d @ along) - half, 0))) - r for d, r in away), default=99.0)

    def _turns(self, xy, radius, others) -> list[float]:
        """Wrist angles at which neither finger touches the neighbours, least turn first. others are (position, radius)."""
        return [t for t in (0.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0, 75.0, -75.0, 90.0, -90.0) if self.room(xy, radius, t, others) >= 3]

    def _bring_in(self, view: PartsView, name: str) -> PartsView:
        """A ring farther out than the upright hand can grab (with workspace.far_mm): bring it nearer and look again."""
        if name not in self.out_of_reach(view):
            return view
        try:
            self._put_nearer(view, name)
        except SkillError as exc:
            if exc.code == "crowded":
                return view                                      # planning says why
            raise
        view = self.look()[1]
        if view is None or name not in view.rings:
            raise SkillError("not_found", f"the {self.parts.names[name]} was not found after bringing it nearer")
        return view

    def _put_nearer(self, view: PartsView, name: str, keep_off=()) -> dict:
        """Take a ring with the hand leaning as far as needed and set it down where the upright hand can grab it, or, from very far out, half way there. keep_off are
        (position, radius) of places to leave free."""
        robot, ring, xy, label = self.robot, self.parts.rings[name], view.rings[name], self.parts.names[name]
        others = [(view.peg, self.parts.base / 2), *((p, self.parts.rings[n].outer / 2) for n, p in view.rings.items() if n != name), *self._strangers(), *keep_off]
        spec = {"shape": {"type": "cylinder", "diameter_mm": ring.outer, "height_mm": ring.height}, "grasp": {"width_mm": ring.outer, "tip_mm": self.feel["tip_mm"][name]}}
        away, failed = float(np.hypot(xy[0] - PAN_AXIS_X, xy[1])), SkillError("crowded", f"no free place in front of the arm for the {label}")
        spots = [p for p in [self._near_spot(name, xy, others), *self._half_way(name, xy, others)] if p is not None]
        self.say(f"  the {label} is {away / 10:.0f} cm out: bringing it nearer")
        if spots and robot.at_rest():
            robot.unfold_towards(xy, self._things(view))
        for spot in spots:
            try:
                robot._pick_at(label, spec, np.asarray(xy, float), [], None, onto=spot)
            except SkillError as exc:
                robot.travel, self.fresh = self.high, False
                if exc.code != "out_of_reach":
                    raise
                failed = exc                                    # with a lean that also gets there: try the next place
                continue
            try:
                robot.place(spot, 0.0, top_mm=ring.height)
            except SkillError:
                if robot.holding:                               # never stay stretched out with it: put it down as near as this lean allows
                    lean = robot.holding["lean"]
                    robot.place(np.asarray(xy, float), 0.0, top_mm=ring.height, lean=lean)
                raise
            finally:
                robot.travel, self.fresh = self.high, False
            self.view = PartsView(view.peg, view.on, {**view.rings, name: spot})                # so that moving aside for the next photo does not hide it
            return {"what": label, "to_mm": np.round(spot, 1).tolist()}
        raise failed

    def _half_way(self, name: str, xy, others) -> list:
        """Free places on the way in for a ring too far out to come all the way in one go: the hand keeps about the same lean while it holds something."""
        ring, away, out = self.parts.rings[name], float(np.hypot(xy[0] - PAN_AXIS_X, xy[1])), []
        bearing = float(np.degrees(np.arctan2(xy[1], xy[0] - PAN_AXIS_X)))
        for r in (280.0, 300.0, 260.0, 320.0):
            if r > away - 40.0:
                continue
            for off in (0.0, 12.0, -12.0, 24.0, -24.0, 36.0, -36.0, 50.0, -50.0):
                b = np.radians(np.clip(bearing + off, -60.0, 60.0))
                p = np.array([PAN_AXIS_X + r * np.cos(b), r * np.sin(b)])
                if all(np.hypot(*(p - q)) > ring.outer / 2 + size + 30.0 for q, size in others):
                    out.append(p)
                    break
        return out

    def bring_nearer(self, view: PartsView, far: list[str]) -> dict:
        """One of the things that stand too far for stacking (see out_of_reach) is brought nearer. Look again afterwards. Raises SkillError if none can.

        The post first: rings fetched before it would stand where it has to go. If a ring is in its way that goes aside, and whatever is moved while the post is still out there
        stays clear of its way."""
        usual, lane, blocking = ("crowded", "out_of_reach"), [], []
        failed = SkillError("out_of_reach", "nothing can be brought nearer")
        if "peg" in far:
            try:
                done = self.fetch.bring(view)
                self.fresh, self.view = False, PartsView(np.array(done["to_mm"]), view.on, view.rings)
                return done
            except SkillError as exc:
                if exc.code not in usual:
                    raise
                failed = exc
            lane, blocking = self.fetch.lane(view)
        order = [*blocking, *sorted((n for n in far if n != "peg" and n not in blocking), key=lambda n: float(np.hypot(*(view.rings[n] - [PAN_AXIS_X, 0]))))]
        for name in order:
            try:
                return self._put_nearer(view, name, lane)
            except SkillError as exc:
                if exc.code not in usual:
                    raise
                failed = exc
        raise failed

    def out_of_reach(self, view: PartsView, spare=(-6.0, 8.0)) -> list[str]:
        """What stands too far (or the post too close to the base) for stacking: "peg" or names of rings; empty if everything still to do can be reached. Only of use with
        workspace.far_mm: then such things can be fetched. spare: the post must also be in reach this many mm farther in and farther out, for each ring going on may push it a little."""
        robot, parts, held, far = self.robot, self.parts, self.held, []
        if robot.env.far <= robot.env.ws["radius_mm"][1]:
            return far
        left = [n for n in parts.order if n not in view.on]

        def reached(motion) -> bool:
            try:
                motion()
                return True
            except (Unreachable, SafetyError):
                return False
        try:
            view = PartsView(np.asarray(view.peg, float), view.on, view.rings)
            for name in left:
                if not any(reached(lambda: self.reach_down(name, view.rings[name], turn)) for turn in self._turns(view.rings[name], parts.rings[name].outer / 2, [])):
                    far.append(name)
            for name in left:
                self.held = np.array([FIXED_FACE_X + parts.rings[name].outer / 2, 0.0, TIP_Z - self.feel["tip_mm"][name]])
                spots = [(view.peg + d * self._out(view.peg)[0], side) for d in (0.0, *spare) for side in (-4.0, 4.0)]
                if not all(reached(lambda: self._gets_over(name, p, side)) for p, side in spots):
                    return ["peg", *far]
        finally:
            self.held = held
        return far

    def _gets_over(self, name: str, peg, side: float) -> None:
        """Whether the hand gets the ring (self.held says how it holds it) onto a post there. Raises Unreachable or SafetyError if not. Coming in, the ring travels above the top of the
        post: far out that is what fails first (2026-12-31, simulation: 26 cm out the scoop could be reached, the way to it not, and the ring had already been picked up)."""
        start, sweep, flat = self._catch_path(name, peg, side, 0.0)
        self.robot.env.check(densify(np.vstack([*start, *sweep, *flat])), self.parts.rings[name].outer)
        self.robot._solve(self.kin.point(start[0], self.held)[:2], self.parts.top + OVER, self.held, self.kin.jaw_yaw_deg(start[0]), seed_deg=start[0], near=True)
        self._reach(peg, self.parts.top + 4.0 - self.feel["tip_mm"][name], self.held + [CAGE, 0, 0], seed=start[0], turn=0.0)           # and with the fingers open up again, clear of the top

    def _near_spot(self, name: str, xy, others):
        """Free table space the upright hand can grab the ring from, towards the side it came from."""
        ring = self.parts.rings[name]
        bearing = float(np.clip(np.degrees(np.arctan2(xy[1], xy[0] - PAN_AXIS_X)), -35.0, 35.0))
        for r in (200.0, 220.0, 180.0, 160.0):
            for off in (0.0, 15.0, -15.0, 30.0, -30.0):
                b = np.radians(bearing + off)
                p = np.array([PAN_AXIS_X + r * np.cos(b), r * np.sin(b)])
                if not all(np.hypot(*(p - q)) > ring.outer / 2 + size + 30.0 for q, size in others) or 0.0 not in self._turns(p, ring.outer / 2, others):
                    continue
                try:
                    self.reach_down(name, p, 0.0)
                    return p
                except (Unreachable, SafetyError):
                    continue
        return None

    def plan(self, view: PartsView, name: str) -> float:
        """Work it out before moving: can it be grabbed, is the post in reach, is there room for the fingers. Returns how many degrees the wrist turns for the grab."""
        robot, parts, ring, xy, peg = self.robot, self.parts, self.parts.rings[name], view.rings[name], view.peg
        label = parts.names[name]
        for what, p in ((label, xy), ("post", peg)):
            if not robot.env.allows_target(*p):
                raise SkillError("out_of_reach", f"the {what} is at ({p[0]:.0f}, {p[1]:.0f}) mm, out of the arm's reach; please move it towards about 20 cm straight ahead")
        rest = [(p, parts.rings[n].outer / 2) for n, p in view.rings.items() if n != name] + self._strangers()
        if 0.0 not in self._turns(peg, ring.outer / 2, rest):
            raise SkillError("crowded", "something is too close to the post for the fingers; please keep it more than 5 cm away")
        turns, out = self._turns(xy, ring.outer / 2, rest + [(peg, parts.base / 2)]), self._out(xy)[0]
        tries = [(t, (0.0,)) for t in turns]
        if self.fetch.able():               # beside the base there is little room: rather a wrist angle that still works after the wrist camera has corrected the hand by a few mm
            tries = [(t, (0.0, 4.0, -4.0)) for t in turns] + tries
        for turn, off in tries:
            try:
                for d in off:
                    self.reach_down(name, xy + d * out, turn)
                break
            except (Unreachable, SafetyError):
                continue
        else:
            raise SkillError("crowded", f"no room for the fingers next to the {label}, or the arm cannot get into a posture; please keep it more than 5 cm from other things")
        self.held = np.array([FIXED_FACE_X + ring.outer / 2, 0.0, TIP_Z - self.feel["tip_mm"][name]])
        try:
            for side in (-4.0, 4.0):                        # retries shift left and right, which must be reachable too
                self._gets_over(name, peg, side)
        except (Unreachable, SafetyError) as exc:
            raise SkillError("out_of_reach", f"the post is at ({peg[0]:.0f}, {peg[1]:.0f}) mm and the arm cannot get into a posture at the height of its top; please move it towards about 20 cm straight ahead") from exc
        return turn

    def reach_down(self, name: str, xy, turn: float) -> tuple:
        """Postures for grabbing the ring from right above xy with open fingers: (above, the way down). Raises if unreachable or if it would touch the table."""
        robot, ring = self.robot, self.parts.rings[name]
        wide = grasp_point(ring.outer, self.feel["reach_mm"])
        hover = self._reach(xy, robot.travel, wide, turn=turn)
        down = self._to_grip(name, hover, xy, turn)
        robot.env.check(densify(np.vstack([hover, *down])), ring.outer + 2 * self.feel["reach_mm"])
        return hover, down

    def _to_grip(self, name: str, start, xy, turn: float) -> list:
        """Straight down from posture start, at travel height above xy, to where the ring is gripped.

        The fingertips end tip_mm above the table. The calibrated table is seldom quite level under the open fingers, and then
        one tip comes out lower than planned: by that much the hand stops higher. Without this the flat ring (tip_mm 3, the
        same as workspace.tip_min_mm) cannot be gripped at most wrist angles where the table is off level by one degree.
        """
        ring, tip = self.parts.rings[name], self.feel["tip_mm"][name]
        wide = grasp_point(ring.outer, self.feel["reach_mm"])
        down = self._line(start, xy, self.robot.travel, tip, wide, turn)
        short = tip - self.robot.env.heights(down[-1], ring.outer + 2 * self.feel["reach_mm"])[1]
        return down if short <= 0.2 else self._line(start, xy, self.robot.travel, tip + short, wide, turn)

    def _way(self, hover, local, turn: float, gap: float | None = None) -> list:
        """The way from here to hover. From rest straight there, rising and turning at once, if that keeps clear of everything; gap is how far the fingers will be open. With the wrist nearly at its limit, the usual way's estimated angles are off by a few degrees along it and the last bit goes out of range:
        then compute it piece by piece: go round farther out, turn the wrist there, then pull straight in."""
        robot, q, axis = self.robot, self.robot._ref()[:5], np.array([PAN_AXIS_X, 0.0])
        if robot.at_rest() and (straight := robot.unfold(hover, self._things(), gap)):
            return straight
        try:
            return robot._hover_path(hover, local)
        except Unreachable:
            if robot.at_rest() or robot.env.heights(q, robot._gap())[1] < robot.travel - 6:
                raise

        def polar(q):
            p = self.kin.point(q, local)[:2] - axis
            b = float(np.degrees(np.arctan2(p[1], p[0])))
            return np.array([b, np.hypot(*p), (self.kin.jaw_yaw_deg(q) - b + 90) % 180 - 90])

        here, end, path = polar(q), polar(hover), [q]
        for there in ([here[0], max(here[1], 190.0), here[2]], [end[0], max(end[1], 190.0), turn], [end[0], end[1], turn]):
            step = np.array(there) - here
            n = max(1, int(np.ceil(np.max(np.abs(step) / [5.0, 12.0, 10.0]))))
            for s in np.linspace(0, 1, n + 1)[1:]:
                b, r, t = here + s * step
                path.append(self._reach(axis + r * np.array([np.cos(np.radians(b)), np.sin(np.radians(b))]), robot.travel, local, seed=path[-1], turn=t))
            here = np.array(there)
        return path[1:]

    def pick(self, name: str, xy, turn: float = 0.0):
        robot, ring, tip, side = self.robot, self.parts.rings[name], self.feel["tip_mm"][name], self.feel["reach_mm"]
        xy, wide, label = np.asarray(xy, float), grasp_point(ring.outer, side), self.parts.names[name]
        hover, down = self.reach_down(name, xy, turn)
        open_wide = robot.gripper.pct(ring.outer + 2 * side)
        try:
            way = self._way(hover, wide, turn, ring.outer + 2 * side)
            try:
                robot.env.check(densify(np.vstack([robot._ref()[:5], *way])), ring.outer + 2 * side)
                late = False
            except SafetyError:                     # with the arm parked aside, opening the fingers fully would reach outside the workspace: open after getting there
                late = True
            if not late:
                self.arm.grip(open_wide)
            self._travel(way)
            if late:
                self.arm.grip(open_wide)
            xy, down = self._over(name, xy, turn, down)
        except (SafetyError, Unreachable) as exc:
            raise SkillError("path", f"no feasible path to above the {label}: {exc}") from exc
        self._glide(down, 0.8, mind=(ring.height,))
        height = robot.env.heights(self._q(), ring.outer)[1]
        if height < tip + 5:
            self._square_up(xy, wide)
            self.arm.grip(0.0, 0.5)
        gap = robot._gap()
        if height > tip + 5 or not ring.outer - 4 < gap < ring.outer + 6:
            self.arm.grip(robot.gripper.pct(ring.outer + 2 * side), 0.5)
            self.arm.comply()
            self._glide(self._line(robot._ref()[:5], xy, height, robot.travel, wide, turn), 0.5)
            raise SkillError("missed", f"the fingers stopped {height:.0f} mm above the table; they may be pressing on the {label}" if height > tip + 5 else f"the fingers closed to {gap:.0f} mm apart, did not catch the {label}")
        self.took(name, xy, turn)
        self._check_grip(xy)

    def _over(self, name: str, xy, turn: float, down) -> tuple:
        """Hand above the ring: look where it really is and move right above it before going down. A little off, and closing pops the ring out from between the fingertips. Returns (where the ring is, the way down)."""
        robot, ring = self.robot, self.parts.rings[name]
        expect = self.expect
        if expect is not None and self._glance() is False:
            raise SkillError("not_on", f"{', '.join(self.parts.names[n] for n in expect)} not actually on the post")
        # tools/check_wrist.py measures how far the wrist camera usually reads from the photo: a reading that fits that is as good as one that fits the photo
        usual = np.asarray(robot.table.report.get("wrist", {}).get("offset_mm", (0.0, 0.0)), float)
        wide, seen = grasp_point(ring.outer, self.feel["reach_mm"]), self._see(self.parts.loose(name), xy + usual)
        # next to another white thing the outlines join and the wrist picture can be mm off (7 mm on 2026-12-27, squeezing the ring away): if far from the photo, trust the photo
        near = min([float(np.hypot(*(np.asarray(p, float)[:2] - xy))) for p in [*self._known(), *(p for p, _ in self._strangers())] if np.hypot(*(np.asarray(p, float)[:2] - xy)) > 6] or [99.0])
        fits = seen is not None and min(np.hypot(*(seen - xy)), np.hypot(*(seen - xy - usual))) <= (AGREE if near > CROWD else AGREE / 2)
        spot = seen if fits else np.asarray(xy, float)
        try:
            self._home_in(spot, robot.travel, wide, 0.0, turn)
            line = self._to_grip(name, robot._ref()[:5], spot + self._short(spot, wide), turn)
            robot.env.check(densify(np.vstack([robot._ref()[:5], *line])), ring.outer + 2 * self.feel["reach_mm"])
            return spot, line
        except (Unreachable, SafetyError):                          # if it cannot move there, go as before
            return np.asarray(xy, float), down

    def _glance(self) -> bool | None:
        """The hand is above the next ring, from where the overhead camera usually sees the post: take a photo to check whether the post holds self.expect. None if hidden or unclear. Saves moving aside for a photo."""
        expect, self.expect = self.expect, None
        image, peg = self._eye("top", self.arm.now()), self.view.peg if self.view is not None else None
        if image is None or peg is None:
            return None
        x, y, _ = self.kin.point(self._q(), grasp_point(30))
        hidden = self._shadow(float(np.degrees(np.arctan2(y, x - PAN_AXIS_X))), float(np.hypot(x - PAN_AXIS_X, y)))
        if cv2.pointPolygonTest(hidden, (float(peg[0]), float(peg[1])), True) > -30:
            return None
        self.keep(image)
        view = look_at_parts(Scene(image, self.robot.cam, {**self.robot.rig, "arm_shadow_mm": hidden}), self.parts, expect)
        return bool(view.peg is not None and np.hypot(*(view.peg - peg)) <= 25 and tuple(view.on) == tuple(expect))

    def _short(self, xy, local) -> np.ndarray:
        """How far (mm) the point local of the hand still is from xy, by the joint readings."""
        return np.asarray(xy, float)[:2] - self.kin.point(self._q(), local)[:2]

    def _square_up(self, xy, local) -> None:
        """Just before closing: if the joint readings put the hand to one side of the ring, turn the shoulder pan until it is not.

        The pan joint carries no weight, so friction can leave it a degree to either side, 4 mm at 240 mm: enough for the narrow
        fingertips to catch the ring off centre and flick it out. Turning the pan moves the open fingers sideways, at the same height."""
        axis = np.array([PAN_AXIS_X, 0.0])
        want = np.asarray(xy, float)[:2] - axis
        for _ in range(3):
            here = self.kin.point(self._q(), local)[:2] - axis
            left = float(np.degrees(np.arctan2(want[1], want[0]) - np.arctan2(here[1], here[0])))         # pan is minus the bearing
            side = abs(np.radians(left)) * np.hypot(*want)
            if side < SQUARE or side > self.feel["reach_mm"]:          # near enough; or so far off that moving now could push the ring
                return
            q = self.robot._ref()[:5].copy()
            q[0] -= np.clip(left, -1.5, 1.5)                            # asked on top of the last command, so friction gives way
            try:
                self._glide([q], 0.3)
            except SafetyError:
                return

    def _home_in(self, xy, height, local, lean: float = 0.0, turn=None) -> float:
        """Really bring the point local of the hand to height above xy, see _settle_on. Returns the remaining error in mm."""
        return self._settle_on(self._reach(xy, height, local, lean, seed=self.robot._ref()[:5], turn=turn), local)

    def _see(self, solids, guess, wait: float = 0.08, near: float = NEARBY):
        """With the hand still, find in the wrist picture where the standing solids are (robot coordinates xy). None if unclear or too far from what the photo said. When holding a ring, also measure whether it is crooked, into self.tilt."""
        if self.wrist is None:
            return None
        self.arm.idle(wait)
        image, cover, self.tilt = self._eye("wrist", self.arm.now()), None, None
        if image is None:
            return None
        if self.robot.holding:
            ring, tip = self.parts.rings[self.robot.holding["name"]], self.robot.holding["tip_mm"]
            turn, slid, match, aside = ring_in_hand(self.inhand, image, ring, tip, self.held[1])
            held = (aside, slid, turn) if match >= MATCH else (self.held[1], 0.0, 0.0)
            cover, self.tilt = self.inhand.outline(ring, tip, held)[0].astype(np.float32), (turn - self._level_turn(), slid, aside) if match >= MATCH else None
            if self._judged():
                self.tilt = (self._flipped(image) or 0.0, 0.0, 0.0)
        at, turned = self.kin.pose(self._q())
        guess = np.asarray(guess, float)[:2]
        spot, match = standing_seen(self.down, image, solids, cover, (turned, at), guess, float(self.robot.env.surface.z(*guess)))
        return spot if match >= SURE and np.hypot(*(spot - guess)) < near else None

    def _check_grip(self, xy) -> None:
        """Once gripped, lift a little and look: if the ring sits crooked in the fingers, flatten it on the table right there. A badly gripped ring shows at once, not only next to the post."""
        if self.wrist is None:
            return
        self._glide(self._straight(self._bottom()[:2], 8.0), 0.5)
        self._still_held()
        turn = self._now_tilt()
        if turn is not None and abs(turn) > CROOKED:
            self._down_to(self._bottom()[:2], flat=True)

    def _flipped(self, image) -> float | None:
        """Whether the flat ring in the hand has tipped badly: the degrees if so. None if not tipped, unclear, or not a flat ring."""
        ring = self.parts.rings[self.robot.holding["name"]]
        if image is None or self.wrist is None or ring.height > TOPPLES:
            return None
        if self.judge:
            return self.judge(image) or None
        turn, plain = ring_turned(self.inhand, image, ring, self.robot.holding["tip_mm"])
        return turn if abs(turn) >= FLIPPED - 1 and plain >= PLAIN else None

    def _now_tilt(self) -> float | None:
        """How crooked the held ring is right now, degrees. None if unclear."""
        image, held = self._eye("wrist", self.arm.now() + 0.05), self.robot.holding
        if image is None or self.wrist is None:
            return None
        if self._judged():
            return self._flipped(image) or 0.0
        turn, _, match, _ = ring_in_hand(self.inhand, image, self.parts.rings[held["name"]], held["tip_mm"], self.held[1])
        if not (match >= MATCH and abs(turn) >= LEVEL) and (far := self._flipped(image)) is not None:
            return far
        return turn - self._level_turn() if match >= MATCH else None

    def _judged(self) -> bool:
        """Whether TurnedRing decides if the held ring has tipped: holding a flat ring on the real arm."""
        return self.judge is not None and self.parts.rings[self.robot.holding["name"]].height <= TOPPLES

    def _level_turn(self) -> float:
        """The angle measured in the picture when the ring had just been gripped, level on the table. With the lens pulled a little crooked by the cable and part sizes slightly off, a level ring also reads a few degrees; crookedness is judged against this."""
        if isinstance(self.gripped, np.ndarray):
            held = self.robot.holding
            *flat, match, _ = ring_in_hand(self.inhand, self.gripped, self.parts.rings[held["name"]], held["tip_mm"], self.held[1])
            self.gripped = tuple(flat) if match >= MATCH else None
        return self.gripped[0] if self.gripped else 0.0

    def _level(self, peg, home, others) -> bool:
        """The ring is crooked in the fingers: find free table space near the post, open the fingers as soon as its lower edge touches so it settles level and upright by itself, then grip it again there. Returns whether it was set down and is in the hand again.

        Gripping it checks it (see _check_grip), so from there it goes straight to the post. Carrying it back to where it came from only repeats what was just done (real arm, 2026-12-30: set down left of the post, picked up, carried over to the right, put down and picked up again).

        It used to be pressed flat while gripped: the tall ring slid out between the fingers and fell (real arm, 2026-12-28). However crooked, a flat ring settles flat when released; a tall ring under 36 degrees still has its centre of mass over its base and stands up by itself."""
        name = self.robot.holding["name"]
        ring = self.parts.rings[name]
        out, left = self._out(peg)
        room = lambda p: min([np.hypot(*(p - q)) for q in others] + [99.0]) > ring.outer / 2 + 34 and self.robot.env.allows_target(*p)
        spots = [p for p in (np.asarray(peg, float) + left * k + out * d for d in (0.0, -14.0) for k in (56.0, -56.0, 66.0, -66.0)) if room(p)]
        for spot in [*spots[:2], np.asarray(home, float)]:
            try:
                self._set_upright(name, spot)
                return True
            except (SafetyError, Unreachable):
                continue
            except SkillError as exc:                               # something is there; try elsewhere
                if exc.code != "blocked":
                    raise
                self._lift()
        return False

    def _set_upright(self, name: str, spot) -> None:
        """Put the crooked ring from the hand on the table at spot, let go so it settles level and upright, lift to see where it is, and grip it again."""
        robot, ring = self.robot, self.parts.rings[name]
        spot = np.asarray(spot, float)
        self._travel(robot._hover_path(self._reach(spot, robot.travel, self.held), self.held))
        self._still_held()
        way = self._glide(self._straight(spot, 10.0 + ring.outer / 2), 0.6)                     # when crooked, the lower edge is below the centre by at most half the diameter
        if way.status == "contact":
            raise SkillError("blocked", f"touched something while putting the {self._name()} on the table; stopped")
        self._move(spot, max(0.5, robot.rig["workspace"]["tip_min_mm"] - robot.holding["tip_mm"]), min(way.push or 0.0, FREE))
        self._release()
        seen = self._see(self.parts.loose(name), spot, near=24.0)                               # settling, it slides a dozen mm along the fingers
        self.pick(name, spot if seen is None else seen, 0.0)

    def took(self, name: str, xy, turn: float = 0.0, base: float = 0.0):
        """The ring is gripped: note where it is on the hand. base is how high its bottom is above the table now: 0 on the table, more on the post."""
        robot, outer = self.robot, self.parts.rings[name].outer
        self.arm.comply()
        self.ground, self.turn, height = None, turn, robot.env.heights(self._q(), outer)[1] - base
        self.gripped = self._eye("wrist", self.arm.now())
        self.held = np.array([FIXED_FACE_X + outer / 2, float(np.clip(robot._hand_y(xy), -6, 6)), TIP_Z - height])
        robot.holding = {"name": name, "width_mm": outer, "tip_mm": height, "side_mm": self.feel["reach_mm"], "y_mm": float(self.held[1])}
        seen = self.wrist is not None and self.gripped is not None
        self.anchor = anchored(self.wrist, self.gripped, self.parts.rings[name], height, float(self.held[1])) if seen else None
        robot.travel = self.parts.top + OVER                        # from now on this is how high the bottom of the ring travels

    def _catch_path(self, name: str, peg, side: float, deeper: float, near: bool = False) -> tuple[list, list, list]:
        """Three stretches: (the tilted start above the inner side of the post, lowering while pulling outwards and swaying, levelling). side is mm to the left, deeper mm lower, near: back off only a little when retrying."""
        f, ring, (out, left) = self.feel, self.parts.rings[name], self._out(peg)

        def pose(u, deep, tilt, aside, seed):
            """Joint angles with the hole's low side u mm outside the inner face of the post, deep below its top, the ring tilted tilt degrees (outer side high)."""
            t = np.radians(tilt)
            xy = peg + out * (-self.parts.post / 2 - u + ring.hole / 2 * np.cos(t)) + left * (side + aside)
            return self._reach(xy, self.parts.top - deep + ring.hole / 2 * np.sin(t), self.held, tilt, seed, 0.0)

        failed = None
        for scale, begin in [(t, b) for t in TILTS for b in (BACK_OFF if near else STARTS)]:
            tilt, deep = f["tilt_deg"] * scale, f["deep_mm"] * scale + deeper
            low = min(DOWN, begin - 8.0)
            stops = [(low + (begin - low) * k, deep - 8.0 * k, tilt, 0.0) for k in (0.75, 0.5, 0.25, 0.0)] + [(3.0, deep, tilt, 0.0)]
            for s in np.linspace(0, 1, 36)[1:]:             # pull outwards while swaying, ending in the middle
                stops.append((3.0 + (END - 3.0) * s, deep, tilt, f["sway_mm"] * np.sin(2 * np.pi * f["waves"] * s) * min(1.0, 4 * (1 - s))))
            flat = [(END - 0.8 * s, deep * (1 - s) + (LEVEL_DEEP + deeper) * s, tilt * (1 - s), 0.0) for s in np.linspace(0, 1, 9)[1:]]
            try:
                q, parts = None, []
                for part in ([(begin, deep - 8.0, tilt, 0.0)], stops, flat):
                    parts.append([])
                    for stop in part:
                        q = pose(*stop, q)
                        parts[-1].append(q)
                return tuple(parts)
            except Unreachable as exc:
                failed = exc
        raise failed

    def _bias(self) -> float:
        """Looking at a slant, the wrist camera sees the post this many mm to the left. Learned from successes, discounted while there are few."""
        got = self.learned[-RECENT:]
        return float(np.median(got)) * len(got) / (len(got) + LEARN) if got else 0.0

    def _where(self, peg, spot, before: dict | None) -> np.ndarray:
        """Where the post really is: peg is what the photo said (or what was used last), spot what the wrist camera just saw, before what was seen before the previous scoop.

        First scoop: left-right both carry a mm or two of bias, so take half of each, trusting the wrist camera more once a few are learned. In-out, trust only the photo: with the hand leaning forward the in-out reading is far off,
        and the scoop allows 4-5 mm in-out anyway; wrongly moving 2 mm inwards makes the ring slide off the post top and miss. Move only if the photo is really stale, over 5 mm off.
        Retries: the same posture looked at twice has the same bias, so the difference is how far the post really moved; add it to the position used last."""
        peg, spot = np.asarray(peg, float), np.asarray(spot, float)
        if before and "raw_mm" in before and "aim_mm" in before:
            return np.array(before["aim_mm"]) + spot - before["raw_mm"]
        out, left = self._out(peg)
        off, trust = spot - left * self._bias() - peg, 0.5 + 0.45 * min(len(self.learned), 6) / 6
        far = float(off @ out)
        return peg + out * np.sign(far) * max(abs(far) - 5.0, 0.0) + left * (off @ left) * trust

    def _step_back(self, goal) -> None:
        """Not on: rise a little above the post and go back to the scoop's starting point goal, without leaving."""
        (x, y, z), end = self._bottom(), self.kin.point(goal, self.held)
        high, up = max(z, self.parts.top + OVER_TOP), []
        q, (at, turned) = self.robot._ref()[:5], self.kin.pose(self._q())
        lean0, lean1 = (float(np.degrees(self._lean(r))) for r in (turned, self.kin.pose(goal)[1]))
        for h in np.linspace(z, high, max(2, int((high - z) / 3) + 1))[1:]:
            q = self._reach((x, y), h, self.held, lean0, q, 0.0)
            up.append(q)
        far = end[2] - float(self.robot.env.surface.z(*end[:2]))
        for s in np.linspace(0, 1, 8)[1:]:
            q = self._reach(np.array([x, y]) + (end[:2] - [x, y]) * s, high + (max(far, 0.0) - high) * s, self.held, lean0 + (lean1 - lean0) * s, q, 0.0)
            up.append(q)
        self._glide([*up, goal], 0.7)

    @staticmethod
    def _lean(turned) -> float:
        """How far the hand leans outwards (radians); turned is the hand's orientation."""
        return float(np.arctan2(np.hypot(*turned[:2, 2]), abs(turned[2, 2])))

    def hang(self, peg, side: float = 0.0, deeper: float = 0.0, before: dict | None = None, nudge: float = 0.0, near: bool = False) -> tuple[str, dict]:
        """Scoop the post with the held ring and, once caught, let go so it drops to the bottom on its own.

        First stop beside the post, see where it is in the wrist picture, correct the hand, then scoop; look again after scooping and do not lower if it was not caught.
        Returns (state, numbers measured). States: on (on the post, hand empty), missed, blocked (resting on the post), turned (tipped in the fingers), beside (post not inside the ring), jammed (did not drop when opened; gripped again), stuck (a joint stuck on the way).
        Except for on, the ring is still held and the hand is raised. peg_mm in the numbers means the post was just seen clearly.
        """
        robot, top, name, solids = self.robot, self.parts.top, self.robot.holding["name"], self.parts.solids(tuple(self.felt or ()))
        peg, side = np.asarray(peg, float), float(np.clip(side + nudge, -5.0, 5.0))
        seen = {"side": side, "deeper": deeper}
        start, sweep, flat = self._catch_path(name, peg, side, deeper, near)
        if near:
            self._step_back(start[0])
        else:
            self._travel(robot._hover_path(start[0], self.held) + start)
        self._still_held()                                          # the ring may have popped out of the fingertips just after lifting: do not go to the post empty-handed
        self.turn, self.falls = 0.0, []
        spot = self._see(solids, peg)
        if self.tilt and abs(self.tilt[0]) > CROOKED + 2:           # the ring sits crooked in the hand; scooping would be wasted
            return "turned", {**seen, "turn_deg": round(self.tilt[0], 1), "crooked": True, **({} if spot is None else {"peg_mm": np.round(spot, 1).tolist()})}
        if spot is not None:
            seen.update(raw_mm=np.round(spot, 2).tolist(), hand_off_mm=round(float(np.hypot(*(self.kin.point(start[0], self.held) - self.kin.point(self._q(), self.held))[:2])), 1))
            peg = self._where(peg, spot, before)
            start, sweep, flat = self._catch_path(name, peg, side, deeper, near)
        self._settle_on(start[0], self.held)
        out, left = self._out(peg)
        seen["aim_mm"] = np.round(peg, 2).tolist()
        way = self._glide(sweep, SWEEP, press=(self._rise(sweep[0]), np.inf, SCOOP), tight=TIGHT)
        free = float(np.clip(way.push or 0.0, AT_LEAST, FREE))                       # a stretch of lowering in the air comes first: note the force here. Joint friction differs each time, so use it as baseline
        tip = self._tip(self._eye("wrist")) if way.status == "done" else None
        if tip is not None and abs(tip) > FLIPPED:                  # the post has already tipped it: levelling and lowering would tip it more, and at ninety degrees it can no longer be put back
            return "turned", {**seen, "turn_deg": round(tip, 1), **self._up_and_see(solids, peg)}
        self.arm.regrip()
        if way.status != "done" or self._glide(flat, 0.7).status != "done":         # a joint stuck before finishing. The ring is still inside the post; lowering now would put it beside the post
            return "stuck", {**seen, **self._up_and_see(solids, peg)}
        spot = self._see(solids, peg + out * 3.0)                   # scooping drags the post a few mm outwards
        if spot is not None:
            gap = self._bottom()[:2] - spot + left * (self._bias() - seen["side"])
            seen["caught_mm"] = [round(float(gap @ out), 1), round(float(gap @ left), 1)]           # how far the hole centre is outwards and left of the post
            if abs(gap @ left) > GONE or gap @ out < -GONE:           # the post in the hole gets dragged crooked, so the hole a few mm outwards is normal
                return "missed", {**seen, **self._up_and_see(solids, spot)}

        def lower(goal):
            """Lower. If nothing was touched and it only stopped short because a joint is stiff, carry on: it is most likely on already, and lifting out to look again would tip the ring."""
            fall = self._lower(goal, free)
            for _ in range(2):
                if fall["met"] or fall["kept"] is False or fall["rock_px"] or self.parts.top - fall["to_mm"] >= DEEP and self._threaded(fall):
                    break
                fall = self._lower(self._bottom()[:2], free, 3.0 if fall["kept"] is not None else FURTHER)
            return fall

        *at, level = self._bottom()
        fall, hops = lower(at), 0
        peck, tried = self._seek("peck" if spot is not None else "peck_unseen"), []
        post = np.array(at) - out * INWARD if spot is None else spot - left * self._bias()          # where the post is: as measured by the wrist camera
        while hops < PECKS:                                         # ring resting on the post: stay against it and nudge around right above, bit by bit, until the hole lines up and it drops
            if fall["kept"] is False or fall["to_mm"] > top + LEANING or self._threaded(fall):
                break
            if hops:
                peck.add(*tried[-1], False)
            if fall["met"] == "touch" and not fall["rock_px"] and top - fall["to_mm"] > IN_A_BIT and not hops:      # went on a little and then wedged: loosen, pull back and wait for the post to straighten
                step = tuple(float(v) for v in ((self._bottom()[:2] - out * BACK - post) @ out, (self._bottom()[:2] - post) @ left))
            else:
                step = peck.next(tried)
            tried.append(step)
            goal = post + out * step[0] + left * step[1]
            self._hop(goal, max(level, min(fall["to_mm"], top)) + UNLOAD)
            fall, hops = lower(goal), hops + 1
        if tried and self._threaded(fall):
            seen["peck_mm"] = [round(v, 1) for v in tried[-1]]
        seen = {**seen, "hops": hops, "top_mm": round(fall["to_mm"] - top, 1), "met": fall["met"], "falls": self.falls}
        state, through = "turned" if fall["kept"] is False else "blocked", self._threaded(fall)
        if through:
            fall["beside_mm"], seen["seat_mm"] = off, _ = self._beside(), np.round(self._bottom()[:2], 2).tolist()
            doubted = (before or {}).get("doubted", 0)
            doubt = seen.get("caught_mm", [0.0])[0] > DOUBT and top - fall["to_mm"] < FULL and doubted < 2
            seen["doubted"] = doubted + doubt
            if off is None and doubt or off is not None and off > (CLOSE_BY if doubt else BESIDE if top - fall["to_mm"] >= DEEP else UNSURE):          # the post was pushed outside the ring, and the ring was lowered beside it
                state = "beside"
            elif self._let_drop():
                if tried:
                    peck.add(*tried[-1], True)
                    seen["pecked"] = [(peck, *tried[-1])]
                return "on", seen
            else:
                state = "jammed"
        after = self._up_and_see(solids, peg + out * 3.0)
        spot = after.get("peg_mm")
        if spot is None and self._hangs():                          # the post is caught in the ring and came up with it: put it back gently and let the ring go down by itself
            self.say(f"  the post came up with the {self._name()}; putting it back")
            self._move(self._bottom()[:2], self.parts.base_height + 2.0)
            if self._let_drop():
                return "on", seen
            self._open()                                            # still caught: just let go; lifting again would only take the post along
            robot.holding, robot.travel = None, self.high
            self._glide(self._apart(*self._bottom()[:2], np.linspace(self._bottom()[2], self.high, 8)[1:], CAGE), 0.6)
            raise SkillError("jammed", "the ring is stuck half way on the post and does not drop when released")
        return state, {**seen, **after}

    def _up_and_see(self, solids, guess) -> dict:
        """Not on: rise a little above the post and look where it is. If clear, return {"peg_mm": …, "near": True} to retry right there; only if unclear lift high and look."""
        x, y, z = self._bottom()
        for high in (self.parts.top + OVER_TOP, None):
            try:
                self._glide(self._straight((x, y), high), 0.7) if high else self._lift()
            except (Unreachable, SafetyError):
                continue
            spot = self._see(solids, guess)
            if spot is not None:
                return {"peg_mm": np.round(spot, 1).tolist(), **({"near": True} if high else {})}
        return {}

    def _settle_on(self, q, local) -> float:
        """Go to posture q, read the joints, and make up what the point local of the hand is still off. The joints are stiff and one command often falls a mm or two short. Returns the remaining error in mm."""
        q, want = np.clip(np.asarray(q, float)[:5], self.kin.limits[:, 0], self.kin.limits[:, 1]), self.kin.point(q, local)
        aim, miss = q.copy(), 0.0
        for _ in range(4):
            self._glide([aim], 0.5)
            now = self._q()
            miss = float(np.hypot(*(want - self.kin.point(now, local))[:2]))
            if miss < SPOT_ON:
                break
            aim = np.clip(aim + np.clip(q - now, -1.5, 1.5), self.kin.limits[:, 0], self.kin.limits[:, 1])
        return miss

    def _hangs(self, on=None) -> bool:
        """With the ring lifted, whether the post is caught in it and came up too. Right above the post, the post is visible below anyway,
        so draw both "standing on the table" and "hanging in the ring" and see which looks more alike. on is the rings on the post (below the one held). Unclear counts as no."""
        self.arm.idle(0.05)
        image = self._eye("wrist", self.arm.now())
        if image is None or self.wrist is None:
            return False
        ring, tip = self.parts.rings[self.robot.holding["name"]], self.robot.holding["tip_mm"]
        turn, slid, match, aside = ring_in_hand(self.inhand, image, ring, tip, self.held[1])
        cover = self.inhand.outline(ring, tip, (aside, slid, turn) if match >= MATCH else (self.held[1], 0.0, 0.0))[0].astype(np.float32)
        (x, y, high), (at, turned) = self._bottom(), self.kin.pose(self._q())
        desk, solids = float(self.robot.env.surface.z(x, y)), self.parts.solids(tuple((self.felt or ()) if on is None else on))
        seat = self.parts.base_height + sum(self.parts.rings[n].height for n in ((self.felt or ()) if on is None else on))        # how high above the bottom of the base the ring is when fully down
        ups = [up for up in (high - (self.parts.top - DEEP - 1.0), high - seat, high - (seat + self.parts.top) / 2) if up > 5]          # if hanging, how high the base is off the table: the ring may have just gone on, be at the bottom, or be stuck half way
        score = lambda z: standing_seen(self.inhand if z else self.down, image, solids, cover, (turned, at), (x, y), desk + z)[1]
        return bool(ups) and max(map(score, ups)) >= max(SURE, score(0.0) + 0.1)

    def _gone(self, xy) -> bool:
        """Stands in for _hangs without a wrist camera (or without its calibration): the hand has left, so look from above whether xy, where the post stood, is now empty. Empty means it went along on the ring. If the arm hides it, assume it is there."""
        if self.wrist is not None and self._eye("wrist") is not None or (image := self._eye("top", self.arm.now() + 0.05)) is None:
            return False
        cam, turn = self.robot.cam, np.linspace(0, 2 * np.pi, 24, endpoint=False)
        rim = cam.from_robot(np.asarray(xy, float)[:2]) + self.parts.base_top / 2 * np.c_[np.cos(turn), np.sin(turn)]
        area = np.zeros(image.shape[:2], np.uint8)
        cv2.fillConvexPoly(area, np.round(cam.project(np.c_[rim, np.zeros(len(rim))])).astype(np.int32), 1)
        return bool(not_mat(image)[area > 0].mean() < 0.3)

    def _lower(self, goal, free, more: float = 0.0) -> dict:
        """Lower gently at goal, looking before and after. more is how many mm lower than usual. Returns the record of this lowering (see _move) plus
        rock_px (how many pixels the base lifted in the overhead picture; 0 none, None cannot tell) and kept (is the held ring still level: True, False tipped or slid, None cannot tell).
        """
        before = [self._eye(name) for name in ("top", "wrist")]
        self.arm.regrip()
        self._move(goal, self.parts.top - 9 - more, free, False)          # stop on touching and stay. Real arm with the ring on the post: nudging in place and lowering again worked 19 of 33 times, the base never lifted when stopping
        since = self.arm.now() + 0.05
        after = [self._eye(name, since) for name in ("top", "wrist")]
        top, wrist = zip(before, after)
        rock = None if any(i is None for i in top) else base_shift(*top, self.robot.cam)
        self.falls[-1].update(rock_px=None if rock is None else round(rock, 1), kept=self._kept(*wrist))
        return self.falls[-1]

    def _tip(self, image) -> float | None:
        """How many degrees the ring has tipped in the fingers now, against when just gripped. Positive: left side up; negative: right side up. None if unclear."""
        if image is None or self.wrist is None:
            return None
        held = self.robot.holding
        if self._judged():
            return self._flipped(image) or 0.0
        what = self.parts.rings[held["name"]], held["tip_mm"], self.held[1]
        if isinstance(self.gripped, np.ndarray):
            *flat, match, _ = ring_in_hand(self.inhand, self.gripped, *what)
            self.gripped = tuple(flat) if match >= MATCH else None
        turn, _, match, _ = ring_in_hand(self.inhand, image, *what)
        if not (match >= MATCH and abs(turn) >= LEVEL) and (far := self._flipped(image)) is not None:
            return far
        return None if match < MATCH else turn - (self.gripped or (0.0, 0.0))[0]

    def _kept(self, before, after) -> bool | None:
        """Whether the held ring is still level; before and after are wrist pictures around the lowering. Measure the tip from the outline first; if the outline is unclear, see whether it moved in the picture while lowering.
        Angle and slide are both compared with when just gripped, so slightly different part sizes or camera position do not matter."""
        if after is None:
            self.seen = None                                        # the camera dropped out: do not take an old picture for the present
            return None
        if self._judged():
            far, self.seen = self._flipped(after), None
            self.falls[-1].update(turn_deg=far or 0.0, judged=[round(v, 2) for v in self.judge.scores])
            return far is None
        if self.wrist:
            held = self.robot.holding
            what = self.parts.rings[held["name"]], held["tip_mm"], self.held[1]
            if isinstance(self.gripped, np.ndarray):
                *flat, match, _ = ring_in_hand(self.inhand, self.gripped, *what)
                self.gripped = tuple(flat) if match >= MATCH else None
            turn, slid, match, side = ring_in_hand(self.inhand, after, *what)
            sure, free = match >= MATCH, self.falls[-1].get("ease", 9.0) <= FREELY
            self.seen = (after, side, slid, turn) if sure else None
            turn, slid = np.subtract((turn, slid), self.gripped or (0.0, 0.0)).tolist()
            self.falls[-1].update(turn_deg=round(turn, 1), slid_mm=round(slid, 1) if sure else None, match=round(match, 2))
            if not (sure and abs(turn) >= LEVEL) and (far := self._flipped(after)) is not None:
                self.falls[-1].update(turn_deg=far, match=max(round(match, 2), MATCH))
                return False
            if not sure and self.parts.rings[held["name"]].height <= TOPPLES:           # the angle was not measured well, but it has not tipped badly
                self.falls[-1].update(turn_deg=0.0)
                return None if before is None else True
            if sure and abs(turn) < LEVEL and (free or abs(slid) < SLID):
                return True
            if sure and (abs(turn) > TURNED or abs(slid) >= SLID and not free):
                return False
        return None if before is None or self.wrist is None else ring_kept(before, after, self.inhand.face)

    def _beside(self) -> float | None:
        """How far (mm) the post top is from the ring's axis, using the wrist picture just taken; the hand has not moved since. No post found below the ring counts as far; None if even the ring is unclear."""
        if self.seen is None:
            return None
        image, *held = self.seen
        name, (at, turn) = self.robot.holding["name"], self.kin.pose(self._q())
        x, y, _ = self._bottom()
        dx, dy, match = post_beside(self.inhand, image, self.parts, self.felt or (), name, self.robot.holding["tip_mm"], held, (turn, at), float(self.robot.env.surface.z(x, y)))
        return round(float(np.hypot(dx, dy)), 1) if match >= MATCH else 99.0

    def _threaded(self, fall) -> bool:
        """Is the ring on the post? Tipped means no. Base not lifted: the readings are true; lifted: resting on the post top; unclear: trust only a descent that touched nothing.
        However far the ring slid up in the fingers, it is that much shallower than the reading."""
        ring, rock, ease = self.parts.rings[self.robot.holding["name"]], fall["rock_px"], fall.get("ease", 1.0)
        slip = 0.0 if ease <= FREELY else max(fall.get("slid_mm") or 0.0, 0.0)
        down = self.parts.top - fall["to_mm"] - slip
        turn = abs(fall.get("turn_deg") or 0.0)
        deep, edge = down - (SAFER if ring.height > TOPPLES else 0.0), ring.outer / 2 * np.sin(np.radians(turn))
        clear = fall.get("match", 1.0) >= MATCH                     # whether the angle was measured well. If not, it is a wild guess: on 2026-12-27 the real arm released on one once, and the ring fell beside the post
        flat = fall["kept"] is not False or clear and turn >= LEVEL and down - edge > PIERCED         # crooked with its edge on the post, it can be at most edge lower. Lower than that means the post is through
        enough = THREADED if fall["kept"] is not None or fall.get("match") else UNSEEN
        return bool(ease <= (EASY if clear and "judged" not in fall else SMOOTH) and flat and (deep > enough if rock == 0 else rock is None and not fall["met"] and deep > max(BLIND, enough)))

    def _eye(self, name: str, since: float = 0.0):
        """The picture camera name took after since, only for a look. Camera trouble does not interrupt the motion at hand: returns None."""
        for _ in range(10):
            try:
                image, stamp = self.arm.frame(name)
            except (KeyError, OSError, RuntimeError, TimeoutError):
                return None
            if stamp >= since:
                return image
            self.arm.idle(0.02)
        return None

    def _let_drop(self) -> bool:
        """Open the fingers a little and the ring drops down the post. Then rise above it and close on nothing to confirm it went down; if it is still there, it is gripped again."""
        robot, name = self.robot, self.robot.holding["name"]
        ring, tip = self.parts.rings[name], robot.holding["tip_mm"]
        x, y, z = self._bottom()
        self.arm.comply()                                           # take off the force still applied, so the hand does not spring on release and knock the post crooked
        self.arm.grip(robot.gripper.pct(ring.outer + 2 * CAGE), 0.6)
        above = max(z + tip, self.parts.level(name) + ring.height + ABOVE)
        for more in range(3):
            if more == 1:                                           # wedged crooked: the fingers caging it loosely, bump it inwards and outwards
                out = self._out((x, y))[0]
                self._glide([q for k in (NUDGE, -NUDGE, 0.0) for q in self._apart(*(np.array([x, y]) + out * k), [z] * 3, CAGE)], 0.6)
            elif more == 2:                                         # still not down: rest both fingertips on top of the ring and tap down gently
                self._tap(x, y, z, ring)
            self._glide(self._apart(x, y, [z, *np.linspace(z, above - tip, 4)[1:]], CAGE), 0.6)
            self.arm.grip(robot.gripper.pct(ring.outer - SHUT))
            if robot._gap() < ring.outer - HELD:
                robot.holding, robot.travel = None, self.high
                self._glide(self._clear_of(x, y, above, tip, name), 0.8)
                return True
            if more < 2:
                self.arm.comply()
                self.arm.grip(robot.gripper.pct(ring.outer + 2 * CAGE), 0.6)
        now = robot.env.heights(self._q(), ring.outer)[1] - z       # the ring is still at its old height; the fingers caught it a bit higher up
        robot.holding["tip_mm"], self.held = now, np.array([self.held[0], self.held[1], TIP_Z - now])
        return False

    def _tap(self, x, y, z, ring) -> None:
        """With fingers open go above the ring, close to narrower than the ring but wider than the post, and tap its top gently with both fingertips. z is the height of the ring's bottom above the table."""
        robot, wide, top = self.robot, (ring.outer + self.parts.post) / 2 + 2.0, z + ring.height
        spot = np.array([FIXED_FACE_X + wide / 2, self.held[1], TIP_Z])
        self._glide(self._apart(x, y, np.linspace(z, top + 6.0 - robot.holding["tip_mm"], 4)[1:], CAGE), 0.6)
        self.arm.grip(robot.gripper.pct(wide), 0.6)
        q, path = robot._ref()[:5], []
        for h in np.linspace(top + 6.0, self.parts.base_height + ring.height, 10):
            q = self._reach((x, y), h, spot, seed=q)
            path.append(q)
        self._glide(path, 0.35, press=(self._rise(path[-1], spot), 1.5, TAPPED), soft=True)             # back off on contact; never press all the way down
        self._glide([self._reach((x, y), top + 8.0, spot, seed=robot._ref()[:5])], 0.6)
        self.arm.grip(robot.gripper.pct(ring.outer + 2 * CAGE), 0.6)

    def _apart(self, x, y, heights, side) -> list:
        """Move straight right above (x, y) at ring-bottom heights, fingers backed off by side along the closing direction, touching the ring on neither side."""
        path, q = [], self.robot._ref()[:5]
        for h in heights:
            q = self._reach((x, y), h, self.held + [side, 0, 0], seed=q)
            path.append(q)
        return path

    def _clear_of(self, x, y, start, tip: float, name: str) -> list:
        """The ring is on: from fingertip height start straight up to travel height. Far out the hand does not get that high above the post (2026-12-31, simulation: 26 cm out it stopped
        there, with the ring on); then it comes in while rising, as soon as the fingertips are above everything."""
        xy, out, top = np.array([x, y], float), self._out((x, y))[0], max(self.parts.top, self.parts.level(name) + self.parts.rings[name].height) + 3.0
        for back in (0.0, 12.0, 24.0, 36.0):
            path, q = [], self.robot._ref()[:5]
            try:
                for h in np.linspace(start, self.high, 8)[1:]:
                    q = self._reach(xy - out * back * np.clip((h - top) / max(self.high - top, 1.0), 0.0, 1.0), h - tip, self.held + [CAGE, 0, 0], seed=q)
                    path.append(q)
                return path
            except Unreachable:
                if back == 36.0:
                    raise

    def _lift(self):
        """Lift straight up and wait a little: a crooked post stands higher, so let the base settle before moving away. If too far to reach that height, pull in while lifting."""
        at = self._bottom()[:2]
        for back in (0.0, 8.0, 16.0, 24.0):
            try:
                path = self._straight(at - self._out(at)[0] * back, self.robot.travel)
                break
            except Unreachable:
                if back == 24.0:
                    raise
        self._glide(path, 0.4)
        self.arm.idle(0.3)

    def _straight(self, xy, height, a=None, q=None) -> list:
        """Move the ring's bottom in a straight line to height above xy. Starts from a (posture q), or from where it is."""
        a, b, q, path = self._bottom() if a is None else np.array(a, float), np.array([*xy, height], float), self.robot._ref()[:5] if q is None else q, []
        for s in np.linspace(0, 1, max(2, int(np.abs(b - a).max() / 4) + 1))[1:]:
            at = a + (b - a) * s
            q = self._reach(at[:2], at[2], self.held, seed=q)
            path.append(q)
        return path

    def _hop(self, xy, height):
        """Rise straight to height first, then move level to xy."""
        now = self._bottom()[:2]
        up = self._straight(now, height)
        self._glide(up + self._straight(xy, height, (*now, height), up[-1]))

    def _rise(self, q, local=None) -> np.ndarray:
        """At this posture, how many mm the ring's bottom (or point local of the hand) rises for 1 degree of each joint."""
        local = self.held if local is None else local
        return np.array([self.kin.point(q + d, local)[2] - self.kin.point(q - d, local)[2] for d in np.eye(5) / 2])

    def _move(self, xy, low, free: float = 0.0, soft: bool = True) -> tuple[float, str]:
        """Move the ring's bottom in a straight line to (xy, low), stopping on contact. Returns the bottom's height as read at contact (now, if nothing touched) and what happened:
        "" nothing touched / touch / heavy: force needed all the way, the base has probably lifted a little and the reading is too low.

        Only a little force is used: the base only stands on the table, and pushing down hard lifts its front. free is the force used lowering in the air.
        soft backs off OFF mm on contact without pressing. Without soft it stays pressing, to flatten a crooked ring, and cannot press deep.
        """
        path = self._straight(xy, low)
        rise = self._rise(path[-1])
        force = LIGHT / (np.hypot(*xy) / 1000 + 0.022)              # N. 0.022 is the distance from the back edge of the base to the coordinate origin
        most = force * float(rise @ rise) / (1000 * np.radians(1) * STIFF)      # this much force deflects each joint a little; together, how many mm higher the hand ends up
        start = self._bottom()[2]
        way = self._glide(path, None, self.feel["firm"], (rise, self.feel["press_mm"], free + most), soft=soft)
        end = self._bottom() if way.felt_deg is None else self.kin.point(way.felt_deg, self.held) - [0, 0, float(self.robot.env.surface.z(*xy))]
        met, end = "" if way.status == "done" else "heavy" if (way.push or 0.0) > free + most else "touch", float(end[2])
        last = [push for went, push in way.trace if went > way.trace[-1][0] - 4.0]                # the force over the last 4 mm
        self.falls.append({"from_mm": round(float(start), 1), "to_mm": round(end, 2), "met": met, "free": round(free, 2), "limit": round(free + most, 2),
                           "ease": round(float(np.median(last)), 2) if last else 0.0, "track": way.trace})
        return end, met

    def _still_held(self):
        if self.robot._gap() < self.parts.rings[self.robot.holding["name"]].outer - 4:
            label = self._name()
            self.robot.holding, self.robot.travel = None, self.high
            raise SkillError("dropped", f"the {label} fell out of the gripper")

    def _open(self):
        self.arm.comply()               # take off the downward force so the fingers do not spring down on release
        self.arm.grip(self.robot.gripper.pct(self.robot.holding["width_mm"] + 2 * self.feel["side_mm"]), 0.4)

    def _release(self):
        """Let go, move the fixed finger back a little too, and lift straight to travel height."""
        robot, side = self.robot, self.feel["side_mm"]
        x, y, z = self._bottom()
        self._open()
        robot.travel = self.high
        path = self._apart(x, y, np.linspace(z, robot.travel - robot.holding["tip_mm"], 10), side)
        robot.holding = None
        self._glide(path, 0.8)

    def _spot(self, xy, name: str) -> tuple[np.ndarray, float]:
        """Where to put the ring back and how far to turn the wrist. If photographed after the ring was taken and its spot is now occupied (the post may have been dragged there), find free space nearby."""
        robot, radius, xy = self.robot, self.parts.rings[name].outer / 2, np.asarray(xy, float)
        if self.ground is None:
            return xy, self.turn
        cam, busy = self.ground.cam, not_mat(self.ground.image) | (self.ground.visible == 0)

        def empty(p, r):
            circle = np.c_[r * np.cos(np.arange(0, 6.28, 0.2)), r * np.sin(np.arange(0, 6.28, 0.2))] + cam.from_robot(p)
            area = np.zeros(busy.shape, np.uint8)
            cv2.fillConvexPoly(area, np.round(cam.project(np.c_[circle, np.zeros(len(circle))])).astype(np.int32), 1)
            return busy[area > 0].mean() < 0.02

        around = [np.array([PAN_AXIS_X + r * np.cos(b), r * np.sin(b)]) for r in (160, 190, 220) for b in np.radians(np.arange(-50, 51, 10))]
        for p in [xy, *sorted(around, key=lambda p: np.hypot(*(p - xy)))]:         # leave room around it for the fingers
            if robot.env.allows_target(*p) and empty(p, radius + self.feel["reach_mm"] + FINGER[0]) and not self._in_the_way(PartsView(None, (), {name: p})):
                return p, 0.0
        return xy, 0.0

    def _put_back(self, xy):
        """Put it back near where it was picked up. If impossible, keep holding it and wait for a person."""
        robot, label, self.falls = self.robot, self._name(), []     # records of putting down do not mix into those of the stacking
        xy, self.turn = self._spot(xy, robot.holding["name"])
        try:
            self._down_to(xy)
        except (SafetyError, Unreachable) as exc:
            raise SkillError("stuck", f"did not go on and cannot be put back; the {label} is still held, not released") from exc
        except SkillError as exc:
            if exc.code != "hanging":
                raise
            self.say(f"  {exc}; lowering gently and letting go")                       # stop as soon as the base touches the table; after letting go the ring slides down the post
            self._move(self._bottom()[:2], self.parts.base_height + 2.0)
        self._release()

    def _down_to(self, xy, flat: bool = False):
        """Lower the held ring to xy on the table, not yet released. flat: it must be pressed flat (when the ring is crooked)."""
        robot = self.robot
        if self.view is not None:
            self.view.rings[robot.holding["name"]] = np.asarray(xy, float)          # do not hide it when moving aside later
        self._travel(robot._hover_path(self._reach(xy, robot.travel, self.held), self.held))
        if self._hangs():
            raise SkillError("hanging", f"the post is caught in the {self._name()} and came up with it")
        path = self._straight(xy, 10.0)                             # go faster over the long stretch in the air, measuring the force on the way
        way = self._glide(path, 0.6)                                # the limit comes along automatically; a false stop in the air is retried once, gently
        if way.status == "contact" and self._bottom()[2] > 16.0:
            raise SkillError("blocked", f"touched something while putting the {self._name()} on the table; stopped")
        free = min(way.push or 0.0, FREE)
        self._move(xy, max(0.5, robot.rig["workspace"]["tip_min_mm"] - robot.holding["tip_mm"]), free)
        self._flatten(xy, free, flat)

    def _flatten(self, xy, free, always: bool = False):
        """A tall ring crooked in the fingers: keep pushing down gently so the table straightens it before releasing. Under 30 degrees with its lower edge on the table, it rights itself when released; more, and it falls over.
        If pushing has no effect, stop: more would only lift the base."""
        ring, held = self.parts.rings[self.robot.holding["name"]], self.robot.holding
        if ring.height <= TOPPLES and not always or self.wrist is None:
            return
        last, lowest = 90.0, self.robot.rig["workspace"]["tip_min_mm"] + 2.0 - held["tip_mm"]
        for _ in range(3):
            image = self._eye("wrist", self.arm.now() + 0.05)
            if image is None:
                return
            turn, _, match, _ = ring_in_hand(self.inhand, image, ring, held["tip_mm"], self.held[1])
            turn -= self._level_turn()
            low = max(self._bottom()[2] - min(ring.outer / 2 * np.sin(np.radians(abs(turn))), 5.0), lowest)
            if match < MATCH or abs(turn) < 5 or abs(turn) > last - 3 or low > self._bottom()[2] - 1:
                if always and match >= MATCH and abs(turn) < CROOKED:                   # lies flat on the table: note its height in the hand and how it looks anew; later ones are compared with this
                    held["tip_mm"] = tip = self.robot.env.heights(self._q(), ring.outer)[1]
                    self.held, self.gripped = np.array([self.held[0], self.held[1], TIP_Z - tip]), image
                return
            last = abs(turn)
            self._move(xy, low, free, False)

    def carry(self, view: PartsView, name: str, xy, turn: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Grab the ring name and put it on the table at xy. Returns where the ring's centre was and the closing direction just before releasing, by joint readings."""
        self.pick(name, view.rings[name], turn)
        self._down_to(np.asarray(xy, float))
        at, grip = self._bottom()[:2], self.kin.pose(self._q())[1][:2, 0]
        self._release()
        return at, grip / np.hypot(*grip)

    def drop_into_hand(self):
        """Open the fingers. Call only after a person has taken hold of the ring."""
        self._open()
        self.robot.holding, self.robot.travel, self.fresh = None, self.high, False
