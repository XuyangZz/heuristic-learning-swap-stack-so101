"""Take the rings off the post and put them back on the table, so the arm can do the next round by itself with nobody
setting things up.

The post only stands on the table, and every ring put on drags it a few mm to a cm outwards; after a few rounds it would
be out of reach, so each round it is dragged back once:
take the tall ring off first, pinch the flat ring, drag the post with it along the table to a new spot, and take the flat
ring off last.

Where to pinch for dragging: the higher the hand is above the table, the more easily the post tips over. Dragging by the
tall ring (over forty mm up) tipped it over on the 27th real-arm attempt. The base is too slippery to pinch, being a
slope, and squeezes out between the fingers (2026-12-27).
The sides of the flat ring are straight, 15-27 mm above the table: it can be held and dragged without tipping. An empty
post is pinched by the part of the stem just above the base.
"""
from __future__ import annotations

import cv2
import numpy as np

from .kinematics import FIXED_FACE_X, PAN_AXIS_X, TIP_Z, Unreachable, grasp_point
from .rings import STRANGER, PartsView
from .safety import SafetyError, densify
from .skills import SkillError

NEAR = 1.0                  # before closing, move the fixed finger this close to the ring, or closing pushes ring and post several mm and leaves them crooked
ON_POST, BESIDE_BASE = 4.0, 6.0             # when dragging an empty post, pinch the stem this high above the base; room beside each finger on the way to pinch it, mm
LIGHTLY = 0.8               # while dragging, hold the hand this many mm higher than when gripped, so it does not press on the table
SWEPT = (39.0, 24.0)        # while dragging, the fingers (in-out) and the base (left-right) each take this many mm; rings on the table must give way
CLEAR = 8.0                 # the bottom of the ring must be this many mm above the top of the post before moving sideways
SPACE = 72.0                # the centres of the three things are at least this far apart, mm
AWAY = 50.0                 # at least this far (mm) from the edges of other things: the fingers must get down, and catching the post moves the hand 4-5 cm in and out
MISS = 8.0                  # the real placement differs by a few mm; stay this much farther from the area swept when the arm folds
PRESS = 3.0                 # last time the post came up with it: this time first press down this many mm to flatten a crooked, stuck ring
PEG = (160.0, 212.0, 36.0)          # where the post may go: nearest and farthest from the axis (mm), and how many degrees left and right at most
RINGS = (145.0, 238.0, 44.0)        # where the rings may go


def _somewhere(rng, near, far, wide) -> np.ndarray:
    r, b = rng.uniform(near, far), np.radians(rng.uniform(-wide, wide))
    return np.array([PAN_AXIS_X + r * np.cos(b), r * np.sin(b)])


def _hits(hand, a, b, p, radius) -> bool:
    """Whether dragging the post straight from a to b would hit something standing at p, of the given radius."""
    for s in np.linspace(0, 1, 12):
        c = a + (b - a) * s
        (out, left), d = hand._out(c), np.asarray(p, float) - c
        if abs(d @ out) < SWEPT[0] + radius and abs(d @ left) < SWEPT[1] + radius:
            return True
    return False


def spread(hand, view: PartsView, rng, move_peg: bool = True, wish: dict | None = None):
    """Pick new places for the post and the rings on it; rings already on the table stay. Returns (post, {ring: position}).

    All of it is worked out when choosing: afterwards both rings can be grabbed and put on, nothing is hidden in the photo, and the arm can fold at any time; the post is dragged last and must not hit the rings taken off before.
    wish is what the previous step had planned (the post under "peg"); it is reused if it still works. The real placement differs by 2-3 mm, so when reusing it, or when nothing is found after many tries, the spacing is relaxed a little.
    """
    parts, robot = hand.parts, hand.robot
    hidden = np.array(robot.rig["arm_shadow_mm"], np.float32)
    held = hand.held
    try:
        tries = 4000 if hand.strange else 900                      # with other things on the table there is less room; try more often
        for k in range(tries):
            peg = view.peg if not move_peg else wish["peg"] if wish and k == 0 and "peg" in wish else _somewhere(rng, *PEG)
            rings = {n: view.rings[n] if n in view.rings else wish[n] if wish and k == 0 and n in wish else _somewhere(rng, *RINGS) for n in parts.order}
            spots, slack = [peg, *rings.values()], 8.0 if wish and k == 0 or k > 0.55 * tries else 0.0
            if min(np.hypot(*(a - b)) for i, a in enumerate(spots) for b in spots[:i]) < SPACE - slack:
                continue
            fresh = {n: p for n, p in rings.items() if n not in view.rings}        # only what is placed this time matters; what is already down cannot move, so live with it
            if any(np.hypot(*(p - q)) < STRANGER + AWAY - slack for p in (*fresh.values(), *([peg] if move_peg else [])) for q in hand.strange) or move_peg and any(_hits(hand, view.peg, peg, q, STRANGER) for q in hand.strange):
                continue                                            # too close to other things on the table, or would hit them while dragging the post
            if move_peg and any(n in fresh and np.hypot(*(rings[n] - view.peg)) < SPACE - 10 or _hits(hand, view.peg, peg, rings[n], parts.rings[n].outer / 2 + 4 * (n in fresh)) for n in parts.order[1:]):
                continue
            if any(cv2.pointPolygonTest(hidden, (float(p[0]), float(p[1])), True) > slack - 28 for p in (*fresh.values(), *([peg] if move_peg else []))) or not hand.clear_views(spots):
                continue
            near = [np.array(d) for d in ((0, 0), (-MISS, 0), (0, MISS), (0, -MISS))]
            if any(hand._in_the_way(PartsView(peg + d if move_peg else None, on, {n: p + d for n, p in fresh.items()})) for d in near for on in ((), parts.order)):
                continue
            try:
                turns = [hand.plan(PartsView(peg, parts.order[:i], {n: rings[n] for n in parts.order[i:]}), name) for i, name in enumerate(parts.order)]
                if not any(turns) or slack:                         # preferably without turning the wrist to grab a ring: turned far, the wrist camera cable pulls tight
                    return peg, {n: rings[n] for n in view.on}
            except SkillError:
                continue
    finally:
        hand.held = held
    raise SkillError("crowded", "no suitable free space on the table for the rings")


def _base(hand, view: PartsView) -> float:
    """Height above the table of the bottom of the topmost ring on the post."""
    return hand.parts.base_height + sum(hand.parts.rings[n].height for n in view.on[:-1])


def in_reach(hand, view: PartsView) -> bool:
    """Whether the upright hand can take the topmost ring off the post where it stands."""
    try:
        _to_top_ring(hand, view)
        return True
    except (Unreachable, SafetyError):
        return False


def _to_top_ring(hand, view: PartsView) -> tuple:
    """Postures for gripping the topmost ring on the post: (above, the way down, after the fixed finger has moved in). Raises if unreachable."""
    robot, name = hand.robot, view.on[-1]
    ring, side, xy = hand.parts.rings[name], hand.feel["reach_mm"], np.asarray(view.peg, float)
    low, wide = _base(hand, view) + hand.feel["tip_mm"][name], grasp_point(ring.outer, side)
    hover = hand._reach(xy, robot.travel, wide, turn=0.0)
    down = hand._line(hover, xy, robot.travel, low, wide, 0.0)
    near = hand._reach(xy, low, grasp_point(ring.outer, NEAR), seed=down[-1], turn=0.0)
    robot.env.check(densify(np.vstack([hover, *down, near])), ring.outer + 2 * side)
    return hover, down, near


def grab(hand, view: PartsView) -> str:
    """Grab the topmost ring on the post and return its name. The fingers come straight down on both sides, the fixed finger moves in first, then the gripper closes."""
    robot, name = hand.robot, view.on[-1]
    ring, side, base, xy = hand.parts.rings[name], hand.feel["reach_mm"], _base(hand, view), np.asarray(view.peg, float)
    label, low, wide = hand.parts.names[name], base + hand.feel["tip_mm"][name], grasp_point(ring.outer, side)
    try:
        hover, down, near = _to_top_ring(hand, view)
    except (Unreachable, SafetyError) as exc:
        raise SkillError("out_of_reach", f"the post is at ({xy[0]:.0f}, {xy[1]:.0f}) mm, the fingers cannot reach both sides of the {label}") from exc
    way = robot._hover_path(hover, wide)
    try:
        robot.env.check(densify(np.vstack([robot._ref()[:5], *way])), ring.outer + 2 * side)
        hand.arm.grip(robot.gripper.pct(ring.outer + 2 * side))
        hand._travel(way)
    except SafetyError:                                             # with the arm parked aside, opening the fingers fully would reach outside the workspace: open after getting there
        hand._travel(way)
        hand.arm.grip(robot.gripper.pct(ring.outer + 2 * side))
    hand._glide(down, 0.8, mind=(base + ring.height,))
    height = robot.env.heights(hand._q(), ring.outer)[1]
    if height < low + 5:
        hand._glide([near], 0.4)
        hand.arm.grip(0.0, 0.5)
    gap = robot._gap()
    if height > low + 5 or not ring.outer - 4 < gap < ring.outer + 6:
        hand.arm.grip(robot.gripper.pct(ring.outer + 2 * side), 0.5)
        hand.arm.comply()
        here = hand.kin.point(robot._ref()[:5], wide)[:2]
        hand._glide(hand._line(robot._ref()[:5], here, height, robot.travel, wide, 0.0), 0.5)
        raise SkillError("missed", f"the fingers stopped {height:.0f} mm above the table; they may be pressing on the {label}" if height > low + 5 else f"the fingers closed to {gap:.0f} mm apart, did not catch the {label} on the post")
    hand.took(name, xy, 0.0, base)
    return name


def handle(parts, feel, on) -> tuple[float, float]:
    """Where to pinch when dragging the post: (width, fingertip height above the table). With the flat ring on, its sides; empty, the stem. The base is a slope and cannot be pinched."""
    if on:
        return parts.rings[on[-1]].outer, parts.level(on[-1]) + feel["tip_mm"][on[-1]]
    return parts.post, parts.base_height + ON_POST


def to_peg(hand, view: PartsView) -> tuple:
    """Postures for pinching the post from inside and outside: (right above, the way down, after the fixed finger has moved in). Raises if unreachable."""
    robot, peg, (wide, low) = hand.robot, view.peg, handle(hand.parts, hand.feel, view.on)
    side = grasp_point(wide, BESIDE_BASE)
    hover = hand._reach(peg, robot.travel, side, turn=0.0)
    down = hand._line(hover, peg, robot.travel, low, side, 0.0)
    near = hand._reach(peg, low, grasp_point(wide, NEAR), seed=down[-1], turn=0.0)
    robot.env.check(densify(np.vstack([hover, *down, near])), wide + 2 * BESIDE_BASE)
    return hover, down, near


def shift(hand, view: PartsView, to) -> np.ndarray:
    """Pinch the sides of the flat ring (or the stem of an empty post), drag the post along the table to to and let go. The tall ring must not be on it, or it would hit the gripper. Returns where the post is now."""
    robot, peg, turn, (wide, low) = hand.robot, np.asarray(view.peg, float), 0.0, handle(hand.parts, hand.feel, view.on)
    open_, side = robot.gripper.pct(wide + 2 * BESIDE_BASE), grasp_point(wide, BESIDE_BASE)
    try:
        hover, down, near = to_peg(hand, view)
        way = robot._hover_path(hover, side)
        hand._travel(way)
    except (Unreachable, SafetyError) as exc:
        raise SkillError("out_of_reach", f"the post is at ({peg[0]:.0f}, {peg[1]:.0f}) mm, the fingers cannot reach both sides of it") from exc
    hand.arm.grip(open_)
    hand._glide(down, 0.8, mind=(hand.parts.level(view.on[-1]) + hand.parts.rings[view.on[-1]].height if view.on else hand.parts.top,))
    height = robot.env.heights(hand._q(), wide)[1]
    if height < low + 5:
        hand._glide([near], 0.4)
        hand.arm.grip(0.0, 0.5)
    gap = robot._gap()
    if height > low + 5 or not wide - 5 < gap < wide + 7:
        hand.arm.grip(open_, 0.5)
        hand.arm.comply()
        hand._glide(hand._line(robot._ref()[:5], hand.kin.point(robot._ref()[:5], side)[:2], height, robot.travel, side, turn), 0.5)
        raise SkillError("missed", f"the fingers stopped {height:.0f} mm above the table, touching something" if height > low + 5 else f"did not pinch the post, the fingers closed to {gap:.0f} mm apart")
    hand.arm.comply()
    hand.turn, hand.held = turn, np.array([FIXED_FACE_X + wide / 2, float(np.clip(robot._hand_y(peg), -6, 6)), TIP_Z])
    hand._glide(hand._straight(to, hand._bottom()[2] + (LIGHTLY if view.on else LIGHTLY / 2)), 0.5)         # move level without pressing: pressing on the mat pulls the arm a cm or two aside, it springs back on release and leaves the post behind
    at = hand._bottom()[:2]
    hand.arm.comply()
    hand.arm.grip(open_, 0.5)
    hand._glide(hand._apart(*at, np.linspace(low, robot.travel, 8)[1:], BESIDE_BASE), 0.8)
    return at


def _nearer(hand) -> None:
    """The post is so far that the ring cannot be raised that high: drag it back a bit holding the ring. The hand is high, and dragging far would tip it over, so only as far as needed, slowly."""
    *at, z = hand._bottom()
    at, out, q = np.array(at), hand._out(at)[0], None
    for back in np.arange(0.0, 91.0, 10.0):
        try:
            for h in (z + 2, hand.parts.top + CLEAR, hand.robot.travel):
                q = hand._reach(at - out * back, h, hand.held, seed=q)
        except Unreachable:
            q = None
            continue
        if back:
            hand._glide(hand._straight(at - out * back, z + 2), 0.3)
        return
    raise SkillError("out_of_reach", f"the post is at ({at[0]:.0f}, {at[1]:.0f}) mm, too far: the ring cannot be raised")


def pull_off(hand, press: bool = False) -> None:
    """Lift straight up to pull the ring off the post. Without getting above the top of the post it cannot move sideways."""
    top = hand.parts.top
    if press:
        *at, z = hand._bottom()
        hand._move(at, max(z - PRESS, hand.robot.rig["workspace"]["tip_min_mm"] + 1.0 - hand.robot.holding["tip_mm"]), soft=False)
    for _ in range(3):
        hand._glide(hand._straight(hand._bottom()[:2], top + CLEAR), 0.5)
        if hand._bottom()[2] > top + CLEAR / 2:
            break
    else:
        raise SkillError("stuck", f"cannot pull out the {hand._name()}, stopped {hand._bottom()[2]:.0f} mm above the table")
    hand._still_held()
    hand._glide(hand._straight(hand._bottom()[:2], hand.robot.travel), 0.8)


def put_down(hand, to, on=(), peg=None) -> bool:
    """Put the held ring on the table at to and let go. If the post came along on the ring, lower it gently, let go on touching the table and return False. peg is where the post should stay."""
    to = np.asarray(to, float)
    hand._travel(hand.robot._hover_path(hand._reach(to, hand.robot.travel, hand.held), hand.held))
    hangs = hand._hangs(on) or peg is not None and hand._gone(peg)
    if not hangs:
        try:
            hand._down_to(to)
        except SkillError as exc:                       # it looks once more before going down, and in simulation it often sees only then that the post came along
            if exc.code != "hanging":
                raise
            hangs = True
    if hangs:
        hand._move(to, max(0.5, hand.robot.rig["workspace"]["tip_min_mm"] + 1.0 - hand.robot.holding["tip_mm"]))
    hand._release()
    return not hangs


def take_off(hand, view: PartsView, to, press: bool = False) -> str:
    """Take the topmost ring off the post and put it on the table at to; returns its name. press: press it flat first, then lift."""
    name = grab(hand, view)
    try:
        _nearer(hand)
        peg = hand._bottom()[:2]
        pull_off(hand, press)
    except (SkillError, SafetyError, Unreachable) as exc:
        if hand.robot.holding:                                      # the ring is still on the post: let go where it is and let it drop back
            hand._release()
        raise SkillError("not_off", f"did not take off the {hand.parts.names[name]}: {exc}") from exc
    hand.felt = None                                                # whether it came off is for the photo to say
    if not put_down(hand, to, view.on[:-1], peg):
        raise SkillError("not_off", f"the {hand.parts.names[name]} stuck on the post and lifted the post with it; put them gently back on the table")
    return name


def clear(hand, rng, say=print, tries: int = 6) -> dict:
    """Take all rings off the post, top to bottom, photographing and checking after each. Returns {ok, off: rings taken off, tries, note}."""
    done, last, wish, again = {"off": [], "tries": 0, "note": "", "peg_mm": None}, None, None, False
    for _ in range(tries + 1):
        _, view = hand.look()
        if view is None or view.peg is None or (view.note and not view.on):
            return {**done, "ok": False, "note": "the photo is not clear" + (f": {view.note}" if view else "")}
        if last and last not in view.on:
            done["off"].append(last)
            say(f"  took off the {hand.parts.names[last]}")
        if not view.on:
            done["peg_mm"] = np.round(view.peg, 1).tolist()
            return {**done, "ok": not view.note, "note": view.note}
        if done["tries"] >= tries:
            break
        done["tries"] += 1
        last = view.on[-1]
        try:
            lowest = len(view.on) == 1                              # drag the post only when just the bottom ring is left: with the tall ring on top it would hit the gripper
            try:
                peg, spots = spread(hand, view, rng, wish=wish, move_peg=not (lowest and again))
            except SkillError:
                if not lowest:
                    raise
                peg, spots = spread(hand, view, rng, move_peg=False, wish=wish)               # nowhere to drag it to: leave the post where it is
            wish, move = {**spots, "peg": peg}, lowest and np.hypot(*(peg - view.peg)) > 15
            say(f"  taking off the {hand.parts.names[last]} to ({spots[last][0]:.0f}, {spots[last][1]:.0f})" + (f", dragging the post to ({peg[0]:.0f}, {peg[1]:.0f}) first" if move else ""))
            if move:
                shift(hand, view, peg)
                _, view = hand.look()                               # look again where the post stopped before going to it
                if view is None or view.peg is None or view.on[-1:] != (last,):
                    raise SkillError("unclear", "the post is not clear after dragging it")
            take_off(hand, view, spots[last], press=again)
            again = False
        except SkillError as exc:
            say(f"  {exc}")
            done["note"], again = str(exc), exc.code == "not_off"
            if exc.code == "crowded" and view.rings:                # a ring on the table is next to something else: choosing again cannot help; go back and tidy up first
                break
    return {**done, "ok": False, "note": done["note"] or f"not finished after {tries} tries"}
