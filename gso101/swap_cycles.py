"""Task 2 many rounds in a row: a round moves the bar from its slot to the other one and back. For use with nobody there.

Nobody can steady things or cut the power, so before every step a new photo is taken, the current state is worked out and
the next step decided (see swap):
a box badly placed or drifted far is dragged back; a bar inserted crooked is stood on the table to level it, gripped and
inserted again; if all else fails the bar is left standing on the table, the arm folds up and stops.
A swap counts only when the hand feels the bar fully in and the photo agrees. The force limits are the usual ones at every
step. When the servos get hot the arm folds up and rests. An empty file named STOP in the run folder stops after the
current swap.
"""
from __future__ import annotations

import json
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np

from .cycles import PATIENCE, cool_down
from .film import Film
from .kinematics import Unreachable
from .motion import MotionFault
from .safety import SafetyError
from .skills import SkillError
from .slots import SIDE_NAMES, other
from .swap_keep import BAR_HALF, Keeper
from .swap_task import LocalSwapBrain, SwapRunner

TROUBLE = (SkillError, SafetyError, Unreachable, RuntimeError)
STEPS = 10                  # at most this many steps per swap (dragging the box, levelling and reinserting each count as one), then stop
FAILS = 4                   # at most this many mishaps per swap
DRAGS = 5                   # drag the box at most this many times per swap; turning one that lies crosswise far out counts too
WAITS = (0.0, 1.0, 3.0, 10.0, 30.0)         # wait this long (s) before retaking an unclear photo: maybe there was just no image for a moment, or the light flickered


class Night:
    """Swapping again and again. One subfolder per round, with its records and video."""

    def __init__(self, robot, task: dict, say=print):
        self.robot, self.arm, self.task, self.say = robot, robot.arm, task, say
        self.hand = Keeper(robot, task, lambda text: say("    " + text))
        self.hand.unattended = True
        self.run: SwapRunner | None = None
        self.faults = 0

    def note(self, name: str, scene=None, view=None, **data) -> None:
        self.run._record(name, None if scene is None else self.run._picture(scene, view), data)

    # ---- work out what the situation is ----
    def see(self):
        """With an empty hand, move aside and take a photo. Returns (state, photo, box, bar). States: held in the hand, in a slot (in), standing on the table (out), no bar seen (none), box not seen (blind)."""
        hand, scene, view = self.hand, None, None
        if self.robot.holding:
            return "held", None, None, None
        for n, wait in enumerate(WAITS):
            if n:
                if n > 2 and view is not None:                  # the box is clear, only the bar is missing: waiting will not help
                    break
                self.arm.idle(wait)
                if hand.where is not None and not hand._hides(hand.where.xy_mm, -hand.away) and not hand._swept(hand.where.xy_mm, -hand.away):
                    hand.away = -hand.away                      # move aside to the other side and retake; the arm itself may be hiding it
            elif hand.stood is not None and hand.where is not None and hand._hides(hand.stood, hand.away, BAR_HALF) and hand._sees_both(hand.stood, -hand.away):
                hand.away = -hand.away                          # where the bar just stood on the table must be visible
            try:
                scene, view = hand.look()
            except SkillError as exc:                           # the camera has no picture at the moment
                self.say(f"  {exc}")
                if exc.code != "camera" or n == len(WAITS) - 1:
                    raise
                continue
            if view is not None and view.bar:
                return "in", scene, view, None
            bar = hand.find_bar(scene, hand.stood) if view is not None else None
            if bar is not None:
                return "out", scene, view, bar
        return ("blind" if view is None else "none"), scene, view, None

    # ---- one swap ----
    def swap(self) -> dict:
        """Move the bar to the other slot. Returns a record: ok whether it worked, ready whether it can carry on."""
        hand, say, start = self.hand, self.say, self.arm.now()
        out = {"from": None, "to": None, "ok": False, "ready": False, "fixed": [], "why": "", "steps": 0}
        to, felt, last, drags, fails, searched = None, False, "", 0, 0, False
        hand.forget()                                               # whoever turned the box since: the slots are named afresh
        for step in range(STEPS):
            if fails >= FAILS:
                break
            out["steps"] = step + 1
            try:
                what, scene, view, bar = self.see()
            except TROUBLE as exc:
                last = f"cannot take a photo: {exc}"
                break
            if what == "in":
                if to is None:
                    to = other(view.bar)
                    out.update({"from": view.bar, "to": to, "box_mm": np.round(view.xy_mm, 1).tolist(), "turn_deg": round(view.yaw_deg, 1)})
                if view.bar == to and felt:
                    self.note("check", scene, view, felt=True)
                    out.update(ok=True, ready=True, why="")
                    break
            elif what == "none" and felt:                       # the hand felt it fully in but the photo cannot tell which side: trust the hand
                self.note("check", scene, view, felt=True, note="the photo cannot tell; counted by touch")
                out.update(ok=True, ready=True, why="")
                break
            elif what == "blind" or what == "none" and searched:
                last = ("the slot box is not seen clearly" if what == "blind" else "the bar is not seen") + ": " + "; ".join(scene.notes + [view.note] if view else scene.notes)
                self.note(what, scene, view, notes=last)
                break
            far, felt = what == "none" and hand.fetch.able() and hand.far_out(view), False       # too far out to tell which slot the bar is in: fetch it first
            to = to if far else to or "left"
            try:
                if far:
                    self._drag(view, "is far out", scene)
                    out["fixed"].append("box fetched from far out")
                    drags += 1
                elif what == "none":                                  # nothing in the photo, probably resting crooked on the box: feel above the middle and both ends of both slots
                    searched = True
                    self.note("none", scene, view, notes=view.note)
                    if any(not hand.touch(replace(view, bar=side), off) for off in (0.0, 12.0, -12.0) for side in (to, other(to))):
                        say("  felt the bar resting crooked on the box; picking it up to insert again")
                        out["fixed"].append("levelled and reinserted")
                        felt = bool(hand.rescue(to))
                elif what == "in" and view.bar == to:               # looks inserted, but the hand has not felt it yet
                    felt = hand.touch(view)
                    self.note("touch", scene, view, seated=felt)
                    if not felt:
                        say("  the photo looks inserted but it feels crooked; picking it up to insert again")
                        out["fixed"].append("levelled and reinserted")
                        felt = bool(hand.rescue(to))
                elif what == "held":
                    out["fixed"].append("levelled and reinserted")
                    felt = bool(hand.rescue(to))
                elif what == "out":
                    say(f"  the bar stands on the table; picking it up to put into the {SIDE_NAMES[to]}")
                    out["fixed"].append("picked up from the table")
                    felt = bool(hand.reinsert(to, bar[0]))
                elif drags < DRAGS and (bad := hand.awkward(view)) and self._drag(view, bad, scene):
                    out["fixed"].append("box dragged straight")
                    drags += 1
                else:
                    say(f"  moving the bar from the {SIDE_NAMES[view.bar]} to the {SIDE_NAMES[to]}, slot box at ({view.xy_mm[0]:.0f}, {view.xy_mm[1]:.0f}) mm")
                    done = hand.move(view, to)
                    felt = True
                    self.note("move", scene, view, to=to, ok=True, detail=done, sunk_mm=hand.sunk, seen_mm=hand.seen, rock_px=hand.rock)
            except MotionFault as exc:
                last = f"stopped on a fault: {exc}"
                self.faults += 1
                self.note("fault", scene, view, error=str(exc))
                say(f"  {last}")
                if self.faults > 2 or not self._back_off():
                    break
            except TROUBLE as exc:
                last, fails = str(exc), fails + 1
                code = getattr(exc, "code", type(exc).__name__)
                self.note("trouble", scene, view, code=code, error=last, sunk_mm=hand.sunk, seen_mm=hand.seen, rock_px=hand.rock)
                say(f"  {last}")
                if code == "not_seated" and what != "held":
                    out["fixed"].append("levelled and reinserted")
                    try:
                        felt = bool(hand.rescue(to))
                    except TROUBLE as again:
                        last = str(again)
                        say(f"  {last}")
        out.update(why=out["why"] or ("" if out["ok"] else last), seconds=round(self.arm.now() - start, 1))
        if not out["ok"]:
            self._wrap_up()
        return out

    def _drag(self, view, bad: str, scene) -> bool:
        """The box is badly placed: drag it to a good spot. If it cannot be dragged but swapping still works where it is, return False and do not drag."""
        self.say(f"  the slot box {bad}; dragging it to a good place")
        try:
            done = self.hand.drag(view)
        except (SkillError, Unreachable, SafetyError) as exc:
            if self.robot.holding or getattr(exc, "code", "") not in ("out_of_reach", "path"):
                raise
            self.say(f"  {exc}")
            for to in (other(view.bar), view.bar):              # stay only if it can be swapped both ways from here
                self.hand.plan(replace(view, bar=other(to)), to)
            return False
        self.note("drag", scene, view, why=bad, **done)
        return True

    def _back_off(self) -> bool:
        """After a fault stop: lift straight up slowly. False if it cannot."""
        hand, robot = self.hand, self.robot
        try:
            self.arm.comply()
            q = robot._ref()[:5]
            xy, yaw = hand.kin.point(q, hand.local)[:2], hand.kin.jaw_yaw_deg(q)
            hand._glide(robot._vertical(q, xy, hand._tip(q), robot.travel, hand.local, yaw, lean=hand._lean(q)), speed=0.3)
            return True
        except TROUBLE as exc:
            self.say(f"  cannot lift: {exc}")
            return False

    def _wrap_up(self) -> None:
        """The swap failed: if the bar is still held, put it on the table nearby; it must not be held forever."""
        try:
            self.hand.put_down()
        except TROUBLE as exc:
            self.say(f"  cannot put the bar down: {exc}")

    # ---- one round ----
    def cycle(self, folder: Path | None) -> dict:
        """Move there, then move back."""
        self.run = SwapRunner(self.robot, LocalSwapBrain(), self.task, folder, None, self.say)
        self.run.hand, self.faults, start, swaps = self.hand, 0, self.arm.now(), []
        self.robot.travel = self.hand.travel                    # when one robot alternates with task 3, each uses its own height
        for k in range(2):
            if k and folder and (Path(folder).parent / "STOP").exists():
                break
            one = self.swap()
            swaps.append(one)
            self.say(f"  {'swapped' if one['ok'] else 'not swapped: ' + one['why']}, {one['seconds']:.0f} s" + (f" ({', '.join(one['fixed'])} on the way)" if one["fixed"] else ""))
            if not one["ready"]:
                break
        return {"complete": len(swaps) == 2 and all(s["ok"] for s in swaps), "ready": swaps[-1]["ready"], "seconds": round(self.arm.now() - start, 1), "swaps": swaps}


def run_cycles(robot, task: dict, folder: Path, times: int, real: bool, first: int = 1, say=print) -> tuple[int, int]:
    """Run times rounds, summarised in cycles.jsonl. Returns (rounds run, rounds fully successful). The arm is folded at the end."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    night, made, good, missed = Night(robot, task, say), 0, 0, 0
    for i in range(first, first + times):
        if (folder / "STOP").exists():
            say("STOP file found, stopping")
            break
        cool_down(night.hand, say)
        say(f"── round {i} ──")
        place = folder / f"{i:02d}"
        with Film(place) if real else nullcontext():
            one = night.cycle(place)
        one = {"cycle": i, "at": time.strftime("%m-%d %H:%M:%S"), **one, "temperature_c": getattr(robot.arm, "health", dict)().get("temperature_c")}
        with open(folder / "cycles.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(one, ensure_ascii=False) + "\n")
        made, good, missed = made + 1, good + one["complete"], 0 if one["complete"] else missed + 1
        fixed = [x for s in one["swaps"] for x in s["fixed"]]
        say(f"round {i} {'fully done' if one['complete'] else 'not fully done'}, {one['seconds']:.0f} s{' (recovered on its own: ' + ', '.join(dict.fromkeys(fixed)) + ')' if fixed else ''}; {good}/{made} so far")
        if not one["ready"] or missed >= PATIENCE:
            say("cannot sort it out on its own, stopping" if not one["ready"] else f"{missed} rounds in a row failed, stopping")
            break
    try:
        night.hand.rest()
    except TROUBLE as exc:
        say(f"did not fold back to rest: {exc}")
    return made, good
