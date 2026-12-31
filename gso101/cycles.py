"""Many rounds in a row: put the two rings on, take them off again, set them out somewhere else, and do the next round.
For use with nobody there.

Nobody can cut the power, so there are extra safeguards: the servo temperature is checked before each round and if hot the
arm folds up and rests; the force limits are as low as usual;
if the post falls over, a ring lies on its side or has rolled away, it tidies up by itself and continues the round (see
upright.py); only when it cannot tidy up or cannot see clearly does it stop, without forcing anything;
an empty file named STOP in the run folder stops it after the current round.
"""
from __future__ import annotations

import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .film import Film
from .kinematics import Unreachable
from .motion import MotionFault
from .safety import SafetyError
from .skills import SkillError
from .stack import Stacker
from .stack_task import StackRunner
from .unstack import clear, in_reach
from .upright import can_rise, tidy

WARM, COOL = 52, 44         # rest when a servo reaches WARM degrees, continue once cooled to COOL
PATIENCE = 3                # stop trying after this many rounds in a row that failed to stack
MESS = 2                    # tidy up at most this many times per round
TROUBLE = (SkillError, SafetyError, Unreachable, MotionFault, RuntimeError)


def free_hand(hand, say) -> bool:
    """If a ring is still in the hand, put it back on free table space."""
    if not hand.robot.holding:
        return True
    try:
        hand._lift()
        hand.look()
        hand._put_back(hand._bottom()[:2])
        return True
    except TROUBLE as exc:
        say(f"  cannot put down the ring in the hand: {exc}")
        return False


def recover(hand, say, steps: list) -> bool:
    """Something went wrong: put down what is in the hand, then tidy up what fell or rolled away. What was done is added to steps. Returns whether all three things are fine again."""
    try:
        if hand.robot.at_rest() and can_rise(hand, hand.look()[0]):         # do not tidy up while folded: rise first if the space ahead is empty
            hand.aside()
        return free_hand(hand, say) and tidy(hand, say, steps)
    except TROUBLE as exc:
        say(f"  could not tidy up: {exc}")
        return False


def _misplaced(hand) -> bool:
    """There are rings on the post, but not the ones that should be there from the bottom up."""
    v = hand.view
    return v is not None and not hand.robot.holding and len(v.on) > 0 and tuple(v.on) != hand.parts.order[:len(v.on)]


def cycle(robot, brain, task: dict, folder: Path | None, rng, say=print, steps: int = 14) -> dict:
    """One round: put both rings on, check with a photo, then take them off and set them out again. Returns a record; ready says whether the next round can follow.
    If something fell over it tidies up by itself and goes on stacking; what was tidied is noted in tidied."""
    run, now = StackRunner(robot, brain, task, folder, None, say), robot.arm.now
    run.ends = False                                                # the rings come straight off again
    start, tidied, history = now(), [], []
    for more in (True, False):
        try:
            status, why = run.run(steps), ""
        except TROUBLE as exc:
            status, why = "stopped", f"{type(exc).__name__}: {exc}"
            say(f"  error: {why}")
        history, before = history + run.history, len(tidied)
        if status != "done" and more and _misplaced(run.hand):      # the lower ring did not actually go on and the upper one went on first: take it off and start over
            say("  the rings are in the wrong order; taking them off to stack again")
            try:
                undone = clear(run.hand, rng, say)["ok"]
            except TROUBLE as exc:
                undone = False
                say(f"  could not take them off: {exc}")
            if undone:
                tidied.append("wrong order, taken off and stacked again")
                run.again()
                continue
        if status == "done" or not recover(run.hand, say, tidied) or len(tidied) == before or not more:         # did not stack: most likely something fell over or rolled away
            break
        say("  tidied up, carrying on with stacking")
        run.again()
    middle = now()
    out = {"on": status == "done", "why": why, "stack_s": round(middle - start, 1),
           "rings": [{"ring": h["ring"], "ok": h["ok"], "tries": h.get("detail", {}).get("tries"), "seconds": h.get("detail", {}).get("seconds"), "result": h["result"]} for h in history]}
    say(f"  stacking: {'done' if out['on'] else 'failed'}, {out['stack_s']:.0f} s; now taking them off")
    for left in range(MESS, -1, -1):
        try:
            off = clear(run.hand, rng, say) if free_hand(run.hand, say) else {"ok": False, "note": "still holding a ring"}
        except TROUBLE as exc:
            off = {"ok": False, "note": f"{type(exc).__name__}: {exc}"}
        if off["ok"] or not left:
            break
        say(f"  could not take them off: {off['note']}. Checking whether something fell over, tidying up and trying again")
        if not recover(run.hand, say, tidied):
            break
    out.update(off=off["ok"], clear=off, clear_s=round(now() - middle, 1), ready=off["ok"], tidied=tidied)
    out["complete"] = bool(out["on"] and off["ok"])          # both are checked with a photo. Stopping midway and taking off after tidying also counts; what was tidied is in tidied
    say(f"  taking off: {'done' if off['ok'] else 'failed, ' + off['note']}, {out['clear_s']:.0f} s")
    return out


def cool_down(hand, say=print) -> None:
    """When the servos are hot, fold up and rest. If something ahead blocks folding, rest where it is."""
    def hottest():
        t = getattr(hand.arm, "health", dict)().get("temperature_c", {})
        return max(t.values(), default=0), t

    top, each = hottest()
    if top < WARM:
        return
    say(f"  a servo reached {top} degrees ({each}); folding up to rest for a while")
    hand.rest()
    while hottest()[0] > COOL:
        time.sleep(20)


def _bare(hand, rng, say) -> bool:
    """Before the first round, or after resting folded: first stand up what fell; if rings are still on the post (stopped midway last time), take them off, so the count starts from zero."""
    try:
        scene, view = hand.look()
        if view is None and can_rise(hand, scene):                  # folded, something is seen fallen or the order is wrong, but the space straight ahead is clear: rise and take another photo
            say("the table is not set up yet; tidying it before starting")
            hand.aside()
            view = hand.look()[1]
        if view is not None and view.note and not _misplaced(hand):             # the arm is already aside but the table is unclear: something may have fallen when it stopped. A mere wrong order is taken off below
            if not recover(hand, say, []):
                return False
            view = hand.look()[1]
        if view is None or not view.on:
            return True                                             # an unclear photo is left for the first round to report
        say(f"still on the post: {', '.join(hand.parts.names[n] for n in view.on)}; taking them off before starting")
        for _ in range(MESS + 1):                                   # too far out for the upright hand: bring the post nearer first, with the rings on it
            if not hand.fetch.able() or in_reach(hand, view):
                break
            try:
                hand.fetch.bring(view)
            except SkillError as exc:
                say(f"  {exc}")
                if hand.robot.holding or exc.code not in ("blocked", "missed", "dropped"):
                    break
            hand.fresh, seen = False, hand.look()[1]
            view = view if seen is None else seen
        for left in range(MESS, -1, -1):
            off = clear(hand, rng, say)
            if off["ok"] or not left or not recover(hand, say, []):
                break
    except TROUBLE as exc:
        off = {"ok": False, "note": str(exc)}
    if not off["ok"]:
        say(f"could not take them off: {off['note']}")
    return off["ok"]


def run_cycles(robot, brain, task: dict, folder: Path, times: int, real: bool, seed=None, first: int = 1, say=print) -> tuple[int, int]:
    """Run times rounds, one subfolder per round with video, photos and records, summarised in cycles.jsonl. Returns (rounds run, rounds fully successful)."""
    rng, folder = np.random.default_rng(seed), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    made = good = missed = 0
    for i in range(first, first + times):
        if (folder / "STOP").exists():
            say("STOP file found, stopping")
            break
        hand = Stacker(robot, task, say)
        cool_down(hand, say)
        if (i == first or robot.at_rest()) and not _bare(hand, rng, say):
            break
        say(f"── round {i} ──")
        place = folder / f"{i:02d}"
        with Film(place) if real else nullcontext():
            one = cycle(robot, brain, task, place, rng, say)
        one = {"cycle": i, "at": time.strftime("%m-%d %H:%M:%S"), **one, "temperature_c": getattr(robot.arm, "health", dict)().get("temperature_c")}
        with open(folder / "cycles.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(one, ensure_ascii=False) + "\n")
        made, good, missed = made + 1, good + one["complete"], 0 if one["on"] else missed + 1
        say(f"round {i} {'fully done' if one['complete'] else 'not fully done'}{' (tidied up on the way: ' + ', '.join(dict.fromkeys(one['tidied'])) + ')' if one['tidied'] else ''}; {good}/{made} so far")
        if not one["ready"] or missed >= PATIENCE:
            say("someone needs to take a look, stopping" if not one["ready"] else f"{missed} rounds in a row failed to stack, stopping")
            break
    return made, good
