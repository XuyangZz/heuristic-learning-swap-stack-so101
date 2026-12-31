"""Task loop: photo -> decide -> check -> act -> record."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .brain import Brain, BrainError, point_to_pixel
from .kinematics import Unreachable
from .motion import MotionFault
from .safety import SafetyError
from .skills import Robot, SkillError
from .vision import Scene, newly_on


def goal_met(scene: Scene, task: dict, before: Scene | None = None) -> tuple[bool, str]:
    """Judge with local vision, independently of what the model says, whether the task is done.

    before is the photo taken in the same pose just before letting go. When the object and the plate have similar
    colours one photo cannot tell them apart, so compare what changed between the two.
    """
    goal, objects = task["goal"], task["objects"]
    a, b = scene.find(goal["move"], objects[goal["move"]]), scene.find(goal["onto"], objects[goal["onto"]])
    at, how = (a.xy_mm if a else None), ""
    if a is None and b is not None and before is not None:
        at, how = newly_on(before, scene, objects[goal["onto"]], objects[goal["move"]])
        scene.notes.append(how)
        how = ", from comparing before and after"
    if at is None or b is None:
        return False, "; ".join(scene.notes) or "could not see clearly"
    d = float(np.hypot(at[0] - b.xy_mm[0], at[1] - b.xy_mm[1]))
    return d <= objects[goal["onto"]]["support"]["radius_mm"], f"{goal['move']} is {d:.0f} mm from the centre of {goal['onto']}{how}"


class Runner:
    def __init__(self, robot: Robot, brain: Brain, task: dict, folder: str | Path | None = None, confirm=None, say=print):
        """A step is not executed if confirm(text) returns False. Pass it on the first runs on a real arm."""
        self.robot, self.brain, self.task = robot, brain, task
        self.confirm, self.say = confirm, say
        self.history: list[dict] = []
        self.before: Scene | None = None        # photo taken before the last release, used to check the placement
        self.folder = Path(folder) if folder else None
        if self.folder:
            self.folder.mkdir(parents=True, exist_ok=True)

    def _record(self, name, scene, data):
        if not self.folder:
            return
        n = len(list(self.folder.glob("*.json")))
        if scene is not None:
            cv2.imwrite(str(self.folder / f"{n:02d}_{name}.jpg"), scene, [cv2.IMWRITE_JPEG_QUALITY, 90])
        data = {"time": datetime.now().isoformat(timespec="seconds"), **data}
        (self.folder / f"{n:02d}_{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    def _drops(self) -> bool:
        """Whether what is moved may be let go tilted: a box going into a dish."""
        goal, objects = self.task["goal"], self.task["objects"]
        return objects[goal["move"]]["shape"]["type"] == "box" and "support" in objects[goal["onto"]]

    def _seen_all(self, scene) -> bool:
        goal, objects = self.task["goal"], self.task["objects"]
        return all(scene.find(n, objects[n]) is not None for n in (goal["move"], goal["onto"]))

    def _look(self):
        """A photo from rest; if something is missing or the folded arm hides the result, one more from each side."""
        robot = self.robot
        scene = robot.look()
        fine = robot.holding or (goal_met(scene, self.task, self.before)[0] if self.before is not None else self._seen_all(scene))
        scene.notes.clear()
        if fine:
            return scene
        for side in (1.0, -1.0):
            try:
                other = robot.look_aside(side)
            except (SafetyError, Unreachable, SkillError):
                continue
            better = goal_met(other, self.task)[0] if self.before is not None else self._seen_all(other)   # taken elsewhere: not comparable with before
            other.notes.clear()
            if better:
                return other
        return scene

    def step(self) -> str:
        """Do one step, return continue / done / stopped."""
        robot, objects = self.robot, self.task["objects"]
        try:
            scene = self._look()
        except (SafetyError, Unreachable) as exc:
            self.say(f"cannot move the arm out of the way for a photo: {exc}")
            return "stopped"
        holding = robot.holding["name"] if robot.holding else None
        try:
            d = self.brain.decide(scene, self.task, holding, self.history)
        except BrainError as exc:
            self._record("brain_error", scene.image, {"error": str(exc)})
            self.say(f"no usable decision: {exc}")
            return "stopped"
        self.say(f"[{self.brain.name}] {d.action} {d.target} {d.point} | {d.reason}")
        if d.action == "ask_human":
            self._record("ask_human", scene.image, d.model_dump())
            return "stopped"
        if d.action == "done":
            ok, why = goal_met(scene, self.task, self.before)
            self._record("done", scene.image, {**d.model_dump(), "local_check": ok, "detail": why})
            self.say(f"local check: {'passed' if ok else 'failed'} ({why})")
            if ok:
                return "done"
            self.history.append({"action": "done", "target": "", "ok": False, "result": f"the controller measured it is not finished: {why}"})
            return "stopped" if sum(h["action"] == "done" for h in self.history) >= 2 else "continue"

        entry = {"action": d.action, "target": d.target, "ok": False, "result": ""}
        spec, found = objects[d.target], None
        if d.action == "pick" and "grasp" not in spec or d.action == "place" and "support" not in spec:
            entry["result"] = f"{d.target} cannot be used for {d.action}"
        else:
            found = scene.find(d.target, spec, near_px=point_to_pixel(d.point, scene.cam.size))
            if found is None:
                entry["result"] = f"no {d.target} at that point ({'; '.join(scene.notes) or 'nothing there'})"
        if found is not None:
            what = "pick" if d.action == "pick" else "place onto"
            text = f"{what} {d.target} at ({found.xy_mm[0]:.0f}, {found.xy_mm[1]:.0f}) mm, outline match {found.score:.2f}"
            if self.confirm and not self.confirm(text):
                self._record("declined", scene.annotate([found], objects), {**d.model_dump(), "plan": text})
                return "stopped"
            try:
                if d.action == "pick":
                    goal = self.task["goal"]                # where it goes next: far out, the hand has to lean in a way that works at both ends
                    onto = scene.find(goal["onto"], objects[goal["onto"]]) if d.target == goal["move"] else None
                    done = robot.pick(d.target, spec, found, onto=None if onto is None else robot.cam.to_robot(onto.xy_mm),
                                      support_mm=0.0 if onto is None else objects[goal["onto"]]["support"]["height_mm"], drop=self._drops())
                    entry.update(ok=True, result=f"holding it, finger gap {done['gap_mm']} mm")
                else:
                    self.before = scene
                    done = robot.place(robot.cam.to_robot(found.xy_mm), spec["support"]["height_mm"], top_mm=spec["shape"].get("height_mm", 0), drop=self._drops())
                    entry.update(ok=True, result="released it there")
            except (SkillError, SafetyError, Unreachable) as exc:
                entry["result"] = str(exc)
            except MotionFault as exc:
                entry["result"] = str(exc)
                self.history.append(entry)
                self._record("fault", scene.annotate([found], objects), {**d.model_dump(), **entry})
                self.say(f"stopped on a fault: {exc}")
                return "stopped"
        self.history.append(entry)
        self._record(d.action, scene.annotate([found] if found else [], objects), {**d.model_dump(), **entry, "found": found.to_dict() if found else None})
        self.say(("  done: " if entry["ok"] else "  failed: ") + entry["result"])
        fails = [h for h in self.history[-3:] if not h["ok"]]
        return "stopped" if len(fails) == 3 else "continue"

    def run(self, max_steps: int = 10) -> str:
        for _ in range(max_steps):
            status = self.step()
            if status != "continue":
                return status
        return "stopped"
