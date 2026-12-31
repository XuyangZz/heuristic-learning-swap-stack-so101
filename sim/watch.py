"""Watch the simulation in a browser.

  python -m sim.watch                      random layouts over and over, picking the cube into the plate
  python -m sim.watch --calibrate          watch the automatic arm calibration first (about 4 minutes), then pick and place
  python -m sim.watch --task slot_swap     watch task 2: moving the bar to the other slot
  python -m sim.watch --task ring_stack    watch task 3: stacking the rings (Tower of Hanoi)
  python -m sim.watch --task slot_swap --far     tasks 2 and 3 with things put anywhere the arm reaches: the hand leans out and fetches them first

Listens on this machine only. To watch from another computer, forward the port with ssh -L 8765:localhost:8765.
"""
from __future__ import annotations

import argparse
import threading
import time

import cv2
import numpy as np

from gso101 import arm_cal
from gso101.brain import LocalBrain
from gso101.config import NOMINAL_CALIBRATION, ROOT, joint_limits, sim_rig, load_yaml
from gso101.kinematics import PAN_AXIS_X
from gso101.motion import Executor
from gso101.rings import annotate as annotate_rings
from gso101.skills import Robot
from gso101.slots import close_up
from gso101.stack_task import LocalStackBrain, StackRunner
from gso101.swap_task import LocalSwapBrain, SwapRunner
from gso101.table import Table
from gso101.task import Runner
from gso101.webview import Viewer, serve
from sim import anywhere, stack as stacking
from sim.rehearse import ZERO_ERROR
from sim.rings import RingWorld
from sim.slots import SlotWorld
from sim.swap import layout
from sim.world import SimWorld
import mujoco          # noqa: E402

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>SO-101 simulation</title>
<style>
 :root{color-scheme:light dark} *{box-sizing:border-box}
 body{margin:0;font:15px/1.5 -apple-system,"Segoe UI",Roboto,sans-serif;background:#14181a;color:#e8ecec}
 main{display:grid;grid-template-columns:minmax(0,2fr) minmax(300px,1fr);gap:14px;padding:14px;max-width:1500px;margin:auto}
 img{width:100%;display:block;border-radius:8px;background:#222} #photo:not([src]){display:none} #live{cursor:grab;touch-action:none} h1{font-size:17px;margin:0 0 8px;font-weight:600}
 h2{font-size:14px;margin:14px 0 6px;color:#a9b7b7;font-weight:500} #log{margin:0;padding:0;list-style:none;font-size:14px} #log li{padding:3px 0;border-bottom:1px solid #2a3133}
 #log li:last-child{color:#7fe3c4} button{font:inherit;color:inherit;background:#2a3133;border:1px solid #3c4648;border-radius:6px;padding:4px 12px;margin-right:6px;cursor:pointer}
 button.on{background:#1f7a66;border-color:#1f7a66} .bar{display:flex;justify-content:space-between;align-items:center;margin-top:10px;flex-wrap:wrap;gap:8px}
 @media(max-width:900px){main{grid-template-columns:1fr}}
</style>
<main><section><h1>Live simulation</h1><img id="live" src="/live" draggable="false" alt="live view of the simulation">
<div class="bar"><span id="speeds"></span><span id="score"></span></div><h2>Drag the picture to turn the view, scroll to zoom</h2></section>
<section><h1>Photo from the overhead camera</h1><img id="photo" alt="what was recognised"><h2>Yellow outlines are what the program recognised; coordinates in brackets are in mm</h2><ul id="log"></ul></section></main>
<script>
 const $=i=>document.getElementById(i), speeds=[[1,"1x (real speed)"],[2,"2x"],[4,"4x"]]; let photo=-1, drag=null;
 $("speeds").innerHTML=speeds.map(([v,t])=>`<button data-v="${v}">${t}</button>`).join("");
 $("speeds").onclick=e=>e.target.dataset.v&&fetch("/set?speed="+e.target.dataset.v);
 $("live").onpointerdown=e=>{drag=[e.clientX,e.clientY];e.target.setPointerCapture(e.pointerId)};
 $("live").onpointerup=()=>drag=null;
 $("live").onpointermove=e=>{if(!drag)return;const dx=e.clientX-drag[0],dy=e.clientY-drag[1];if(Math.abs(dx)+Math.abs(dy)<6)return;drag=[e.clientX,e.clientY];fetch(`/set?az=${-dx*0.4}&el=${-dy*0.3}`)};
 $("live").onwheel=e=>{e.preventDefault();fetch("/set?zoom="+(e.deltaY>0?1.06:0.94))};
 async function poll(){try{const s=await(await fetch("/state")).json();
  $("log").replaceChildren(...s.log.map(t=>{const li=document.createElement("li");li.textContent=t;return li}));
  $("score").textContent=s.tries?`${s.good} done, run ${s.tries} in progress`:"";
  document.querySelectorAll("#speeds button").forEach(b=>b.classList.toggle("on",+b.dataset.v===s.speed));
  if(s.photo!==photo&&s.photo>0){photo=s.photo;$("photo").src="/photo?"+photo}}catch(e){$("score").textContent="disconnected"} setTimeout(poll,300)}
 poll();
</script></html>"""


AWAY = (620.0, 0.0)         # table coordinates, mm: beyond the arm's reach, for clearing the desk


class Screen(Viewer):
    """Besides the picture: progress text, speed and view angle."""

    def __init__(self):
        super().__init__()
        self.log: list[str] = []
        self.tries = self.good = 0
        self.speed, self.azimuth, self.elevation, self.distance = 1.0, 215.0, -26.0, 0.72

    def say(self, text):
        with self.cond:
            self.log = [*self.log, str(text).strip()][-12:]

    def change(self, q):
        with self.cond:
            if "speed" in q:
                self.speed = float(np.clip(float(q["speed"]), 0.5, 8))
            self.azimuth += float(q.get("az", 0))
            self.elevation = float(np.clip(self.elevation + float(q.get("el", 0)), -89, -3))
            self.distance = float(np.clip(self.distance * float(q.get("zoom", 1)), 0.25, 2.5))


class Live:
    """A simulation running in real time that draws as it goes. Waits while nobody is watching."""

    def __init__(self, screen, *args, **kw):
        super().__init__(*args, **kw)
        self.screen, self._steps, self._due = screen, 0, 0.0
        self._view = mujoco.Renderer(self.model, 540, 960)
        self._renderers.append((threading.get_ident(), self._view))
        self._camera = mujoco.MjvCamera()
        self._camera.lookat[:] = [0.19, 0.0, 0.05]
        self.draw()

    def draw(self):
        s, c = self.screen, self._camera
        c.azimuth, c.elevation, c.distance = s.azimuth, s.elevation, s.distance
        self._view.update_scene(self.data, c)
        s.show(self._view.render()[:, :, ::-1])

    def tick(self):
        super().tick()
        s = self.screen
        while not s.viewers:
            with s.cond:
                s.cond.wait(0.5)
        self._steps += 1
        if self._steps % max(1, round(2 * s.speed)) == 0:
            self.draw()
        now = time.monotonic()
        self._due += 0.02 / s.speed
        if self._due < now - 0.15:            # it was planning a path just now; do not catch up the lost time
            self._due = now
        time.sleep(max(0.0, self._due - now))


class WatchWorld(Live, SimWorld):
    pass


class WatchSlots(Live, SlotWorld):
    pass


class WatchRings(Live, RingWorld):
    pass


class WatchRobot(Robot):
    """Sends the recognition result to the page on every photo."""

    def __init__(self, *args, screen, objects):
        super().__init__(*args)
        self._screen, self._objects = screen, objects

    def look(self):
        scene = super().look()
        found = [f for f in (scene.find(n, o) for n, o in self._objects.items()) if f]
        self._screen.show(scene.annotate(found, self._objects, 0.95)[60:, 200:1080], photo=True)
        scene.notes.clear()
        return scene


def random_layout(rng):
    """Random layout, avoiding spots that are out of reach, touching each other or hidden by the gripper."""
    while True:
        a, b = np.radians(rng.uniform(-38, 38, 2))
        r, s = rng.uniform(170, 288), rng.uniform(195, 285)
        cube = np.array([PAN_AXIS_X + r * np.cos(a), r * np.sin(a)])
        plate = np.array([PAN_AXIS_X + s * np.cos(b), s * np.sin(b)])
        if (np.hypot(*(cube - plate)) > 95 and not (cube[0] < 240 and abs(cube[1]) < 60)
                and not (plate[0] < 295 and abs(plate[1]) < 78) and not (cube[0] < 190 and cube[1] > 0)):
            return cube, float(rng.uniform(-45, 45)), plate


def play(screen, world, robot, task, times=None):
    rng = np.random.default_rng()
    while times is None or screen.tries < times:
        cube, yaw, plate = random_layout(rng)
        world.set_cube(*cube, yaw)
        world.set_plate(*plate)
        screen.tries += 1
        screen.say(f"── run {screen.tries}, random layout ──")
        notes = []
        run = Runner(robot, LocalBrain(), task, say=notes.append, confirm=lambda text: screen.say(text) or True)
        status, seen = "continue", 0
        while status == "continue":
            status = run.step()
            for h in run.history[seen:]:
                screen.say({"pick": "gripped; lifting", "place": "released; put down"}[h["action"]] if h["ok"] else f"failed: {h['result']}")
            seen = len(run.history)
        if status == "done":
            x, y, *_ = world.body_xy_yaw()
            screen.good += 1
            screen.say(f"checked with a new photo: passed, the cube is {np.hypot(x - plate[0], y - plate[1]):.1f} mm from the plate centre")
        else:
            screen.say("stopped to ask a person: " + (notes[-1].split("|")[-1].strip() if notes else ""))
            if robot.holding:
                robot.holding = None
                robot.arm.grip(40)
        robot.arm.idle(1.5)


def play_swap(screen, world, robot, task, times=None):
    """Lays the slot box out at random every time, position and angle; anywhere the arm reaches if the hand may lean out."""
    class Show(SwapRunner):
        def _picture(self, scene, view):
            picture = super()._picture(scene, view)
            if view is not None:                # the page shows only around the box; in the whole photo it is too small
                u, v = (int(c) for c in view.found.pixel)
                near = picture[max(0, v - 150):v + 150, max(0, u - 130):u + 330]
                screen.show(np.hstack([cv2.resize(near, (round(near.shape[1] * 480 / near.shape[0]), 480)), cv2.resize(close_up(scene, view), (480, 480))]), photo=True)
            return picture

    rng = np.random.default_rng()
    run = Show(robot, LocalSwapBrain(), task, confirm=lambda text: screen.say(text) or True,
               say=lambda text: None if text.startswith("[") else screen.say(text))
    while times is None or screen.tries < times:
        if run.hand.fetch.able():       # fold up with nothing in the way, then the box goes anywhere
            world.set_box(*AWAY, 0.0, "left")
            robot.rest()
            x, y, yaw, bar = anywhere.box_anywhere(rng, robot, run.hand.geo)
        else:
            run.hand.aside()            # move aside first so the box does not appear under the fingers
            x, y, yaw, bar = layout(rng, run.hand)
        world.set_box(x, y, yaw, bar)
        screen.tries += 1
        screen.say(f"── run {screen.tries}: ({x:.0f}, {y:.0f}) mm, heading {yaw:.0f} degrees ──")
        run.again()
        if run.run(anywhere.STEPS) == "done":
            screen.good += 1
        elif robot.holding:
            screen.say("the bar is still held; releasing it and laying out again")
            run.hand.drop_into_hand()
        robot.arm.idle(1.5)


def play_stack(screen, world, robot, task, times=None):
    """Lays out the post and both rings at random every time."""
    class Show(StackRunner):
        def _check_last(self, view):
            super()._check_last(view)
            screen.show(self.shot[60:, 200:1080], photo=True)

    rng = np.random.default_rng()
    run = Show(robot, LocalStackBrain(), task, confirm=lambda text: screen.say(text) or True, say=lambda text: None if text.startswith("[") else screen.say(text))
    look = run.hand.look

    def seen(home=False):
        scene, view = look(home)
        run.shot = annotate_rings(scene, view, run.parts) if view is not None else scene.image
        return scene, view

    run.hand.look = seen
    while times is None or screen.tries < times:
        if run.hand.fetch.able():
            world.lay(peg=AWAY, flat=(AWAY[0], AWAY[1] + 80), tall=(AWAY[0], AWAY[1] - 80))
            robot.rest()
            world.lay(**{n: tuple(robot.cam.from_robot(p)) for n, p in anywhere.parts_anywhere(rng, robot, run.hand).items()})
        else:
            stacking.scatter(world, run.hand, rng)
        screen.tries += 1
        screen.say(f"── run {screen.tries}, random layout ──")
        run.again()
        if run.run(anywhere.STEPS) == "done":
            screen.good += 1
        elif robot.holding:
            screen.say("a ring is still held; releasing it and laying out again")
            run.hand.drop_into_hand()
        robot.arm.idle(1.5)


def start_stack(screen, far=False):
    task = load_yaml("config/tasks/ring_stack.yaml")
    world, robot = stacking.bench(task, drift=1.0 if far else 2.0, world_type=lambda **kw: WatchRings(screen, **kw), far_mm=anywhere.FAR if far else 0.0)
    world._camera.lookat[:] = [0.2, 0.0, 0.04]
    screen.distance, screen.azimuth, screen.elevation = 0.85 if far else 0.55, 215.0, -32.0 if far else -22.0
    return world, robot, task


def start_swap(screen, far=False):
    rig, task = sim_rig(), load_yaml("config/tasks/slot_swap.yaml")
    rig["workspace"]["far_mm"] = anywhere.FAR if far else 0.0
    if far:
        task["wrist_sides"] = [1, -1]
    world = WatchSlots(screen, task, offset_deg=ZERO_ERROR)
    world._camera.lookat[:] = [0.2, 0.0, 0.04]
    screen.distance, screen.azimuth, screen.elevation = 0.85 if far else 0.42, 205.0, -32.0
    arm = Executor(world, rig, joint_limits(NOMINAL_CALIBRATION, rig["arm"]["drive_margin_deg"]))
    return world, Robot(arm, rig, joint_limits(NOMINAL_CALIBRATION, rig["arm"]["plan_margin_deg"]), Table.load(ROOT / "tests" / "data" / "sim_table.json")), task


def start(screen, calibrate=False):
    """Set up the simulated bench; returns (world, robot, task). With calibrate=True it starts uncalibrated."""
    rig, task = sim_rig(), load_yaml("config/tasks/cube_plate.yaml")
    limits = joint_limits(NOMINAL_CALIBRATION, rig["arm"]["plan_margin_deg"])
    away = dict(cube=(235.0, 70.0, 15.0), plate=(560.0, -250.0))
    world = WatchWorld(screen, cube_size=task["objects"]["cube"]["shape"]["size_mm"][0], offset_deg=ZERO_ERROR, **away)
    arm = Executor(world, rig, joint_limits(NOMINAL_CALIBRATION, rig["arm"]["drive_margin_deg"]))
    table = Table.load(ROOT / "tests" / "data" / "sim_table.json")
    if calibrate:
        table = Table(table.camera)
        table.camera.correction = np.array([[1.0, 0, 0], [0, 1, 0]])

    def robot():
        return WatchRobot(arm, rig, limits, table, screen=screen, objects=task["objects"])

    if calibrate:
        screen.say("── calibration step 1: fingers touch the table ──")
        touches = arm_cal.collect_touches(robot(), limits, say=screen.say)
        arm_cal.apply_touches(table, limits, touches)
        r = robot()
        r.rest()
        screen.say("── calibration step 2: put the cube down, then see where it is ──")
        places = arm_cal.collect_places(r, "cube", task["objects"]["cube"], say=screen.say)
        c = arm_cal.apply_all(table, limits, touches, places)["correction"]
        screen.say(f"calibration done: mean error {c['after_mean_mm']} mm, max {c['after_max_mm']} mm")
    return world, robot(), task


def open_page(screen, port):
    def state():
        return {"log": screen.log, "tries": screen.tries, "good": screen.good, "photo": screen.photos, "speed": screen.speed}

    return serve(screen, port, PAGE, state, screen.change)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["cube_plate", "slot_swap", "ring_stack"], default="cube_plate")
    p.add_argument("--calibrate", action="store_true", help="watch the automatic arm calibration first (pick-and-place only)")
    p.add_argument("--far", action="store_true", help="things anywhere the arm reaches, with the hand leaning out (slot_swap and ring_stack)")
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    screen = Screen()
    try:
        open_page(screen, a.port)
    except OSError:
        raise SystemExit(f"port {a.port} is taken, maybe one is already running. Close it or use another --port")
    print(f"\nOpen  http://localhost:{a.port}  in a browser\n\nNothing moves until the page is open. Press Ctrl+C when done.\n", flush=True)
    try:
        if a.task == "slot_swap":
            play_swap(screen, *start_swap(screen, a.far))
        elif a.task == "ring_stack":
            play_stack(screen, *start_stack(screen, a.far))
        else:
            play(screen, *start(screen, a.calibrate))
    except KeyboardInterrupt:
        print("done")


if __name__ == "__main__":
    main()
