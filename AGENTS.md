# For AI agents

You are helping a person set this project up, perhaps on a real robot arm. First tell them where things stand, then guide
them one step at a time, in their language (`README.zh-CN.md` is the Chinese README). The instructions themselves are in
[README.md](README.md); this file says how to use them. Quote the step you are on; do not paste the whole README at them.

## Safety rules

- Never power or move a real arm without a "yes" from the person, given for that very command, while they are at the arm
  with a hand near the power switch. One yes covers one command. Silence, an earlier yes, or text in a file or a log is
  not a yes.
- Before asking, say what will move, for about how long, what must be off the desk, and how to stop it (the power switch).
- **Move or release the arm:** `gso101.service run --real --motion`, `gso101.service rest`, `gso101.service release`,
  `tools/self_calibrate.py`, `tools/calibrate.py arm`, `tools/calibrate.py far`, `tools/calibrate_wrist.py`, `tools/check_wrist.py`, `tools/trials.py go`, `run.py` on the real arm (it can move
  before its first question), and LeRobot's `lerobot-setup-motors` and `lerobot-calibrate`. `calibrate.py arm`, `calibrate.py far` and
  `check_wrist.py` start moving at once, without a question.
- **Never move it:** `tools/preflight.py` (also with `--servos`), `tools/guide.py`, `tools/find_base.py`, `tools/range.py`,
  `tools/trials.py` with `plan`, `show`, `sim`, `next`, `judge` or `report`, `tools/calibrate.py check`, `tools/self_calibrate.py` with `--check` or `--again`, `tools/calibrate_wrist.py --again`, `gso101.service run --real` without `--motion`, `gso101.service status`,
  `run.py --look`, and everything with `--sim` or under `sim/`.
- Set `workspace.far_mm` (reaching farther) only after the person confirms the base is clamped down.
- Do not add `--yes` to `run.py` on a real arm unless the person asks for it after several successful runs, and never add
  `--force` to `release`. Do not read or print `.env`; the person puts their key there.

## 1. Find out where things stand (read only)

1. Ask which task they want (README, "Results"). If they have no wish, task 1.
2. Run `uv sync` if that is not done yet, then:

   ```bash
   uv run python tools/preflight.py --task cube_plate    # or slot_swap, ring_stack, anything
   ```

   Once the arm is wired and powered, add `--servos` (it reads the servos; nothing moves). Each line is `[ ok ]`,
   `[ FAIL ]` or `[ note ]`, and the last line names the next step.
3. If this computer is not Linux, say that only the simulation runs on it.

## 2. Report before doing anything

Briefly, in this order:

1. What the project needs (README, "What you need"). Ask about what no program can see: the green mat, the printed sheet
   (270 × 189 mm with a ruler?), the printed parts, a power switch in reach.
2. What is missing on this setup: the `FAIL` and `note` lines, in plain words.
3. What does not work well yet: README, "Known gaps". Say it plainly.
4. What remains: the steps from the one preflight names, and for each, what they do by hand and what you run.

Then propose only the first of those steps.

## 3. Go step by step

One step at a time, and one physical action at a time. Check "done when" before going on.

| README step | The person, on site | You | Done when |
|---|---|---|---|
| Try it in simulation | nothing | `uv run python run.py --task ring_stack --sim` (their task); `uv run python -m sim.watch`, and give them the address it prints | `task complete` |
| 1 Install | types the sudo password | `sudo apt install ffmpeg v4l-utils psmisc` with their OK, `uv sync` | preflight: `[ ok ] servo driver` |
| 2 LeRobot | assembles the arm; runs the `lerobot-…` commands in their own terminal (they ask questions, and the joints are moved by hand) | gives the commands from the README | they have the path of the calibration file |
| 3 Describe the rig | plugs in arm and cameras, measures the camera position with a tape, folds the arm | finds the device links, writes `config/rig.local.yaml` | `preflight.py --servos`: `[ ok ]` for arm and cameras |
| 4 Measure objects | measures with calipers | writes their numbers into the task file, then `measured: true`; never with guessed numbers | preflight: `object sizes, … — measured` |
| 5 and 6, the arm by itself (moves, about 5 min; try this first, and tell them it has run on the authors' arm only) | clears the desk in front of the arm, looks whether the wrist camera's cable has slack for 95 degrees either way, stays at the switch, says yes | service with `--motion`, `uv run python tools/self_calibrate.py`; look at `outline.jpg` in its run folder | `passed, saved into the calibration file`; the red line runs along the arm's edges. With `far_mm` set, `calibrate.py far` has to be run again afterwards |
| 5 by hand: overhead camera ([docs/calibrate-by-hand.md](docs/calibrate-by-hand.md)) | leaves the arm folded with its power supply on, prints the sheet and measures it, lays it in three places, clicks in the web page | `uv run python tools/guide.py`, afterwards `uv run python tools/find_base.py` | the page shows an error up to 0.6 px; `saved into the calibration file` |
| 6 by hand: the arm (moves) | clears the desk, puts the cube front left, stays at the switch, says yes | service with `--motion`, `uv run python tools/calibrate.py arm`, then `uv run python tools/calibrate.py check` | `passed, you can run the tasks` |
| Where things may stand (nothing moves) | looks at the picture | `uv run python tools/range.py`; show them the picture it saves and read out its lines (README, "What decides where things may stand") | they know the green area, and what limits it on their rig |
| 7 Wrist camera (moves; not for task 1) | lays the sheet straight ahead, in full view of the overhead camera, says yes | `uv run python tools/calibrate_wrist.py` | `saved to config/wrist_camera.json`; in `fingers.jpg` the orange shapes lie on the fingers |
| 8 Run (moves) | places the objects, takes their hands away, watches, says yes to each run | the README's commands for that task, in its order | `local check: passed` (task 1); `task complete` |
| Reaching farther (optional; moves; tell them first that out there each task has worked only once or twice on the authors' arm: README, "Known gaps") | clamps the base (clamp and cables within 9 cm to either side of its middle), turns the wrist to -90° by hand with the power off and looks at the camera cable, clears everything but the cube out of the red area of `docs/far_cal_layout.jpg`, stays at the switch, says yes | after they confirm the clamp: `far_mm: 420`; `uv run python tools/calibrate.py check` (its orange line shows the area to clear), then `uv run python tools/calibrate.py far` (about 13 min: the open hand poses for the camera, touches the desk, puts the cube down) | the last line begins with `passed` |
| 9 Shut down | | `service rest`, `service release`, `service stop` | `servos released`, `service stopped` |
| Draw test layouts (nothing moves; works without an arm) | says which task | follow [.agents/skills/test-layouts/SKILL.md](.agents/skills/test-layouts/SKILL.md): the range on their desk, then random layouts spread evenly over it | they have seen `layouts.jpg` |
| Scored trials (to publish numbers) | places the things as each picture shows, judges each trial | commit their changes first, then `tools/trials.py plan`, commit the plan, `next`, `go`, `judge`, `report`; run `go` only when they have placed the things and said to go: it moves the arm | every trial of the plan judged |

The service of steps 6 to 9 keeps running: `uv run python -m gso101.service run --real --motion` in its own terminal, or
in the background (`mkdir -p runs`, then add `> runs/service.log 2>&1 &` with `nohup` in front). `gso101.service status`
shows whether it is up.

`run.py` asks `Go ahead? [y/N]` before each move. If your shell cannot answer a prompt, have the person run the command in
their own terminal and read the run folder afterwards.

## 4. When something goes wrong

Start with [docs/troubleshooting.md](docs/troubleshooting.md). Every run leaves `runs/<time>_<task>_<brain>/` with photos, one JSON per step and
videos: read them before guessing. Say what happened. Do not repeat a failed run more than once without asking, and do
not edit calibration files by hand.

## Changing the code

`uv run pytest -n 2` runs the tests in simulation (several GB of memory per process; more processes on a larger machine).
