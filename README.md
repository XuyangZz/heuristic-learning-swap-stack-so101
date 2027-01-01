# heuristic-learning-swap-stack-so101

Slot swapping, ring stacking and pick-and-place on an SO-101 arm, done by **heuristic learning**: coding agents write
the code and repair it from feedback.

Tell an SO-101 arm what to do. **Gemini Robotics-ER looks at the picture and decides; local code measures, moves and
keeps it safe.** No training data and no policy to train.

[简体中文](README.zh-CN.md)

![Pick and place, rehearsed in simulation](docs/rehearsal.jpg)

## What it does

| Task | What happens | Cameras | The authors' results on their real arm (December 2026) |
|---|---|---|---|
| 1 · `cube_plate` | Put the cube into the white plate | overhead | works, also with Gemini deciding; success rate not measured |
| 2 · `slot_swap` | Pull a bar out of one slot and push it into the other | overhead + wrist | 30 round trips in a row with nobody touching anything, all successful |
| 3 · `ring_stack` | Tower of Hanoi: two rings onto a post | overhead + wrist | 31 of 36 unattended cycles; 11 of 12 after later changes |
| `anything` | "put the glue stick in the plate": any small object, any sentence | overhead + wrist | 190 of 200 in simulation; not yet measured on a real arm |

The numbers come from the authors' arm, cameras, desk and light. Yours will differ: the arm, the cameras and the
objects all have to be calibrated or measured first. Write-ups with videos:
[task 1](https://xuyangzz.github.io/projects/so101-cube-plate.en.html) ·
[task 2](https://xuyangzz.github.io/projects/so101-slot-swap.en.html) ·
[task 3](https://xuyangzz.github.io/projects/so101-ring-stack.en.html).

## Status and known gaps

The numbers above come from the authors' code before it was prepared for release. This release has been run on a real
arm on two evenings (December 29 and 30, 2026, the authors' desk):

| Task | Result with this code |
|---|---|
| 1 · `cube_plate` | succeeded once with Gemini, after recalibrating a camera that had been moved |
| 2 · `slot_swap` | **9 of 10 scored random layouts** with version v1.1 (`results/20261230_223903_slot_swap`), all of them near the arm: the box 18 to 21 cm out; the tenth was broken off by our own helper page. Before that 4 of 4 swaps |
| 3 · `ring_stack` | second evening, after `check_wrist.py` and `--practice aim`: both rings on at the first try (one run). Aimed 6 mm off on purpose, the post tipped the tall ring about 15°; it was set down, one regrip closed on nothing, and it went on at the next try |
| `anything` | not run |

Only the ten of task 2 are a success rate; the others are a few runs each, see [Scored trials](#scored-trials).

**The code has changed since then and this version has not been on the arm yet.** Tasks 2 and 3 go straight to the work and
straight home instead of swinging aside for a second photo, and task 2 looks with the wrist camera before it grips. In
simulation: task 2 120 of 120 (80 of them with photo and hand about 5 mm apart on purpose), task 3 32 of 32. What was found and changed
is in [ITERATIONS.zh-CN.md](ITERATIONS.zh-CN.md).

Known gaps:

- **Feeling for the hole with the ring resting on the post has never been triggered on the arm**; it is checked in
  simulation only.
- **Regripping a ring that was just set down can miss**: it slides several mm as the fingers open and is then gripped
  where it was put.
- **Photo and arm can differ by several mm** (6 mm on one side of the desk the first evening), enough to miss a grip.
  `tools/check_wrist.py` shows it, `--practice aim` corrects a shift and a turn of the whole picture. Task 2 also looks with the
  wrist camera before gripping, so calibrate that camera; if it has none or was knocked, it tries a little to each side.
- **`aim` made things worse until now.** It also corrected a left-right stretch of the photo that was not there: a ring slides a
  little as the fingers open. On the authors' arm that put the box of task 2 off by 4 to 6 mm, and the cube by 14 mm far out. It no
  longer does; on the same measurements photo and hand are then 2.7 mm apart on average in six places, 4.9 at most (with the
  stretch 7.2 and 13.8). Not run again on the arm since.
- **Tall things in the overhead photo.** Sheets lying flat cannot pin down the lens centre; it came out 31 px off, and a
  correct stack on the post is read as "wrong order" (both evenings). A camera calibrated by the arm itself
  (`tools/self_calibrate.py`) gets it right in 39 of the 46 photos we have of such a stack, the sheets' calibration in none.
- Task 2 often says the wrist camera cannot see the box clearly (3 of 4 swaps, later 3 of 10); it then goes by where the hand
  felt the slot when it pulled the bar out, and that worked every time.
- Gemini can misread a photo (once it took the post with the flat ring for empty); the program then asks for a person.
- The servo and camera drivers were rewritten for this release and have run on the authors' arm only.
- **Reaching past about 28 cm** (the hand leaning, [below](#reaching-farther-optional)) is off by default. The arm
  itself was stretched to 43 cm on the authors' desk, and one calibration out there broke off half way; the tasks out
  there (picking, fetching the slot box, the post and the rings) have only run in simulation. The same goes for the slot
  box turned by any angle.
- **`tools/self_calibrate.py` is new.** It has calibrated the authors' arm three times (31 December 2026), the last two
  times with the steps as they are now and as well as by hand (numbers under
  [Steps 5 and 6 in one go](#steps-5-and-6-in-one-go-the-arm-calibrates-itself)). Not tried on a real arm yet: another arm,
  another camera, other light, and finding a camera again that was knocked.

## Let your coding agent guide you

Open this folder with a coding agent (Claude Code, Codex, Cursor or another) and say:

> Read AGENTS.md, tell me where this setup stands, then guide me step by step.

It checks what is set up without moving anything, tells you what is missing and what is known not to work well, which
steps you do by hand and which it runs, and it does not power or move the arm without your yes.
[AGENTS.md](AGENTS.md) holds these rules.

## How it works

- Gemini gets one overhead photo, the instruction and a fixed JSON schema, and says what to move where: 2 calls per
  swap, 3 per stack, 2 to 4 per free sentence. The free tier allows 20 calls a day.
- Everything metric is local: finding the objects, calibration, inverse kinematics, motion that makes up for the servos'
  sag and friction, and checks before and after each step.
- `--brain local` runs the same motions with a rule-based decider: no network, no key. Start with it.

## Try it in simulation (no arm, no key)

You need [uv](https://docs.astral.sh/uv/). On Linux the simulator renders with EGL; without a GPU, set
`MUJOCO_GL=osmesa` (install OSMesa first). The simulation also runs on macOS (one recognition test differs there); the
real arm needs Linux.

```bash
git clone https://github.com/XuyangZz/heuristic-learning-swap-stack-so101.git
cd heuristic-learning-swap-stack-so101
uv sync
uv run python -m sim.watch          # then open http://localhost:8765
```

`sim.watch` also takes `--task slot_swap`, `--task ring_stack` and `--calibrate`. On a remote machine, forward the port:
`ssh -L 8765:localhost:8765 you@host`.

Success rates over random layouts (each worker needs a few GB of memory):

```bash
uv run python -m sim.swap --runs 8 --workers 4
```

```bash
uv run python -m sim.stack --runs 8 --workers 4
```

```bash
uv run python -m sim.things 24 --jobs 4
```

Things put anywhere the arm reaches, the slot box turned by any angle, with the hand leaning out to fetch them
([Reaching farther](#reaching-farther-optional)); the same to watch: `sim.watch --task slot_swap --far`:

```bash
uv run python -m sim.anywhere slot_swap --runs 8 --workers 4
```

```bash
uv run python -m sim.anywhere ring_stack --runs 8 --workers 4
```

**Dry run of the real-arm procedure**, against a simulated arm behind the same background service. Worth doing once
before you power your own arm:

```bash
uv run python -m gso101.service run --sim          # terminal 1
```

```bash
uv run python tools/calibrate.py arm               # terminal 2: the arm calibration, a few minutes
```

```bash
uv run python run.py --brain local --yes           # pick and place
```

```bash
uv run python -m gso101.service stop
```

If you have a [Gemini API key](https://aistudio.google.com/apikey), check how well Gemini reads photos from the
authors' desk (10 calls; the free tier only takes a few a minute, so the script pauses in between; the photos are sent to
Google):

```bash
cp .env.example .env    # then put your key into .env
```

```bash
uv run python tools/try_gemini.py
```

The default model is `gemini-robotics-er-2-preview`; set `GEMINI_MODEL` in `.env` to use another one.

## Run it on your own arm

### What you need

| | |
|---|---|
| **Arm** | An SO-101 follower (six STS3215 servos), assembled, motor ids set and calibrated with LeRobot. No leader arm needed. The base has to be clamped only for [reaching farther](#reaching-farther-optional). |
| **Overhead camera** | A USB webcam giving 1280×720 MJPG at 30 fps, about 55 cm above the desk and 30 cm in front of the base, looking straight down (tilted less than 15°). Height and place decide where things may stand, [see below](#what-decides-where-things-may-stand). |
| **Wrist camera** | The same kind of webcam fixed to the gripper, looking towards the fingertips (the SO-ARM100 project has printable mounts). Needed for tasks 2, 3 and `anything`. |
| **Green mat** | A plain, matte **green** mat under the whole work area. Finding the objects relies on it. |
| **Calibration sheet** | [docs/calibration_board_A4.pdf](docs/calibration_board_A4.pdf), printed on A4, landscape, at 100 % ("actual size", not "fit to page"). Check it with a ruler: its line must be 100 mm long, the black-and-white field 270 x 189 mm. If the arm [calibrates itself](#steps-5-and-6-in-one-go-the-arm-calibrates-itself), task 1 needs no sheet; the wrist camera of tasks 2 and 3 still needs it once (step 7). |
| **Objects** | Task 1: a cube of about 3 cm (any colour except green) and a white paper plate about 14 cm across. Tasks 2 and 3: white 3D-printed parts, see below. |
| **Computer** | Linux, with USB ports for the arm and both cameras. Also `ffmpeg` (every run is recorded), `v4l-utils` and `psmisc` (checks). |
| **Power switch** | Something in reach that cuts the arm's power **at once**. |

The parts of tasks 2 and 3, sizes in mm. [docs/parts](docs/parts) has STL files generated from these sizes
(`python tools/make_parts.py` makes them again from your task files); they are not the authors' original print files.

| Part | Size |
|---|---|
| slot box | 50 × 40 × 30, two slots 40 × 10, 19.5 deep, with a 10 mm wall between them |
| bar | 38 × 8 × 30 |
| post | base 39.5 across at the bottom, 31 at the top, 15 high; post 9 across, 40 high above the base |
| flat ring | 35.5 across, 10 hole, 12 high |
| tall ring | 27 across, 10 hole, 37 high |

Print them at 100 %. Each ring must slide freely over the post: many printers make holes a little small.

### What decides where things may stand

Things may stand where three areas overlap: where the arm gets to, where the overhead camera sees them **whole**, and
where the desk is free. All three depend on how a rig is built, so yours will differ from the authors'. Once your camera is
calibrated (step 5, or by the arm itself), this draws the area on a picture of your own desk and says what limits it (nothing moves):

```bash
uv run python tools/range.py
```

![Where things may stand on the authors' desk](docs/range.jpg)

The authors' desk, distances from the turning axis of the base: green, the upright hand gets at things (25 cm); orange, only
with the hand leaning out (41 cm, [Reaching farther](#reaching-farther-optional)); red, the arm would get there but nothing
may stand there. The red strip at the bottom is the camera's doing: the picture ends right at the turning axis, so a box at
90° would be cut in half. That leaves 78 % of what the arm reaches.

| | On the authors' desk | What it decides | If yours differs |
|---|---|---|---|
| **Camera height** above the desk | 56 cm | how much desk is in the picture | see the table below |
| **Camera place** | 30 cm in front of the turning axis, centred on the arm | which part of the desk that is | nearer to the arm shows more of the sides, farther away more of what is ahead |
| **Camera direction** | straight down, the arm at the bottom of the picture | how true sizes and places are near the edge of the picture | keep the tilt under 15°; another side at the bottom: `turn_deg` |
| **Lens and picture size** | 84° × 54°, 1280 × 720 | with the height, how much desk | a narrower lens has to hang higher |
| **Base clamped to the desk** | only for reaching far | whether the hand may lean out: 25 cm without, 41 cm with | not clamped: leave `workspace.far_mm` out |
| **How far the base joint turns** | 109° to each side | how far to the sides the arm gets | read from your LeRobot calibration |
| **Wrist camera's cable** | long enough for ±90° | whether the wrist may turn both ways, and the hand lean | `wrist_checked` in `slot_swap.yaml`; [Reaching farther](#reaching-farther-optional) |
| **Folded rest pose** | hand straight ahead | nothing may stand right in front of the folded hand (10 cm wide, to 21 cm out): it would be hit when the arm rises | `arm.rest_deg`, `arm_shadow_mm` in `rig.local.yaml` |
| **Green mat** | fills the picture | things are found because they are not green | it has to cover the whole area you want to use |
| **Free desk around the arm** | everything in the picture above | where the hand can swing; it passes 5 to 8 cm above the desk | the arm knows nothing of walls, posts or a second arm: keep the parts so that it need not go there |
| **Light** | indoor lamps, darker in places | whether white parts look white: in dim light the box looked pink and was missed at first | light the whole area evenly |
| **Object sizes** | [What you need](#what-you-need) | how low the fingers go; larger things are cut off by the edge of the picture earlier | measure yours (step 4) |
| **Calibration** | within 27 cm; farther out by `calibrate.py far` | whether the hand arrives where the picture says | needed before anything beyond 28 cm |

**How high to hang the camera.** For the authors' lens, looking straight down, centred on the arm:

| Height | Best place in front of the turning axis | Desk in the picture | Pixel | Of what the arm reaches it sees: upright / leaning |
|---|---|---|---|---|
| 45 cm | 20 cm | 79 × 45 cm | 0.64 mm | 88 % / 77 % |
| 50 cm | 20 cm | 88 × 49 cm | 0.71 mm | 94 % / 93 % |
| 56 cm | 22 cm | 98 × 55 cm | 0.79 mm | 100 % / 100 % |
| 65 cm | 26 cm | 114 × 64 cm | 0.92 mm | 100 % / 100 % |
| 80 cm | 26 cm | 140 × 79 cm | 1.13 mm | 100 % / 100 % |

The authors' camera hangs 8 cm too far out for the whole half circle and stays there; the programs work with what they see.
A part cut off by the edge of the picture is left alone, and the program says so. Only 0.8 mm per pixel has been tried:
expect less precision much higher up. After moving the camera calibrate again from step 5.

### 1. Install

```bash
sudo apt install ffmpeg v4l-utils psmisc
```

```bash
git clone https://github.com/XuyangZz/heuristic-learning-swap-stack-so101.git && cd heuristic-learning-swap-stack-so101 && uv sync
```

The offline tests run entirely in simulation (optional). Each process grows to 3–4 GB, so use a smaller `-n`, or run
one file at a time, on a small machine:

```bash
uv run pytest -n 5
```

### 2. Set up the arm with LeRobot

Follow the [LeRobot SO-101 guide](https://huggingface.co/docs/lerobot/so101) (install LeRobot in its own environment):

```bash
lerobot-find-port
```

```bash
lerobot-setup-motors --robot.type=so101_follower --robot.port=/dev/ttyACM0
```

```bash
lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=my_follower
```

While calibrating, move every joint except `wrist_roll` to **both ends** of its travel: this program takes the middle of
that range as zero. The command prints where it saved the calibration file (tested with LeRobot 0.6.1); you need the
path in step 3.

This program does not import LeRobot. Before powering the arm it checks that the servos hold exactly the values of that
file and LeRobot's usual settings, and refuses otherwise; connecting once with LeRobot restores the settings.

### 3. Describe your rig

```bash
cp config/rig.example.yaml config/rig.local.yaml
```

Then fill in `config/rig.local.yaml` (git ignores it):

```bash
ls -l /dev/serial/by-id/                   # the follower's port
```

```bash
ls -l /dev/v4l/by-id/ /dev/v4l/by-path/    # the cameras (take the ...-video-index0 links)
```

- Two identical webcams often share one `by-id` name: use `by-path` then, and keep each camera in its USB port.
- `cameras.top.rough`: where you mounted the overhead camera, measured with a tape. `above_mm` is forward (distance in
  front of the base's front edge **plus 65**), left of the base's centre line, and height above the desk. `turn_deg` is 0
  if the arm appears at the bottom of the picture, 90 if on the left, -90 if on the right. **Measure the height to about
  1 cm**: it gives the calibration the focal length. (Only step 5 with the sheet uses these numbers; an arm that calibrates
  itself needs none.)

With the arm folded in its rest pose (it must stand like that by itself with the power off) and the power on, run the
read-only checks. If your arm does not rest in the same pose as the authors', they tell you to change `arm.rest_deg`:

```bash
uv run python tools/preflight.py --servos
```

At the end it names the next step still missing; add `--task ring_stack` (or another task) to ask about that task.

### 4. Measure your objects

Open `config/tasks/cube_plate.yaml` (and `slot_swap.yaml`, `ring_stack.yaml` for tasks 2 and 3), enter **your**
sizes, then set `measured: true`. Until then the real arm refuses to run that task.
[docs/ring_sizes.svg](docs/ring_sizes.svg) shows which 11 sizes task 3 needs.

### Steps 5 and 6: two ways, take one

Both tell the program where the overhead camera is, what lens it has, how far off the joints are and how high the desk is.

| | [The arm calibrates itself](#steps-5-and-6-in-one-go-the-arm-calibrates-itself) | [By hand](#5-calibrate-the-overhead-camera) |
|---|---|---|
| You need | a cleared desk | the printed sheet, a ruler, the cube, a cleared desk |
| You do | say yes and stay at the power switch | lay the sheet in three places, measure one distance, put the cube down, stay at the switch |
| After a bump | the same command again, about 3 minutes | steps 5 and 6 again |
| How far off the fingers were on the authors' arm, over 19 places of the cube | two runs: 2.1 and 2.2 mm on average, 4.7 and 4.4 at most | 2.5 mm on average, 6.4 at most |

After either of them, step 7 for tasks 2 and 3 (the wrist camera; that one needs the sheet), and `calibrate.py far` to
[reach farther](#reaching-farther-optional) than about 28 cm.

### Steps 5 and 6 in one go: the arm calibrates itself

The arm is its own calibration board: no sheet, no cube, no tape measure.

**What it does.** The arm poses a dozen times, high above the desk, while the overhead camera watches. The program lays the
outline of the arm's 3D model over the arm in the pictures, which tells where the camera is, what lens it has and how far
off the joints are. Then the closed fingers touch the desk lightly in six places where nothing lies, for its height. Last the
open hand poses some fourteen times a finger's breadth above the desk and touches nothing: that is where things are taken, and
these pictures bring the last millimetres.

**Lay out the desk.** Green mat under everything. Clear the desk in front of the arm: nothing taller than 4 cm within 35 cm of
the base, nothing at all straight in front of the folded gripper, and the less lies there the better, because the hand goes
down only where there is nothing. No hands or sleeves in the picture. The arm must not be green. The wrist turns up to 95
degrees either way: see that the cable of the wrist camera has the slack.

Stand by the power switch, then:

```bash
uv run python -m gso101.service run --real --motion     # terminal 1, keep it running
```

```bash
uv run python tools/self_calibrate.py                   # terminal 2, about 5 minutes
```

**It worked if** the last lines say `passed, saved into the calibration file`, and in `runs/<time>_self_calibration/outline.jpg`
the red line runs along the edges of the arm. If it does not trust its own answer it says why and saves nothing. Go on
with step 7, or with step 8 for task 1.

**Later, after the camera or the base was bumped**, run the same command. The joints have not changed, so it only looks for
the camera (about 3 minutes, nothing is touched), and the calibration of the wrist camera stays valid. This tells whether it is
necessary; the arm does not move (a calibration made with the sheet is not exact up where the folded arm is, so for that one it
only notices a camera that moved by 3 cm or more):

```bash
uv run python tools/self_calibrate.py --check
```

Use `--all` after repairs to the arm or on another desk; after a new `lerobot-calibrate` it notices by itself. With
[reaching farther](#reaching-farther-optional) switched on, run `calibrate.py far` again after every self-calibration: what
was corrected out there was measured with the old picture.

| Checked so far | Fingers off by |
|---|---|
| Simulation, 36 rigs with random cameras, lenses and joint errors | 0.4 mm on average, 1.1 at the worst place |
| The same, after somebody knocked the camera | 0.4 mm on average, 1.5 at the worst place; `--check` noticed 36 of 36 knocks |
| **The authors' arm** (31 December 2026), against 19 places where the arm had put the cube, 19 to 41 cm out | Two runs: 2.1 and 2.2 mm on average, 4.7 and 4.4 at the worst place (sheet and cube: 2.5 and 6.4). The two runs agree to 0.8 mm |
| Ten pictures from a real run of another task, against 8 places where the arm had put the cube | 2.4 to 2.8 mm on average, 4.4 at the worst place (sheet and cube: 2.7 and 6.0) |
| Fourteen pictures from a film of the real arm on another day, against 6 places of the cube 20 to 41 cm out | 2.8 mm on average, 4.6 at the worst place (sheet and cube: 2.4 and 3.9) |

The first run on the real arm had only the poses in the air: 3.5 mm on average, 6.1 at the worst place. Those pictures have to be
carried down 10 cm to the desk, and what a real arm does not quite do as its model says grows on the way.

In simulation all three tasks then run as before, with the camera knocked 4 to 6 cm and found again by the arm: 24 of 24, 47 of
48 (once the program could not tell which slot was empty and asked) and 24 of 24. Farther out it gets worse: 41 cm from the
axis, 2 to 6 mm in simulation. You can try it without an arm: `uv run python -m sim.self_cal 4`.

### 5. Calibrate the overhead camera

**Why.** The camera only sees pixels; the arm only understands millimetres. Every square on the sheet is exactly 27 mm,
so three photos of it tell the program where each point of the picture is on the desk. As long as the camera, the base
and the mat do not move, you do this once.

The arm stays folded and is not powered up. If a service from an earlier session is running, shut it down first
(step 9).

1. Take the cube, the plate and everything else off the desk. Measure the printed sheet: the line at the bottom right
   must be exactly 100 mm long, the black-and-white field 270 mm by 189 mm.
2. Start the web guide on the computer with the cameras, then open http://localhost:8766 (there is a demo button if you
   want to watch first):

   ```bash
   uv run python tools/guide.py
   ```

   The page is only served to that computer. From another machine, forward the port:
   `ssh -L 8766:localhost:8766 you@host`.
3. **Photo 1.** Lay the sheet flat straight ahead of the gripper, 1 to 2 cm from the finger tips, **the edge with text
   facing the arm**. When the page says it is in place, measure from that edge to the front of the base (100 mm on
   ours), type it in and press **Take photo**.
4. **Photos 2 and 3.** Move the sheet into the orange box on the left, then on the right. Take your hands away: a beep
   means the photo is taken, and the page moves on by itself.
5. On the last page, if the thick blue line runs through the middle of the base, press **Yes, finish**.
6. Take the sheet away without touching the arm, then run (about half a minute):

   ```bash
   uv run python tools/find_base.py
   ```

   It finds where the base really is from the arm's shape, which corrects a sheet laid a few degrees crooked.

**It worked if** the page reports something like `camera 557 mm above the desk, error 0.36 px` (ours; up to 0.6 px is
good), `find_base.py` ends with `saved into the calibration file`, and in `runs/<time>_base/overlay.png` the red and
yellow lines lie on the arm's edges.

### 6. Calibrate the arm (it moves)

**Why.** The servos' zeros differ from the model by a few degrees, which is too much to grasp with. The arm touches the
desk to measure its joint zeros and the desk height, then puts the cube down at several spots and looks where it really
landed, which corrects what is left between camera and arm.

**Lay out the desk.** Only the cube: take away the plate, the sheet and everything else. Put the cube **front left** of
the arm, about level with the folded finger tips and 12 to 15 cm to their left. Straight ahead is where the arm touches
the desk, so keep that area empty:

![Where to put the cube for the arm calibration](docs/arm_cal_layout.jpg)

Stand by the power switch, then:

```bash
uv run python -m gso101.service run --real --motion     # terminal 1, keep it running
```

```bash
uv run python tools/calibrate.py arm                    # terminal 2, about 4 minutes
```

**What you should see**

1. The gripper closes and touches the desk lightly about a dozen times, near points first.
2. It picks up the cube (opening a little wider this first time) and puts it down at 9 spots, looking at it after each.
3. It goes back to the folded pose.

**It worked if** the last line says `passed, you can run the tasks`: after the correction the mean error is at most 3 mm
and the worst at most 6 mm (ours: 1.6 and 3.2). Then check by eye:

```bash
uv run python tools/calibrate.py check                  # saves a picture with the coordinate grid
```

In that picture, the thick blue line should run through the middle of the base, and the resting arm should lie inside the
red outline (if your camera sits elsewhere than the authors', edit `arm_shadow_mm` in `config/rig.local.yaml`).

**Normal, nothing to do:** a far point may be skipped (`did not feel the table`), and while the fingers hold the cube,
terminal 1 reports `gripper: has held something for a while, its overload protection now limits the force (normal)`.

**If it stops halfway** with `cannot see the cube after putting it down`, fix the light (see Troubleshooting), **put the
cube back front left** (it may now lie where the arm touches the desk), and run `calibrate.py arm` again.

### 7. Calibrate the wrist camera (tasks 2, 3 and `anything`)

With the service from step 6 still running, lay the sheet straight ahead again:

```bash
uv run python tools/calibrate_wrist.py
```

Lay the whole sheet where the overhead camera sees it. The arm hovers over it for a few minutes, trying up to 90 poses
(turned and tilted; about half of them are within reach). The pictures alone give the lens; the joint readings then give the
camera's place on the gripper. On the way it finds two things no joint reading shows: how far your arm leans sideways (about 2 degrees on the
authors' arm), and how long its own millimetres are (on the authors' arm 3 % too long near the base: it moves 99 mm where the joints
say 96). The tasks work in the arm's millimetres too, so nothing has to be done about that.

It saves only if the wrist camera then puts the sheet within 5 mm of where the overhead camera sees it; otherwise it says
what is wrong. Check `runs/<time>_wrist_camera/fingers.jpg`: the orange shapes should lie on the two fingers.

**It worked if** it ends with `saved to config/wrist_camera.json`. On the authors' arm the two cameras agreed to 0.4 mm
(worked out from the pictures of 2026-12-31; the tool in its present form has not yet been run on the arm itself).

The pictures are kept. After calibrating the arm's joints anew, `tools/calibrate_wrist.py --again runs/<time>_wrist_camera` solves from
them once more without moving the arm, as long as neither camera has moved since.

Without this calibration the tasks still run, relying on the overhead camera and the arm's readings, and are less
reliable. Task 3 needs one more step for the wrist camera, with its post and rings on the desk (step 8).

### 8. Run

**Task 1, the cube into the plate.** The service from step 6 must still be running (if you shut it down, start it again
with `--motion`).

1. Put the cube and the plate front left or front right of the arm: not within 24 cm straight ahead (the gripper hides
   that spot), and preferably within about 25 cm of the base (farther out the arm is less accurate; see
   [Reaching farther](#reaching-farther-optional)). Do not put the cube
   on the plate.
2. Take your hands away and start with the rule-based decider:

   ```bash
   uv run python run.py --brain local
   ```

3. Before each move it asks `next: ... Go ahead? [y/N]`. Read what it is about to do, then type `y`. Task 1 asks twice:
   to pick up, and to put down.
4. **It worked if** it says something like `local check: passed (cube is 4 mm from the centre of plate)`. Photos, video
   and the log of each run are in `runs/<time>_cube_plate_<brain>/`.

Then let Gemini decide:

```bash
uv run python run.py --brain gemini
```

**Task 2, swapping slots.** Put the box anywhere in the green area that `tools/range.py` draws
([above](#what-decides-where-things-may-stand)), turned by any angle, but not straight ahead of the folded gripper. If the bar
cannot be swapped where the box stands, the arm first drags the box to where it can, by the bar; afterwards the box stays
there. For the first runs put it where no dragging is needed, in the green area of
[docs/slot_box_area.jpg](docs/slot_box_area.jpg), the long side of the slots towards the base. Practise the first half until it
works three times in a row, then the whole swap:

```bash
uv run python run.py --task slot_swap --practice pull --times 3
```

```bash
uv run python run.py --task slot_swap --practice shift --times 3
```

```bash
uv run python run.py --task slot_swap --times 3
```

```bash
uv run python run.py --task slot_swap --brain gemini --times 10
```

`config/tasks/slot_swap.yaml` has `wrist_checked: false`: until you have checked by hand that the wrist camera cable is
long enough with the wrist turned to -90°, the real arm only turns one way, and cannot take the box at every angle. Then set
`wrist_checked: true` there, or in `config/rig.local.yaml`: that leaves the code as it is, which scored trials need.
`--to left` and `--to right` mean left and right as seen along the slots from the arm; with the box lying crosswise that is
unclear, so the program then asks for `--to other` (the default).

**Task 3, Tower of Hanoi.** Put the post and both rings in the green area of [docs/ring_area.jpg](docs/ring_area.jpg)
(farther out only with [the hand leaning](#reaching-farther-optional)), at least 5 cm apart, the rings flat or upright, not on
their side. First only look, with the service read-only (restart it without `--motion`):

```bash
uv run python run.py --task ring_stack --look
```

Then restart it with `--motion`, and **calibrate how the wrist camera sees the desk** while the three parts stand there
(the arm only moves high above them, about 1.5 minutes):

```bash
uv run python tools/check_wrist.py --save
```

Do not skip this. Without it the wrist camera was 4 to 5 mm off on the authors' arm and the rings were squeezed out of
the fingers. The program also prints how far the wrist camera and the overhead photo disagree.

Next, measure that disagreement over the table (about 3 minutes, saves a corrected calibration), check that the hand
backs off when it touches the table, and practise:

```bash
uv run python run.py --task ring_stack --practice aim
```

```bash
uv run python run.py --task ring_stack --practice touch
```

```bash
uv run python run.py --task ring_stack --practice pick --times 3
```

```bash
uv run python run.py --task ring_stack --practice hover --times 3
```

```bash
uv run python run.py --task ring_stack
```

```bash
uv run python run.py --task ring_stack --brain gemini --times 5
```

**Unattended rounds** (tasks 2 and 3), only after many supervised successful runs. The arm repairs what it can by
itself, stops after repeated failures, rests when a servo gets hot, and stops after the current step if you create an
empty file named `STOP` in the run folder:

```bash
uv run python run.py --task slot_swap --cycles 30
```

```bash
uv run python run.py --task ring_stack --cycles 30
```

**Any sentence** (real arm only; needs Gemini):

```bash
uv run python run.py --task anything --brain gemini --say "put the glue stick in the plate"
```

Objects up to 5 cm across at the narrowest, 6 cm high and 100 g; not green or transparent ones. "Left" and "right" are
as seen from the arm, which is how the photo shows them.

### Reaching farther (optional)

With the hand pointing straight down the programs stop 25 to 28 cm from the arm, depending on the thing. The arm itself reaches farther: on
the authors' desk the fingertips got to 43 cm with the hand leaning outwards. To let the tasks use that:

1. **Clamp the base to the desk.** Stretched out, the arm's own weight tips a base that merely stands there. The hand now
   also works beside the base: clamp and cables must stay within 9 cm to either side of its middle, and below 5 cm where they
   stick out.
2. **Look at the wrist camera's cable.** Leaning, the hand turns the wrist to about -90°. With the power off, turn it
   there by hand: the cable must not be taut.
3. **Set the reach** in `config/rig.local.yaml`:

   ```yaml
   workspace:
     far_mm: 420
   wrist_checked: true
   ```
4. **Calibrate out there.** Everything measured so far is within 27 cm of the arm, and a small error in scale there is a
   centimetre at 40 cm. Do this last: after steps 5 to 7, and after `--practice aim` if you use it. A new
   `calibrate.py arm` wipes it out.

   Leave only the cube on the desk, front left as in step 6. The hand goes over the whole area inside the red line
   (`calibrate.py check` draws that line in orange on your own picture; nothing moves):

   ![What to clear for the calibration farther out](docs/far_cal_layout.jpg)

   Stand by the power switch, then, with the service from step 6 running:

   ```bash
   uv run python tools/calibrate.py far                 # about 9 minutes
   ```

   The leaning hand touches the desk at 8 places, then carries the cube to 21 places and looks at it after each. If a
   servo gets warm (stretching out is hard work for the shoulder), it folds up and waits a few minutes.

   **It worked if** the last line begins with `passed`: photo and arm now agree within 3 mm on average, or they already
   did (`nothing to correct`). Otherwise the calibration stays as it was, and the last line says why.

What to know:

- Past about 28 cm the hand leans, and keeps a similar lean while carrying, so that things are put down level. The
  fingers close as nearly straight across the arm as they can. A turned cube is taken along one of its faces; where the
  wrist cannot turn that far, straight across, and the pads square it. If the finger gap shows that the cube is still held askew,
  they open and close again.
- Task 1 only: if the lean for picking up far out does not match the one for putting down near (or the other way
  round), the cube is let go tilted and settles flat in the plate. What the folded arm hides is looked at again with the
  arm out to one side.
- Task 1 picks up and puts down out there. Tasks 2 and 3 first bring nearer what stands too far, then work as usual: the
  slot box is towed by the bar standing in it, the post by its rod, the rings are picked up and set down. They stay near
  afterwards. `anything` keeps to the upright range.
- The slot box may be turned by any angle. If it lies crosswise far out, the fingertips first push one end of it to turn it; beyond
  35 cm the hand first takes it by its two ends and carries it in, because pushing moves it out of reach.
  Towing slides the box, the bar and the post along the desk at 3 to 4 cm/s: the way in must be free, and the mat flat.
- What the calibration brings, in 9 simulated rigs with the photo stretched by 3 to 4 %, as `aim` had left it on the authors' desk: photo
  and arm 5 to 8 mm apart beyond 33 cm before, 1 to 3 mm after. In 45 layouts of task 1 the cube landed 4.5 mm from the
  middle of the plate instead of 8.5, and no grip missed (8 did before). The 4 rigs without that error were left as they
  were.
- Stretched out, the joints are much stiffer, the base joint most. So the arm moves differently there: it goes down and comes
  up with the shoulder alone, travels with every joint on a straight line of its own, and learns on the way how much push
  each joint takes. It must not shake, stand still or lash out; if it does, say so (`runs/fault_*.npy` holds what the
  joints did before a fault).
- **On the real arm so far:** the first calibration out there (2026-12-31) put the cube down at 7 of 21 places, shook above
  it, lashed out twice and broke off. The moves above were written after that and have not run on the real arm yet, nor
  have the tasks that far out.

How often it works in simulation, with layouts spread evenly over all that the arm reaches and the camera shows whole (41 cm
out, up to 90° to both sides). Tasks 2 and 3 with weights and friction at random and the photo 2.5 mm off. "Harder" is `trials.py
sim --harder`, closer to a real arm: in all three tasks the photo is off and the friction random, and the gripper also tires, the
clamped base gives a little and the joints are stickier; in tasks 2 and 3 the wrist camera sits a bit askew as well.

| | Done | Harder |
|---|---|---|
| Task 1, cube turned any way, plate just as far | 40 of 40 | 40 of 40 |
| Task 2, box turned by any angle | 80 of 80, 24 of them with the box lying crosswise | 40 of 40 |
| Task 3, post and both rings | 40 of 40 | 35 of 40: mostly the tall ring is lost while it is brought nearer |

Nothing was called done that was not. In 176 more layouts of tasks 2 and 3, drawn freely and run shortly before this
version, one failed: a box at the very end of the reach. Bringing one thing nearer takes about 25 seconds.

With joints as stiff as they turned out to be on the authors' arm (`SimWorld(stiff=0.29)`), a tiring gripper and a base that
gives a little: task 2 19 of 20, task 3 17 of 20 (one of the three had both rings
on the post, but the flat one askew, which the simulator does not count). The moves used until then: 8 of 10 each.

### 9. Shut down

```bash
uv run python -m gso101.service rest
```

```bash
uv run python -m gso101.service release
```

```bash
uv run python -m gso101.service stop
```

## Scored trials

For numbers you publish, do not count runs by hand. `tools/trials.py` draws random starting layouts from a recorded seed,
names the exact commit, and writes down every trial, failures included.

<img src="docs/trial_layouts.jpg" width="520" alt="Ten numbered outlines of the slot box, spread over a coloured half ring around the arm">

The layouts cover what the arm can do, not only where it is easy. With the farther reach switched on
([Reaching farther](#reaching-farther-optional)), the whole area where the arm gets to and the overhead camera sees the thing
is cut into as many pieces of the same size as there are trials (the colours above), near and far, from left to right. Each
piece gets one random spot, whether or not the program manages it there. In task 1 the cube is also turned by anything from
-45° to 45° and the plate is spread like the cube; in task 2 the box is turned by anything from -90° to 90°, a large and a
small angle by turns; in task 3 each ring is spread like the post. Without the farther reach every task keeps within 25 cm, half of
the layouts on each side of the arm.

The layouts above are the authors'. **Draw your own**: where things may stand depends on your camera and your arm. Say to a
coding agent (Codex, Claude Code, Cursor or another) in this folder: "Draw test layouts for my desk"; what it has to do is
written in [.agents/skills/test-layouts/SKILL.md](.agents/skills/test-layouts/SKILL.md). Or do it by hand:

```bash
uv run python tools/trials.py plan --task cube_plate --n 10    # also slot_swap, ring_stack; without an arm add --sim --far 420
```

It writes the plan and `layouts.jpg`, all of them in one picture of your desk. Fix the plan in the history before the first trial:

```bash
git add results && git commit -m "trial plan: cube_plate"
```

```bash
uv run python tools/trials.py sim results/<folder> --jobs 4    # the same layouts in simulation, under a camera hung like yours
```

Add `--harder` for a simulation closer to a real arm: weights and friction at random, the photo 2.5 mm off, a gripper that
loses most of its force after pushing for 1.7 s, a base that gives a little, joints as sticky as recorded on the authors' arm. It is recorded on its own.

Then, with the arm service running with `--motion`, repeat for each trial:

```bash
uv run python tools/trials.py next results/<folder>            # a picture of where to put the things
```

```bash
uv run python tools/trials.py go results/<folder>              # checks they are there, then the arm moves
```

```bash
uv run python tools/trials.py judge results/<folder> yes       # or no, with --note "what happened"
```

`report` then writes `results/<folder>/report.md`. It enforces the rules: fixed-rule decisions only (no Gemini, no neural
network, the learned tipped-ring classifier off); nothing runs unless the code is exactly the version in the plan; each
trial starts without memory of earlier ones; trials run in order and none can be repeated or skipped. The person at the
arm judges success by the criterion written into the plan. Videos stay out of git; the records hold their fingerprints.
How the code got here: [ITERATIONS.zh-CN.md](ITERATIONS.zh-CN.md) (Chinese).

## What carries over from the authors' rig

| Setting | Where | On your rig |
|---|---|---|
| Serial port, camera devices, calibration file, camera position | `config/rig.local.yaml` | **fill in** |
| Object sizes | `config/tasks/*.yaml` | **measure**, then `measured: true` |
| Overhead camera lens and position | `tools/guide.py`, or `tools/self_calibrate.py` | **calibrate** (3 photos), or let the arm do it |
| Base position | `tools/find_base.py` | automatic |
| Folded rest pose (`arm.rest_deg`) | `config/rig.yaml` | check with `tools/preflight.py`; change in `rig.local.yaml` |
| Joint zeros, table height | `tools/calibrate.py arm`, or `tools/self_calibrate.py` | **calibrate** (the arm moves) |
| Wrist camera lens and position | `tools/calibrate_wrist.py` | **calibrate** (the arm moves) |
| Wrist camera's view of the desk (task 3, also used by task 2) | `tools/check_wrist.py --save` | **calibrate** (the arm moves) |
| Areas the arm hides in photos (`arm_shadow_mm`, `aside_shadow_mm`) | `config/rig.yaml` | check with `calibrate.py check`; change if your camera sits elsewhere |
| Joint friction and sag (`motion.friction_deg`, `support_deg_per_nm`), wrist camera weight | `config/rig.yaml` | start with them; measure again only if moves jerk or land off |
| Gripper conversion, workspace, speeds | `config/rig.yaml` | keep; `gripper.closed_pct` should be close to what your closed gripper reads |
| Base-collision margin of the wrist camera (`NOOK`), grasping heights (`feel:`) | code and task files | keep unless your camera mount is larger |
| Tipped-ring classifier (`turned_classifier`) | `config/rig.yaml` | leave off unless your rig looks like the authors' |

## Safety

- The arm moves on its own. Keep the power switch in reach and watch it. `python -m gso101.service hold` stops it where
  it is, but it is not a substitute for cutting the power.
- Before any torque, the program checks the port, that no other program uses it, that the calibration file matches the
  servo registers, the servo settings, the temperatures and that every joint reads within its calibrated range. If
  anything is off it writes nothing and stops. It also reads the starting goal back before switching the torque on.
- A background service holds the arm: if a task program crashes, the arm stays where it is instead of dropping.
- After bumping the camera, the base or the mat, calibrate again (steps 5 and 6, or `tools/self_calibrate.py`).
  `tools/calibrate.py check` shows whether the picture still lines up, `tools/self_calibrate.py --check` says so.

## Troubleshooting

| What you see | What to do |
|---|---|
| `... is not set: copy config/rig.example.yaml ...` | Fill in `config/rig.local.yaml` (step 3). |
| `follower port ... not found`, `... camera ... not found` | Check the cable and the power, and the paths in `rig.local.yaml` against `ls /dev/serial/by-id/` and `ls /dev/v4l/by-id/ /dev/v4l/by-path/`. |
| `... is in use by process N` | Another program (LeRobot, an earlier guide or service) holds the port or camera: stop it. `python -m gso101.service stop` stops the service. |
| `the calibration file does not match what the servos store` | The path points to another arm's file, or the arm was calibrated again since. Point to the right file, or run `lerobot-calibrate` again. |
| `servo settings differ from LeRobot's` | Another program changed them. Connect once with LeRobot (e.g. `lerobot-calibrate`, choosing to keep the existing file), then retry. |
| `could not connect to the servos` | Check the servo power and cables. The message names the servos that do not answer; each needs its id set (`lerobot-setup-motors`). |
| `joints outside their calibrated range` | A joint turned by hand past its end reads a whole turn off: switch the servo power off and on. If it stays, run `lerobot-calibrate` again. |
| `the servos did not take the starting goal` | A lost packet: try again. If it keeps happening, check the serial cable. |
| Permission denied on `/dev/ttyACM*` | Add yourself to the `dialout` group (and `video` for cameras), then log in again. |
| A camera cannot be set to 1280×720 or 30 fps | Check with `v4l2-ctl --list-formats-ext`; set `cameras.<name>.fps` in `rig.local.yaml` to a rate it offers, or use another camera. |
| The guide does not see the sheet | Flatten it, avoid glare, keep it fully in view. If the orange boxes are far off, check `above_mm` and `turn_deg`. |
| The guide says a sheet is not flat, or gets stuck | Paper curls: press it flat, or weigh the corners down outside the pattern. All three photos are saved in `runs/<time>_camera/`. |
| `find_base.py`: model and photo disagree / cannot pin down | The arm must be folded, uncovered and clearly visible; re-check the typed distance to the base. |
| `calibrate.py arm` ends with `error too large` (mean above 3 mm or worst above 6 mm) | Keep only the cube on the desk, check the sizes in `cube_plate.yaml`, and run it again. |
| Objects are not found, or "unclear" | Use the green mat, avoid strong glare and dark corners; before scored trials `tools/trials.py next` says which spots are too dark. If task 2 cannot tell which slot the bar is in, switch off a light so the empty slot shows a shadow (or stick blue tape on top of the bar). |
| `nothing of the right size on the table` (or `no blob of the right colour and size`), though the cube is in view | Glare is washing out its top face. Move, dim or shade the light, or move the cube off the bright patch. During the arm calibration fix the light itself: the arm puts the cube down on both sides. |
| Grasps miss on a rig that worked before (`after closing the finger gap is only 3 mm, cube was missed`) | The camera, the base or the mat has probably moved. Run `tools/calibrate.py check`: if the blue line no longer runs through the base, move it back, or shut down the service (step 9) and do steps 5 and 6 again. Or let the arm find the camera again: `tools/self_calibrate.py`. |
| `self_calibrate.py`: `the outline of the arm does not fit the pictures` | Look at `outline.jpg` in its run folder. The mat must be green and reach under the whole arm, the arm must not be green, and nothing may cover it. Then try again, or go by hand (steps 5 and 6). |
| `calibrate_wrist.py`: only N pictures showed the sheet | The sheet must be straight ahead and visible to the wrist camera when the hand is above it. |
| `calibrate_wrist.py`: `not saved: ...` | The line says what is wrong: the sheet is not flat, something moved during the run, the overhead camera and the arm (steps 5 and 6) are off, or the hand could not lean or rise because something stood in the way. The pictures are kept. |
| Grasps always off to one side, or "the post is not in the ring" again and again | The wrist camera's view of the desk was never calibrated, or the camera was bumped or pulled by its cable: run `tools/check_wrist.py --save` (uses task 3's post and rings), or `tools/calibrate_wrist.py` again. |
| A ring pops out as the fingers close, or `the fingers closed to 3 mm apart, did not catch` | Photo, arm and wrist camera disagree by a few mm, and the fingers have only 8 mm to spare. Run `tools/check_wrist.py --save`, then `run.py --task ring_stack --practice aim`. |
| `the rings on the post are in the wrong order` although they are right | Check by eye. The program reads the stack in the overhead photo, and a calibration can come out poor for things high above the desk. Redoing steps 5 and 6 with the sheets pressed flat may fix it. |
| `no Gemini key found` / quota exhausted | Put the key in `.env`; the free tier allows 20 calls a day. Use `--brain local` meanwhile. |
| The simulator fails to create a rendering context | `MUJOCO_GL=osmesa` (with OSMesa installed) or use a machine with a GPU. |

## Repository layout

| Path | Contents |
|---|---|
| `AGENTS.md` | what a coding agent needs to guide someone through this |
| `run.py` | entry point for the tasks |
| `config/` | shared settings (`rig.yaml`), your rig (`rig.local.yaml`), tasks |
| `gso101/brain.py` | Gemini and the rule-based decider |
| `gso101/skills.py`, `motion.py`, `kinematics.py`, `safety.py` | pick and place, the executor, path checks |
| `gso101/camera_cal.py`, `table.py`, `vision.py`, `arm_cal.py`, `far_cal.py`, `hand_eye.py`, `wrist*.py` | calibration and finding things |
| `gso101/outline.py`, `self_cal.py` | the arm calibrates itself |
| `gso101/swap*.py`, `slot*.py`, `drag.py` | task 2 |
| `gso101/fetch.py`, `reach.py` | bringing far things nearer; where things may stand |
| `gso101/rings.py`, `stack*.py`, `unstack.py`, `upright.py`, `cycles.py`, `seek.py`, `aim.py`, `checks.py` | task 3 |
| `gso101/things.py`, `anything*.py` | any sentence |
| `gso101/record.py` | what every run was made with: commit, settings, calibration |
| `gso101/real.py`, `service.py`, `film.py`, `hardware/` | the real arm: checks, background service, recording, servo and camera drivers |
| `tools/` | calibration and checking tools |
| `sim/` | the simulator |
| `tests/` | offline tests, with a few photos from the authors' desk |
| `runs/` | photos, videos and logs of every run (created, not committed) |
| `results/` | scored trials: plans, records, reports (committed) |

## Acknowledgements and license

Code: Apache License 2.0, Copyright 2026 XuyangZz (see [LICENSE](LICENSE)). The arm model in `sim/assets/` comes from
TheRobotStudio and Ekumen, also Apache-2.0: see [NOTICE](NOTICE).

The method is heuristic learning in Jiayi Weng's sense ([Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/),
[Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/)): a coding agent changes code from
feedback instead of training weights. Agents had already improved robot programs on real hardware this way, for example
[ENPIRE](https://arxiv.org/abs/2606.19980). What this repository adds: three manipulation tasks written that way on a
low-cost SO-101 arm with nothing clamped down, the record of its iterations, and a harness that scores a frozen version on
random layouts. The code was written by Claude Code (Claude Opus 5.6 and Sonnet 5.6), with part of task 3 by Google
Antigravity. Gemini Robotics-ER is an optional decider at run time and takes no part in scored trials.
