# heuristic-learning-swap-stack-so101

Three manipulation tasks on a low-cost SO-101 arm, written by **heuristic learning**: coding agents write the program, look at
what went wrong in simulation and on the real arm, and change the code. Everything the arm does is code. No neural network
runs, no demonstrations were recorded, no policy was trained.

[简体中文](README.zh-CN.md)

![Three tasks on the real arm](docs/three_tasks.gif)

*The real arm. **1**: a cube 38 cm away goes into the plate. **2**: the bar goes into the other slot, seen from the wrist camera.
**3**: two rings go onto the post, also from the wrist. Number 2 is a scored trial. Numbers 1 and 3 are from an unscored rehearsal;
cut from 3 are the first five tries with the flat ring and the way to the tall one. Sped up 2 to 5 times.*

## Results

| Task | Scored on the real arm | Rehearsal on the real arm, not scored<br>([all twelve runs](docs/results.md#rehearsal-on-the-real-arm-not-scored), to 1 January 2027) | Simulation, 10 random layouts<br>(commit `66d8996`) |
|---|---|---|---|
| **1 · `cube_plate`**<br>cube into the plate | not yet | near: done, 3 mm from the plate's middle<br>both things 38 cm out: done, 5 mm | 10 of 10 |
| **2 · `slot_swap`**<br>bar into the other slot | **9 of 10**<br>v1.1, commit `aeb873e`, box near the arm | near: done<br>33 and 39 cm out: done<br>40 to 41 cm out: **failed** three times, and said so | 10 of 10 |
| **3 · `ring_stack`**<br>two rings onto a post | not yet | near: done, then **failed**, then done<br>all three things 38 to 41 cm out: done | 10 of 10 |

**What counts as done** was written down before the first trial. Task 1: the middle of the cube is within 35 mm of the middle of the
plate. Task 2: the bar stands fully down in the other slot, the box flat on the desk. Task 3: both rings are fully down on the
standing post, the flat one below. In all three nobody touches anything after the start.

**Scored** means: ten random layouts, drawn and committed before the first of them runs; the code stays frozen; every trial is kept,
failures too. The ten of task 2 ran with commit `aeb873e`: [layouts, photos and report](results/20261230_223903_slot_swap/report.md).
The one that failed was broken off when we restarted our own control page. That version could only work within 21 cm, on about a tenth of the desk
the arm reaches, and its ten layouts were drawn from there, leaving out those its planner could not do. Since v2 they are drawn from the whole
reach, whether or not the program manages it there. Still to come: tasks 1 and 3, and task 2 over the whole
reach.

**Our layouts** cover everything the arm reaches and the camera sees, near and far, at all angles. These are the thirty that this
version ran in simulation ([1](results/20270101_090150_cube_plate/report.md), [2](results/20270101_090154_slot_swap/report.md),
[3](results/20270101_090200_ring_stack/report.md)), each task ten of ten, and ten, ten and nine of ten under harder conditions (weights and friction at random, the photo
2.5 mm off, a gripper that tires, a base that gives, sticky joints). The rehearsal shows why that does not replace the real arm.

![Ten layouts for each task](docs/layouts.jpg)

*The number is the trial. 1: orange the cube, blue the plate. 2: orange the slot the bar starts in. 3: white the post, blue the flat
ring, orange the tall one.*

Older versions also ran on the arm with nobody helping: 30 round trips of task 2 in a row; of task 3 first 31 of 36 rounds, after changes 11 of 12.
Those and all other measurements, the less good ones too, are in [docs/results.md](docs/results.md). Write-ups with videos:
[task 1](https://xuyangzz.github.io/projects/so101-cube-plate.en.html),
[task 2](https://xuyangzz.github.io/projects/so101-slot-swap.en.html),
[task 3](https://xuyangzz.github.io/projects/so101-ring-stack.en.html).

## Three ways to use this repository

| You have | Start with |
|---|---|
| only a computer | [Try it in simulation](#try-it-in-simulation) |
| an SO-101 arm and two webcams | [Run it on your own arm](#run-it-on-your-own-arm), nine steps |
| a coding agent (Claude Code, Codex, Cursor or another) | open this folder with it and say the sentence below; it guides you through either of the two |

> Read AGENTS.md, tell me where this setup stands, then guide me step by step.

The agent first looks at what is set up, without moving anything, and tells you what is missing and what is known not to work well.
It does not power or move the arm without your yes. [AGENTS.md](AGENTS.md) holds these rules.

## Try it in simulation

You need [uv](https://docs.astral.sh/uv/) and a computer with Linux or macOS. On Linux the pictures are drawn with EGL; without a
GPU install OSMesa and set `MUJOCO_GL=osmesa`.

```bash
git clone https://github.com/XuyangZz/heuristic-learning-swap-stack-so101.git
cd heuristic-learning-swap-stack-so101
uv sync
```

**Watch it.** Random layouts one after another, in your browser at http://localhost:8765:

```bash
uv run python -m sim.watch --task slot_swap --far
```

`--task ring_stack --far` and `--task cube_plate` show the other two. If the computer is a remote one, forward the port:
`ssh -L 8765:localhost:8765 you@host`.

**Count how often it works.** Draw ten random layouts, then run them (about 2 GB of memory per job):

```bash
uv run python tools/trials.py plan --task slot_swap --n 10 --sim --far 420
uv run python tools/trials.py sim results/<the folder it names> --jobs 2
```

Add `--harder` to the second line for the harder conditions described above.

**Rehearse the real-arm procedure.** Worth doing once before you power your own arm. The same programs, the same background
service, a simulated arm behind it:

```bash
uv run python -m gso101.service run --sim   # terminal 1
uv run python tools/self_calibrate.py       # terminal 2: the arm calibrates itself, about 9 minutes
uv run python run.py --yes                  # terminal 2: the cube into the plate
uv run python -m gso101.service stop
```

## Run it on your own arm

### What you need

| | |
|---|---|
| **Arm** | An SO-101 follower with six STS3215 servos, assembled and calibrated with LeRobot. No leader arm. |
| **Overhead camera** | A USB webcam with 1280 × 720 MJPG at 30 fps, looking straight down from about 55 cm. Where you hang it [decides how much of the desk you can use](#what-decides-where-things-may-stand). |
| **Wrist camera** | The same kind of webcam on the gripper, looking at the fingertips (the SO-ARM100 project has printable mounts). Tasks 2 and 3. |
| **Green mat** | Plain, matte and **green**, under the whole work area. Things are found because they are not green. |
| **Objects** | Task 1: a cube of about 3 cm and a white paper plate of about 14 cm. Tasks 2 and 3: [white printed parts](docs/parts), STL files and sizes included. |
| **Calibration sheet** | [docs/calibration_board_A4.pdf](docs/calibration_board_A4.pdf) on A4, landscape, at "actual size", not "fit to page". Check it with a ruler: the black-and-white field is 270 × 189 mm. For task 1 alone you do not need it if the arm calibrates itself. |
| **Computer** | Linux, with USB ports for the arm and both cameras. |
| **Power switch** | Something in reach that cuts the arm's power **at once**. |

### Safety

- The arm moves on its own, `calibrate.py` and `check_wrist.py` as soon as you start them. Keep the power switch in reach and watch it. `uv run python -m gso101.service hold` stops it where it is,
  but does not replace cutting the power.
- Before any torque the program checks port, calibration file, servo settings, temperatures and joint ranges. If anything is off it stops.
- A background service holds the arm: if a task program crashes, the arm stays where it is instead of dropping.
- After bumping the camera, the base or the mat, calibrate again (steps 5 and 6).

### What decides where things may stand

Things may stand where three areas overlap: where the arm gets to, where the overhead camera sees them **whole**, and where the desk
is free. All three depend on how a rig is built, so yours will differ from ours. Once the camera is calibrated, this draws the
area on a picture of your own desk and says what limits it. Nothing moves:

```bash
uv run python tools/range.py
```

<img src="docs/range.jpg" width="640" alt="Where things may stand on the authors' desk">

Our desk, distances from the turning axis of the base. Green: the upright hand gets there (25 cm). Orange: only with the hand leaning
out (41 cm, [Reaching farther](#reaching-farther-optional)). Red: the arm gets there, but nothing may stand there. The red strip at the
bottom is the camera's doing: the picture ends at the turning axis, so a box at 90° would be cut in half. 78 % of what the arm reaches
is left.

| | On our desk | What it decides | If yours differs |
|---|---|---|---|
| **Camera height** | 56 cm above the desk | how much desk is in the picture | see the table below |
| **Camera place** | 30 cm in front of the turning axis, centred | which part of the desk that is | nearer to the arm shows more of the sides, farther away more of what is ahead |
| **Camera direction** | straight down, the arm at the bottom of the picture | how true places and sizes are near the edge of the picture | tilt under 15°; arm at another side: `turn_deg` |
| **Lens** | 84° × 54° at 1280 × 720 | with the height, how much desk | a narrower lens has to hang higher |
| **Base clamped** | for reaching far | whether the hand may lean out: 25 cm without, 41 cm with | not clamped: leave `workspace.far_mm` out |
| **Base joint** | turns 109° to each side | how far to the sides the arm gets | read from your LeRobot calibration |
| **Wrist camera's cable** | long enough for ±90° | whether the wrist may turn both ways | `wrist_checked`, see [step 8](#8-run-the-tasks) |
| **Folded arm** | hand straight ahead | nothing may stand right in front of it (10 cm wide, to 21 cm out) | `arm.rest_deg`, `arm_shadow_mm` |
| **Green mat** | fills the picture | where things are found | it has to cover all you want to use |
| **Free desk** | everything inside the orange line | where the hand swings, 5 to 8 cm above the desk | the arm knows nothing of walls, posts or people |
| **Light** | indoor lamps, darker in places | whether white looks white; in dim light the white box turned pink | light the whole area evenly |
| **Object sizes** | [as printed](docs/parts) | how low the fingers go | measure yours (step 4) |
| **Calibration** | near: steps 5 and 6; far: `calibrate.py far` | whether the hand arrives where the picture says | do the far one before anything beyond 28 cm |

**How high to hang the camera.** For our lens, looking straight down, centred on the arm:

| Height | Best place in front of the turning axis | Desk in the picture | Of what the arm reaches it sees, upright / leaning |
|---|---|---|---|
| 45 cm | 20 cm | 79 × 45 cm | 88 % / 77 % |
| 50 cm | 20 cm | 88 × 49 cm | 94 % / 93 % |
| 56 cm | 22 cm | 98 × 55 cm | 100 % / 100 % |
| 65 cm | 26 cm | 114 × 64 cm | 100 % / 100 % |
| 80 cm | 26 cm | 140 × 79 cm | 100 % / 100 % |

Our camera hangs 8 cm too far out for the whole half circle, and we left it there. We have only tried 56 cm (0.8 mm per pixel); expect less
precision much higher up.

### 1. Install

```bash
sudo apt install ffmpeg v4l-utils psmisc   # and uv: https://docs.astral.sh/uv/
git clone https://github.com/XuyangZz/heuristic-learning-swap-stack-so101.git
cd heuristic-learning-swap-stack-so101
uv sync
```

### 2. Set up the arm with LeRobot

Install LeRobot in its own environment and follow its [SO-101 guide](https://huggingface.co/docs/lerobot/so101):

```bash
lerobot-find-port
lerobot-setup-motors --robot.type=so101_follower --robot.port=/dev/ttyACM0
lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=my_follower
```

While calibrating, move every joint except `wrist_roll` to **both ends** of its travel: this program takes the middle as zero. The last
command prints where it saved the calibration file; you need that path in step 3. (Tested with LeRobot 0.6.1. This program does not
import LeRobot; it checks that the servos hold exactly the values of that file.)

### 3. Describe your rig

```bash
cp config/rig.example.yaml config/rig.local.yaml
ls -l /dev/serial/by-id/                  # the arm's port
ls -l /dev/v4l/by-id/ /dev/v4l/by-path/   # the cameras: take the ...-video-index0 links
```

Fill in `config/rig.local.yaml`; the comments in it say what goes where. Two identical webcams often share one `by-id` name: use
`by-path` then, and keep each camera in its USB port. Then fold the arm into its rest pose, where it must stay by itself with the power off:

<img src="docs/rest_pose.jpg" width="400" alt="The folded arm from the side: upper arm and forearm lie back over the base, the hand points forward and down">

These are 0, -101, 93, 55 and 0 degrees from the base to the wrist (`arm.rest_deg`). Switch the power on and run the read-only check:

```bash
uv run python tools/preflight.py --servos
```

Its last line names the next step that is missing. Add `--task ring_stack` (or another task) to ask about that one.

### 4. Measure your objects

Enter **your** sizes in `config/tasks/cube_plate.yaml` (for tasks 2 and 3 also `slot_swap.yaml` and `ring_stack.yaml`), then set
`measured: true`. Until then the real arm refuses to run that task. [docs/ring_sizes.svg](docs/ring_sizes.svg) shows the 11 sizes task 3
needs.

### 5 and 6. Calibrate the overhead camera and the arm

The program has to know where the overhead camera is, what lens it has, how far off the joints are and how high the desk is. There are
two ways; take one.

| | The arm calibrates itself | [By hand](docs/calibrate-by-hand.md) |
|---|---|---|
| You need | a cleared desk | the printed sheet, a ruler, the cube, a cleared desk |
| You do | say yes and stay at the power switch | lay the sheet in three places, measure one distance, put the cube down, stay at the switch |
| After a bump | the same command again, about 3 minutes | both steps again |
| Fingers off, over 19 places on our arm | 2.1 and 2.2 mm on average in two runs, 4.7 at most | 2.5 mm on average, 6.4 at most |

**The arm calibrates itself** by posing under the overhead camera: the program lays the outline of the arm's 3D model over the arm in the
pictures, which tells where the camera is and how far off the joints are. In between, the closed fingers touch the desk lightly in six places.

Clear the desk in front of the arm: nothing taller than 4 cm within 35 cm of the base, nothing at all straight in front of the folded gripper,
no hands or sleeves in the picture. The wrist turns up to 95° either way: see that the wrist camera's cable has the slack. Stand by the
power switch, then:

```bash
uv run python -m gso101.service run --real --motion   # terminal 1, keep it running
uv run python tools/self_calibrate.py                 # terminal 2, about 5 minutes
```

**It worked if** it says `passed, saved into the calibration file`, and in `runs/<time>_self_calibration/outline.jpg` the red line runs
along the edges of the arm. If it does not trust its own answer, it says why and saves nothing; then go [by hand](docs/calibrate-by-hand.md). So far
it has run on one real arm, ours.

When the camera or the base may have moved, `--check` tells you without moving the arm; the command without `--check` then finds the camera again. Use
`--all` after repairs or on another desk.

### 7. Calibrate the wrist camera

For tasks 2 and 3. Lay the whole sheet straight ahead of the arm, where the overhead camera sees it, with the service still running:

```bash
uv run python tools/calibrate_wrist.py   # a few minutes, up to 90 poses
```

**It worked if** it ends with `saved to config/wrist_camera.json`, and in `runs/<time>_wrist_camera/fingers.jpg` the orange shapes lie on
the two fingers. It saves only if both cameras put the sheet in the same place, within 5 mm; if not, it prints `not saved:` and why.

It also prints how far your arm leans sideways and how long its own millimetres are, two things no joint reading shows. Both are allowed for; you
need not do anything about them. The pictures are kept: if you calibrate the arm again later and neither camera has moved, add
`--again runs/<time>_wrist_camera` and it solves from them once more, without moving the arm.

### 8. Run the tasks

Start with the things near the arm, within 25 cm of the base but not right in front of the folded gripper. Before each step the program
says what it is about to do and asks `Go ahead? [y/N]`. **The arm may already move before the first question:** when something is missing in the photo, it
swings to one side and takes another. Photos, video and the log of every run are in `runs/`.

**Task 1, the cube into the plate**

```bash
uv run python run.py
```

It worked if it says `local check: passed`.

**Task 2, the bar into the other slot.** The box may be turned by any angle. For the first runs put it in the green area of
[docs/slot_box_area.jpg](docs/slot_box_area.jpg), slots towards the base, where it needs no dragging. Practise the first half until it
works three times in a row, then the whole swap:

```bash
uv run python run.py --task slot_swap --practice pull --times 3    # pull the bar out, put it back
uv run python run.py --task slot_swap --practice shift --times 3   # also move above the other slot
uv run python run.py --task slot_swap --times 3
```

Until you have checked by hand, with the power off, that the wrist camera's cable is long enough with the wrist turned to -90°, the arm
only turns one way and cannot take the box at every angle. Then put `wrist_checked: true` into `config/rig.local.yaml`.

**Task 3, two rings onto the post.** Put the post and both rings in the green area of [docs/ring_area.jpg](docs/ring_area.jpg), at least
5 cm apart. First see that the hand backs off when it touches the desk. Then let the wrist camera and the photo learn how far they disagree;
without this the rings were squeezed out of the fingers on our arm:

```bash
uv run python run.py --task ring_stack --practice touch   # taps the free desk a few times
uv run python tools/check_wrist.py --save                 # about 1.5 minutes, high above the parts; starts at once
uv run python run.py --task ring_stack --practice aim     # about 3 minutes, puts a ring down here and there
```

Then practise and stack:

```bash
uv run python run.py --task ring_stack --practice pick --times 3
uv run python run.py --task ring_stack --practice hover --times 3
uv run python run.py --task ring_stack
```

**Unattended rounds**, only after many supervised successes: add `--cycles 30` to task 2 (there and back) or task 3 (stack and take apart). The
arm repairs what it can, rests when a servo gets hot, and stops after repeated failures or when you create a file named `STOP` in the
run folder.

### Reaching farther (optional)

With the hand upright the programs stop 25 to 28 cm from the arm. Leaning out, it gets to 41 cm: task 1 then picks up and puts down
out there, tasks 2 and 3 first bring nearer what stands too far and then work as usual. On the real arm each task has worked
out there once or twice so far, see [Known gaps](#known-gaps). If you stay near the arm, skip this part.

1. **Clamp the base to the desk.** Stretched out, the arm's own weight tips a base that merely stands there. Clamp and cables must stay within
   9 cm to either side of the base's middle, and below 5 cm where they stick out: the hand now works there too.
2. **Look at the wrist camera's cable.** With the power off, turn the wrist to -90° by hand: the cable must not be taut.
3. **Set the reach** in `config/rig.local.yaml`:

   ```yaml
   workspace:
     far_mm: 420
   wrist_checked: true
   ```
4. **Calibrate out there**, after everything else, and again after every new self-calibration or `calibrate.py arm`. Leave only the cube
   on the desk, front left, and [clear everything inside the red line](docs/far_cal_layout.jpg). First the open hand poses at sixteen places for the
   overhead camera, then it touches the desk lightly at eight, then it puts the cube down at twenty-one. If a servo gets warm, the arm folds up, waits some
   minutes and **goes on by itself**: keep your hands away. It worked if the last line begins with `passed`.

   ```bash
   uv run python tools/calibrate.py far   # about 13 minutes, starts at once
   ```

   `--hand` repeats only the poses for the camera: 2 minutes with an empty desk, on top of an earlier complete calibration.

### 9. Shut down

```bash
uv run python -m gso101.service rest      # fold up
uv run python -m gso101.service release   # switch the servos off
uv run python -m gso101.service stop
```

## Measure your own success rate

Our layouts are ours; where things may stand depends on your camera and your arm, so **draw your own**. Say to a coding agent in this
folder: "Draw test layouts for my desk." What it has to do is written in
[.agents/skills/test-layouts/SKILL.md](.agents/skills/test-layouts/SKILL.md). Or do it yourself:

```bash
uv run python tools/trials.py plan --task cube_plate --n 10   # without an arm add --sim --far 420
git add results && git commit -m "trial plan: cube_plate"     # before the first trial
```

Commit your own changes first, the sizes of step 4 for example: a plan names the exact version it is for, and is refused while something is not committed.

<img src="docs/trial_layouts.jpg" width="520" alt="Ten numbered outlines of the slot box, spread over a coloured half ring around the arm">

The area where the arm gets to and the camera sees things whole is cut into as many equal pieces as there are trials, and each piece gets
one random spot, whether or not the program manages it there. That is so with the far reach (`far_mm` set, or `--far`). Without it the layouts stay near
the arm and those the planner cannot do are left out; say so when you publish your number. For each trial, with the service running:

```bash
uv run python tools/trials.py next results/<folder>        # a picture of where to put the things
uv run python tools/trials.py go results/<folder>          # checks they are there, then the arm moves
uv run python tools/trials.py judge results/<folder> yes   # or no, with --note "what happened"
```

`tools/trials.py report` then writes the table. The tool enforces the rules: fixed rules decide, no neural network; nothing runs unless the
code is exactly the version the plan names; trials run in order, and none can be repeated or skipped. `trials.py sim` runs the same layouts
in simulation, under a camera hung like yours.

## How it works

**1. Look.** One photo from above. Whatever is unlike the green mat is cut into pieces, and a piece counts only if the outline of the known
object, drawn at its true size, fits it. That gives place and heading in millimetres:

![From a photo to positions](docs/photo_steps.jpg)

**2. Decide.** Fixed rules pick the next action. The bar is in the left slot, so it goes to the right one. The flat ring is not on the post
yet, so it comes first. If the photo is unclear, nothing moves.

**3. Plan.** The program works out the joint angles and checks the whole path before anything moves. What stands farther out than the upright
hand reaches is towed or carried nearer first.

**4. Move.** Cheap servos sag and stick. The program adds beforehand what weight and friction take away, and moves in one go, because a joint that
stops sticks.

**5. Feel.** There is no force sensor. How far the joints lag behind their targets tells when the hand touches something. While pulling the
bar out, the hand feels where the slot is, and goes by that when the photo is a few millimetres off.

**6. Check and repair.** After each step the program looks and feels again, and only then calls it done. The fingers close on nothing above a
ring to make sure it has dropped. A ring that did not go on is moved by a few millimetres and tried again; a fallen one is put right. If
nothing helps, the arm folds up and asks for a person.

## How the code got here

The method is Jiayi Weng's heuristic learning ([Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/),
[Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/)): an agent changes code from feedback instead of training
weights.

**Two numbers**

- **Zero-shot on the real arm: 9 of 10**, task 2, the first real batch of the frozen version v1.1. That code had been changed on the real arm for
  a week before it was frozen; it is not a program that had never seen one.
- **Changed after feedback from the real arm: twelve rounds** since v1 was frozen on 30 December 2026
  ([what each was](docs/results.md#rounds-of-changes-after-feedback-from-the-real-arm)).

**Some of the steps**

| What went wrong | What was changed | After that |
|---|---|---|
| **Real arm, task 1.** Setting the cube down the hand stopped and slipped, and swept 10 mm aside on the way up | One continuous motion that adds beforehand what friction and weight take away | 41 s became 28 s, 4 mm off |
| **Real arm, task 2.** The elbow sticks more than the simulator thought. With that put in, the old version managed only 23 of 49 in simulation | Near the box the elbow stays still; the wrist camera looks before the bar goes in | 416 of 416 in simulation, then 30 round trips in a row on the arm |
| **Real arm, task 3.** The film showed the arm pressing on a stuck ring until its own base lifted | Do not press. Open the fingers a little, let the ring drop, close on nothing to check | On at the first try, in simulation: 76 of 98 became 97 of 100 |
| **Real arm, stretched out.** The hand shook 4 to 9 mm, then lashed out at 830 mm/s | The joints are much stickier out there. That went into the simulator, and the far motion was rewritten | The same evening on the arm: 188 mm/s at most with the cube in the hand, shaking mostly under 3 mm |
| **Real arm, leaning far out.** The fingers slid off a ring seven times in a row and pushed it away; the simulator had never shown that | The simulated fingers were flat plates. They got the real, rounded shape, and the hand now aims beyond the middle of a thing | Done on the arm an hour later. In simulation, far rings: 20 of 20 instead of 10 |
| **Real arm, self-calibration.** 0.4 mm off in simulation, 3.5 mm on the arm | More poses close to the desk; from high up small faults grow on the way down | 2.1 and 2.2 mm |
| **Simulation, task 2.** A box lying crosswise fell over while it was dragged, and that was called done | Turn the box first. After dragging, only a bar the hand has felt counts | 24 of 24 crosswise boxes, nothing wrongly called done |

**What the simulator did not know** and was taught afterwards: how sticky the joints are, most of all with the arm stretched out; that the base
lifts when the hand presses; that photo and hand disagree by a few millimetres; that the gripper loses most of its force after 1.7
seconds; that fingers are round and stepped, not flat plates; that the wrist camera's mount hides them from above. What it still does not know: that our whole arm leans a little to
one side, which no joint shows.

The longer record, with the test limits that were loosened, is [ITERATIONS.zh-CN.md](ITERATIONS.zh-CN.md) (Chinese).

**What is borrowed, and what differs from the challenge.** We follow the rules of
[Jiayi Weng's real-robot challenge](https://x.com/Trinkle23897/status/2138391328027443515) with one exception: it asks for locomotion, and this is an arm
on a desk. Agents had improved programs on real robots this way before, for example [ENPIRE](https://arxiv.org/abs/2606.19980). Kinematics and
camera calibration are textbook methods; calibrating a camera by the arm's own outline has been done before too, for example by
[EasyHeC++](https://arxiv.org/abs/2410.09293). New here are three manipulation tasks written this way on a low-cost arm, with nothing on the desk
fixed, the record of how, and a tool that scores a frozen version on random layouts. One small learned part lies in the repository, switched off: a
linear classifier, trained on our own pictures, for a flat ring that has tipped over in the fingers. Scored trials never use it. Claude Code wrote the code (Claude Opus 5.6 and
Sonnet 5.6), Google Antigravity part of task 3. A person sets the goals, places the things, judges, and stands at the power switch.

## Known gaps

- **Tasks 1 and 3 have no scored trials yet**, and the ten of task 2 were all near the arm.
- **Far out each task has worked on the real arm only once or twice**, and the program was changed in between: task 1 at 38 cm, task 2 at 33 and 39 cm, task 3 with all three things at 38
  to 41 cm. Task 2 failed three times at 40 to 41 cm and has not worked beyond 39 cm yet. That is no success rate; the scored trials will give one.
- **The arm still moves more than it has to.** Before it fetches something from far out it first swings to the left to take a photo, and between two drags it turns away and back. That is
  being taken out.
- **Only one arm so far, ours.** Drivers, calibration and tasks have not been tried on another SO-101, with other cameras or other light.
- **A ring that was just set down can be missed** when it is gripped again: it slides a few millimetres as the fingers open.
- **After a calibration with the sheet** a correct stack of rings is often read as "wrong order". The arm's own calibration does not have this problem nearly
  as much (39 of 46 photos right, against none).
- **Green and transparent things are invisible** to it, and it knows nothing of obstacles such as walls, posts or people.

## Troubleshooting

`uv run python tools/preflight.py --servos` finds most setup problems and names the next step. The common ones after that:

| What you see | What to do |
|---|---|
| Things are not found, or "unclear" | Green mat under everything, even light, no glare on white things. |
| `the calibration file does not match what the servos store` | The path in `rig.local.yaml` points to another arm's file, or the arm was calibrated again since. |
| `joints outside their calibrated range` | A joint turned by hand past its end reads a whole turn off: switch the servo power off and on. |
| Grasps miss on a rig that worked before | The camera, the base or the mat has moved: `uv run python tools/self_calibrate.py --check`, then calibrate again. |
| Rings pop out of the fingers, or grasps are always off to one side | `uv run python tools/check_wrist.py --save`, then `run.py --task ring_stack --practice aim`. |
| The simulator cannot draw | `MUJOCO_GL=osmesa` with OSMesa installed, or a machine with a GPU. |

All messages and what to do about them: [docs/troubleshooting.md](docs/troubleshooting.md). Which settings come from our rig and which you
have to measure: [docs/settings.md](docs/settings.md).

## Extras: Gemini, and free sentences

Neither is part of the results above. Both need a [Gemini key](https://aistudio.google.com/apikey) in `.env` (copy `.env.example`), and send the photos to
Google. The free tier allows 20 calls a day.

```bash
uv run python run.py --brain gemini   # Gemini decides, same motions
uv run python run.py --task anything --brain gemini --say "put the glue stick in the plate"
```

The second runs on the real arm only and takes small objects, up to 5 cm across, 6 cm high and 100 g, not green and not transparent: 190 of 200 in simulation, not measured on a
real arm. Gemini can misread a photo; the program then asks for a person.

## Repository layout

| Path | Contents |
|---|---|
| `run.py` | runs the tasks |
| `gso101/` | the program: seeing, moving, the three tasks, calibration, the service that holds the arm |
| `sim/` | the simulator |
| `tools/` | calibration, checks, scored trials |
| `config/` | shared settings, the tasks, and your rig (`rig.local.yaml`) |
| `tests/` | offline tests: `uv run pytest -n 2` (several GB of memory per process) |
| `results/` | every plan and scored trial, also the plans that were never run |
| `docs/` | pictures, printable parts, and the longer pages linked above |
| `AGENTS.md` | rules and steps for coding agents |
| `runs/` | photos, videos and logs of your own runs (not committed) |

## License

Apache License 2.0, Copyright 2026 XuyangZz, see [LICENSE](LICENSE). The arm model in `sim/assets/` comes from TheRobotStudio and Ekumen, also
Apache-2.0, see [NOTICE](NOTICE).
