---
name: test-layouts
description: Draw test layouts for this person's own SO-101 desk - the fan-shaped area where things may stand, and random starting positions spread evenly over it, near and far, left and right, at all angles - then try them in simulation or run them as scored trials. Use when someone wants to draw a test or exam picture, see the working range, measure a success rate, or check the published version with fresh random layouts. Works without a robot arm too.
---

# Test layouts for your own desk

You make two pictures and a plan file: where things may stand on this desk, and n random layouts spread evenly over it.
The layouts and results already in `results/` are the authors'. Do not reuse them as this person's: their camera, their reach
and their objects are different, so draw new ones.

Run everything from the project folder. Nothing in steps 1 to 4 moves an arm. Talk to the person in their language.

## 1. Real desk or simulated desk?

```bash
uv sync
uv run python tools/preflight.py --task cube_plate        # or slot_swap, ring_stack: which task do they want to test?
```

- **Their desk** if preflight says `[ ok ]` for the overhead camera and arm calibration. Go on with step 2.
- **The simulated desk** if there is no arm, or it is not calibrated yet. Say so, skip step 2, and add `--sim --far 420` to
  the `plan` command of step 3.

## 2. The range on their desk

```bash
uv run python tools/range.py
```

Open the picture it names (`drawn: …_range.jpg`), show it to them, and tell them what the printed lines say:

- green: the upright hand gets there; orange: only with the hand leaning out (`workspace.far_mm`); red: not usable, because the
  camera does not see a thing there whole or the folded arm is in the way
- how much of what the arm reaches is usable, and what the last line suggests for the camera

Without `far_mm` the layouts stay within 25 cm. To cover the whole reach the base has to be clamped and calibrated farther
out: README, "Reaching farther". That moves the arm; do not start it as part of drawing layouts.

## 3. Draw the layouts

```bash
uv run python tools/trials.py plan --task cube_plate --n 10                     # their desk
uv run python tools/trials.py plan --task cube_plate --n 10 --sim --far 420     # the simulated desk
```

It writes `results/<time>_<task>/plan.json` and `layouts.jpg`. Open `layouts.jpg` and show it: the number is the trial; the area
is cut into n pieces of the same size, one random spot in each. `uv run python tools/trials.py show results/<folder>` lists all
positions in words and makes the picture again (`--photo x.jpg`: on a picture from the overhead camera of your choice).

If it refuses:

| It says | Do |
|---|---|
| `commit the code first` | the plan names the version it is for. Look at `git status` with them; commit their changes. Do not get round it with `--allow-changes`: such a plan does not count |
| `measure your objects` | they measure (README step 4). If their parts have exactly the sizes in the task file: `measured_tasks: [cube_plate]` in `config/rig.local.yaml` |
| `check the camera cable` | README, "Reaching farther", point 2 |

**Draw once.** Do not draw again because a layout looks hard, do not leave any out, do not edit `plan.json`: that would make the
success rate worthless. Draw a new plan only for a reason that has nothing to do with how hard it is (the camera or the
base was moved, the code changed), say which, and keep the old one. Then fix it in the history, before the first trial:

```bash
git add results/<folder> && git commit -m "trial plan: cube_plate"
```

## 4. Try them in simulation

```bash
uv run python tools/trials.py sim results/<folder> --jobs 2     # about 2 GB of memory per job
uv run python tools/trials.py report results/<folder>
```

The same layouts under a camera hung like theirs. A failure here is worth knowing; it is no reason to draw again.

## 5. On the real arm

This moves the arm. Follow the safety rules in AGENTS.md: they stand at the power switch and say yes to every single run.
For each trial `next` (a picture of where the things go), they place them, `go`, they say whether it worked, `judge`; at the end
`report`. README, "Scored trials", explains the rules it enforces.

## When you are done, tell them

- how many layouts, how many of them near (within 30 cm) and far, left and right, and the seed
- where `layouts.jpg` and `plan.json` are, and which commit the plan names
- if they were run: how many worked, in simulation and on the arm separately, failures included. A result from simulation is
  not a result on the arm; say which it is
