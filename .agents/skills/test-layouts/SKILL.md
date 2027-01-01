---
name: test-layouts
description: Draw test layouts for this person's own SO-101 desk - the fan-shaped area where things may stand, and random starting positions spread evenly over it, near and far, left and right, at all angles - then try them in simulation or run them as scored trials. Use when someone wants to draw a test or exam picture, see the working range, measure a success rate, or check the published version with fresh random layouts. Works without a robot arm too.
---

# Test layouts for your own desk

You make two pictures and a plan file: where things may stand on this desk, and n random layouts spread evenly over it.
The layouts and results already in `results/` are the authors'. Do not reuse them as this person's: their camera, their reach
and their objects are different, so draw new ones.

Run everything from the project folder. Nothing in steps 1 to 4 moves an arm. Talk to the person in their language. When they
ask for layouts, do just that; the full report of AGENTS.md, section 2, can wait.

`<task>` below is `cube_plate` (cube into the plate), `slot_swap` (bar into the other slot) or `ring_stack` (rings onto the
post). If they did not say which, ask, or take `cube_plate`.

## 1. Their desk or the simulated one?

```bash
uv sync
uv run python tools/preflight.py --task <task>
```

- **Their desk** if it says `[ ok ]` for "overhead camera and arm calibration".
- **The simulated desk** otherwise: no arm here, or not calibrated yet. The `FAIL` lines are about the real arm; for the
  simulated desk you can leave them.

## 2. The range

```bash
uv run python tools/range.py            # their desk
uv run python tools/range.py --sim      # the simulated desk
```

Open the picture it names (`drawn: …_range.jpg`), show it to them, and tell them what the printed lines say:

- green: the upright hand gets there; orange: only with the hand leaning out; red: not usable, because the camera does not see
  a thing there whole or the folded arm is in the way
- how much of what the arm reaches is usable, and what the last line suggests for the camera

**Orange needs preparation on a real arm** (README, "Reaching farther"), and out there each task has worked only once or twice on the authors' arm ("Known gaps"): the base clamped down, the wrist camera's cable checked at
-90°, `workspace.far_mm: 420`, and `tools/calibrate.py far`. Without that a real arm stays within 25 cm and so do the layouts for
their desk. `--sim` always shows the prepared arm. Preparing it moves the arm; do not start that as part of drawing layouts.

## 3. Draw the layouts

```bash
uv run python tools/trials.py plan --task <task> --n 10                     # their desk
uv run python tools/trials.py plan --task <task> --n 10 --sim --far 420     # the simulated desk
```

It writes `results/<time>_<task>/plan.json` and `layouts.jpg`. Open `layouts.jpg` and show it: the number is the trial; with the
hand leaning out the coloured pieces all have the same size, and one spot was drawn in each. `uv run python tools/trials.py show
results/<folder>` lists the positions in words and makes the picture again (`--photo x.jpg`: on a picture from the overhead
camera of your choice).

If it refuses:

| It says | Do |
|---|---|
| `commit the code first` | the plan names the version it is for. Look at `git status` with them; commit their changes. Do not get round it with `--allow-changes`: such a plan does not count |
| `measure your objects` | they measure (README step 4). If their parts have exactly the sizes in the task file: `measured_tasks: [<task>]` in `config/rig.local.yaml` |
| `check the camera cable` | README, "Reaching farther", point 2 |

**Draw once.** Do not draw again because a layout looks hard, do not leave any out, do not edit `plan.json`: that would make the
success rate worthless. Draw a new plan only for a reason that has nothing to do with how hard it is (the camera or the
base was moved, the code changed), say which, and keep the old one. Then fix it in the history, before the first trial:

```bash
git add results/<folder> && git commit -m "trial plan: <task>"
```

## 4. Try them in simulation

```bash
uv run python tools/trials.py sim results/<folder> --jobs 2                # about 2 GB of memory per job, half a minute per layout
uv run python tools/trials.py sim results/<folder> --jobs 2 --harder       # the same layouts, closer to a real arm
uv run python tools/trials.py report results/<folder>
```

The first is the friendly simulation: everything weighs and slides as expected. `--harder` draws weights and friction at random,
puts the photo 2.5 mm off, and lets the gripper tire, the base give a little and the joints stick as they did on the authors' arm; report both. For their own desk
the simulated camera hangs where theirs does. A failure here is worth knowing; it is no reason to draw again. Commit
`sim.jsonl`, `sim_harder.jsonl` and `report.md` with the plan: they are the record.

## 5. On the real arm

This moves the arm. Follow the safety rules in AGENTS.md: they stand at the power switch and say yes to every single run.
For each trial `next` (a picture of where the things go), they place them, `go`, they say whether it worked, `judge`; at the end
`report`. README, "Measure your own success rate", explains the rules it enforces. A plan drawn with `--sim` cannot be used here, its camera hangs
elsewhere: draw one for their desk.

## When you are done, tell them

- how many layouts, how many of them within 30 cm and how many farther, left and right, and the seed
- where `layouts.jpg` and `plan.json` are, and which commit the plan names
- if they were run: how many worked, in the friendly simulation, the harder one and on the arm separately, failures included.
  A result from simulation is not a result on the arm; say which it is
- for the simulated desk: that it assumes the prepared arm of step 2, and which of the layouts their arm could not reach without it
