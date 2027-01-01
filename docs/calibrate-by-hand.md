# Steps 5 and 6 by hand

[简体中文](calibrate-by-hand.zh-CN.md) · back to the [README](../README.md#5-and-6-calibrate-the-overhead-camera-and-the-arm)

Take this way if the arm's self-calibration does not work on your rig, or if you want to compare. You need the printed sheet, a ruler
and the cube. As long as the camera, the base and the mat do not move, you do this once.

## Before you start

In `config/rig.local.yaml`, `cameras.top.rough` says where you mounted the overhead camera, measured with a tape:

- `above_mm`: forward (the distance in front of the base's front edge **plus 65**), left of the base's centre line, and height above the
  desk. **Measure the height to about 1 cm**: a flat sheet cannot show the focal length, so the height has to.
- `turn_deg`: 0 if the arm appears at the bottom of the picture, 90 if on the left, -90 if on the right.

## Step 5. The overhead camera

The camera only sees pixels; the arm only understands millimetres. Every square on the sheet is exactly 27 mm, so three photos of it
tell the program where each point of the picture is on the desk.

The arm stays folded and does not move in this step. Leave its power supply on: `find_base.py` reads the joint angles. If a service from an earlier
session is running, shut it down first ([step 9](../README.md#9-shut-down)).

1. Take everything off the desk. Measure the printed sheet: the line at the bottom right must be exactly 100 mm long, the
   black-and-white field 270 mm by 189 mm. If not, print it again at "actual size".
2. Start the web guide on the computer with the cameras, then open http://localhost:8766 (there is a demo button if you want to
   watch first):

   ```bash
   uv run python tools/guide.py
   ```

   The page is only served to that computer. From another one: `ssh -L 8766:localhost:8766 you@host`.
3. **Photo 1.** Lay the sheet flat straight ahead of the gripper, 1 to 2 cm from the fingertips, **the edge with text facing the arm**.
   When the page says it is in place, measure from that edge to the front of the base (100 mm on ours), type it in and press
   **Take photo**.
4. **Photos 2 and 3.** Move the sheet into the orange box on the left, then on the right. Take your hands away: a beep means the photo is
   taken, and the page moves on by itself.
5. On the last page, if the thick blue line runs through the middle of the base, press **Yes, finish**.
6. Take the sheet away without touching the arm, then run (about half a minute):

   ```bash
   uv run python tools/find_base.py
   ```

   It finds where the base really is from the arm's shape, which corrects a sheet laid a few degrees crooked.

**It worked if** the page reports something like `camera 557 mm above the desk, error 0.36 px` (ours; up to 0.6 px is good),
`find_base.py` ends with `saved into the calibration file`, and in `runs/<time>_base/overlay.png` the red and yellow lines lie on the
arm's edges.

## Step 6. The arm (it moves)

The servos' zeros differ from the model by a few degrees, too much to grasp with. The arm touches the desk to measure its joint zeros
and the desk height, then puts the cube down in several places and looks where it really landed.

**Lay out the desk.** Only the cube: take away the plate, the sheet and everything else. Put the cube **front left** of the arm, about level with
the folded fingertips and 12 to 15 cm to their left. Straight ahead is where the arm touches the desk, so keep that area empty:

![Where to put the cube for the arm calibration](arm_cal_layout.jpg)

Stand by the power switch, then:

```bash
uv run python -m gso101.service run --real --motion   # terminal 1, keep it running
uv run python tools/calibrate.py arm                  # terminal 2, about 4 minutes
```

What you should see:

1. The gripper closes and touches the desk lightly about a dozen times, near points first.
2. It picks up the cube, opening a little wider this first time, and puts it down in 9 places, looking at it after each.
3. It goes back to the folded pose.

**It worked if** the last line says `passed, you can run the tasks`: the mean error is at most 3 mm and the worst at most 6 mm (ours:
1.6 and 3.2).

Nothing to worry about: a far point may be skipped (`did not feel the table`), and while the fingers hold the cube, terminal 1 reports
`gripper: has held something for a while, its overload protection now limits the force (normal)`.

**If it stops halfway** with `cannot see the cube after putting it down`, fix the light ([troubleshooting](troubleshooting.md)), **put the
cube back front left** (it may now lie where the arm touches the desk), and run `calibrate.py arm` again.

## Check by eye

```bash
uv run python tools/calibrate.py check   # saves a picture with the coordinate grid; nothing moves
```

- The thick blue line should run through the middle of the base.
- The folded arm should lie inside the red outline. If your camera sits elsewhere than ours, edit `arm_shadow_mm` in
  `config/rig.local.yaml`.
- With `workspace.far_mm` set, an orange line shows what has to be clear before `calibrate.py far`.

## Afterwards

Go on with [step 7](../README.md#7-calibrate-the-wrist-camera) for tasks 2 and 3, or with [step 8](../README.md#8-run-the-tasks) for task 1. After
bumping the camera, the base or the mat, do both steps again, or let the arm find the camera: `tools/self_calibrate.py`. Its `--check`
only notices movements of more than 3 cm after a calibration made with the sheet, because that one is not exact at the height of the
folded arm.
