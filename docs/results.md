# All results so far

[简体中文](results.zh-CN.md) · back to the [README](../README.md#results)

Three kinds of numbers, never mixed: **scored** trials (drawn and committed beforehand, code frozen, every trial kept), other runs on the
real arm, and simulation. All on one arm, ours.

## Scored on the real arm

| Date | Version | Task | Result |
|---|---|---|---|
| 30 December 2026 | v1.1, commit `aeb873e` | 2 · `slot_swap`, box 18 to 21 cm from the turning axis | **9 of 10**, 33 to 50 s each |

[Layouts, photos and report](../results/20261230_223903_slot_swap/report.md). Trial 3 failed after 7 seconds because we restarted our own control
page, which broke the run off. By the rule fixed beforehand it counts as a failure. Before trial 7 a lamp was switched back on: in the dark the white
box looked pink and was not recognised.

Plans that were drawn and never run on the arm stay in [results/](../results) too, for example four for task 2 from 31 December. The
program or the way of drawing changed before their turn came.

## Rehearsal on the real arm, not scored

31 December 2026, commit `d0d4b04`: one run each, to find out what does not work yet.

| | Layout | Result |
|---|---|---|
| Task 1 | near | done in 29 s, 3 mm from the plate's middle |
| Task 1 | cube and plate 38 cm out | done in 33 s, 5 mm from the middle |
| Task 2 | 24 cm out, a little too far for the upright hand | done in 44 s: it dragged the box nearer first, then swapped |
| Task 2 | 41 cm out, lying crosswise | **failed.** In the photo both slots looked equally white, and it tried the wrong one first. Then the leaning hand ended about 5 mm short and twisted the box away, and pushing it round moved it to 44 cm, out of reach. It stopped and asked for a person, and did not claim success |
| Task 3 | near | done in 220 s. The flat ring took six tries. It was on the post at the first one already, but the wrist camera's calibration was about 7 mm off sideways, so the program believed it beside the post and took it off again. Each try pushed the post outwards, 3 cm in all. The tall ring went on at once |
| Task 3 | far out | not run |

## Earlier, before the code was prepared for release

| Date | What | Result |
|---|---|---|
| 28 December 2026 | task 2, there and back 30 times with nobody helping | 30 of 30 rounds. In six of them it repaired something: put the bar in again, or dragged the box back |
| 26 December 2026 | task 3, stacking and taking apart with nobody helping | 31 of 36 rounds |
| 28 December 2026 | the same after changes | 11 of 12 rounds; in the twelfth a person had taken a ring away |

On 29 and 30 December the release code itself ran for the first time, a few runs each: task 1 once with Gemini deciding, task 2 four swaps of four, task 3
both rings at the first try, once.

## Calibration

**The arm calibrates itself.** "Off" is how far the fingers end from where the picture says.

| Checked against | Off on average | At the worst place |
|---|---|---|
| Simulation, 36 rigs with random cameras, lenses and joint errors | 0.4 mm | 1.1 mm |
| The same after somebody knocked the camera | 0.4 mm | 1.5 mm |
| **Our arm**, 19 places where it had really put the cube, 19 to 41 cm out; two runs | 2.1 and 2.2 mm | 4.7 and 4.4 mm |
| For comparison, by hand with sheet and cube, same 19 places | 2.5 mm | 6.4 mm |
| Our arm again, after the base had been moved 1 cm and clamped; 9 rings set down near the arm | 1.4 mm | |

The very first run on the real arm was 3.5 mm off, at worst 6.1. It had only poses high in the air; the later ones add poses close to the desk.
In simulation the tasks then run as before with the camera knocked 4 to 6 cm and found again by the arm: 24 of 24, 47 of 48 (once it could not tell
which slot was empty, and asked) and 24 of 24.

**The far part of the desk** (`tools/calibrate.py far`). On the morning of 31 December it broke off at the 8th of 21 places: the hand shook and lashed
out. With the far motion rewritten it went through to the end the same evening: 20 places measured, up to 41 cm out. Photo and hand agreed to 2.2 mm on
average, 4.2 at most, so there was nothing to correct.

**The wrist camera** (`tools/calibrate_wrist.py`). In the rehearsal it was refused twice: the pictures disagreed by 4.4 and 6.1 pixels, and 4 was the
limit. The old way believed the joints and put their error into the lens. But two things no joint shows: our arm leans sideways by about 2°, and where
the sheet lay, 16 to 23 cm out, it moves about 99 mm when its joints say 96. The new way takes the lens from the pictures alone and finds both on the way. From the same pictures it
puts the sheet within 0.4 mm of where the overhead camera sees it; the old way was 11 and 12 mm off. Not run on the arm again yet.

## Simulation

| | Task 1 | Task 2 | Task 3 |
|---|---|---|---|
| The layouts shown in the README, plain / harder | 10 / 10 of 10 | 10 / 10 of 10 | 10 / 10 of 10 |
| Spread over the whole reach, photo 2.5 mm off, weights and friction at random | 40 of 40 | 80 of 80 | 40 of 40 |
| The same, harder | 40 of 40 | 40 of 40 | 35 of 40; 50 of 50 since the far motion was rewritten and fallen rings are put right |
| The wrist camera drops out at random | | 20 of 20 | 20 of 20 |
| No wrist camera at all | | 60 of 60 | |

*Harder* (`tools/trials.py sim --harder`): weights and friction at random, the photo 2.5 mm off, a gripper that loses most of its force after
pushing for 1.7 seconds, a base that gives a little, joints as sticky as recorded on our arm.

In all of these nothing was called done that was not. Every version passed ten layouts per task before it was frozen; those records are in
[results/](../results) as well.
