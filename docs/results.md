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

**How these ten were drawn.** At random, but only from where that version could work: within 21 cm of the turning axis and with the box turned 0 to 60° clockwise,
about 160 of the 1540 cm² that the arm reaches and the camera sees. Layouts its planner could not do were thrown away while drawing. Eight of the ten fell on the
arm's right. That is an easier exam than the later ones, which cover the whole reach and leave nothing out.

Plans that were drawn and never run on the arm stay in [results/](../results) too, for example four for task 2 from 31 December. The
program or the way of drawing changed before their turn came.

## Rehearsal on the real arm, not scored

31 December 2026 and 1 January 2027: twelve runs, to find out what does not work yet. The program was changed in between, so each run names its commit. None is left out; what
the program printed is in [rehearsal_log.txt](rehearsal_log.txt). Distances are from the turning axis of the base.

| | Commit | Task | Layout | Result |
|---|---|---|---|---|
| 1 | `d0d4b04` | 1 | near | done in 35 s, 3 mm from the plate's middle |
| 2 | `d0d4b04` | 1 | cube and plate 38 cm out | done in 39 s, 5 mm from the middle |
| 3 | `d0d4b04` | 2 | 24 cm out, a little too far for the upright hand | done in 44 s: it dragged the box nearer first, then swapped |
| 4 | `d0d4b04` | 2 | 41 cm out | **failed.** In the photo it could not tell which slot the bar was in. The one it tried was right, but the hand stopped about 9 mm short of it, and the fingers closed in the empty slot beside it. The next grips held only a corner or slipped off, and the box ended up 44 cm away, out of reach. It stopped and asked for a person, and did not claim success |
| 5 | `d0d4b04` | 3 | near | done in 220 s. The flat ring took six tries. It was on the post at the first one already, but the wrist camera's calibration was about 7 mm off sideways, so the program believed it beside the post and took it off again. Each try pushed the post outwards, 3 cm in all. The tall ring went on at once |
| 6 | `1fec061` | 3 | 24 to 28 cm out | **failed.** Leaning out for the flat ring, the fingers slid off it seven times and pushed it from 28 to 42 cm. It stopped and asked for a person |
| 7 | `87acc7e` | 3 | 26 to 29 cm out | done in 153 s, everything held at the first go |
| 8 | `d8aedee` | 3 | all three things 38 to 41 cm out | done in 161 s, everything held at the first go |
| 9 | `d8aedee` | 2 | 40 cm out | **failed.** Out there the hand was about 5 mm higher than the program thought, and five times the fingers closed above the bar without touching it. It then carried the box nearer, missed the bar once more and stopped |
| 10 | `bda8380` | 2 | 33 cm out | done in 58 s: now it takes the box itself and carries it in |
| 11 | `bda8380` | 2 | 40 cm out | **failed.** The box slid out of the closing fingers and ended up 44 cm away, out of reach. It stopped and said so |
| 12 | `a8e01aa` | 2 | 39 cm out, turned by 58° | done in 94 s: carried in in two goes, then swapped |

Nothing was called done that was not. Beyond 39 cm the slot box has not worked yet.

## Earlier, before the code was prepared for release

| Date | What | Result |
|---|---|---|
| 28 December 2026 | task 2, there and back 30 times with nobody helping | 30 of 30 rounds. In six of them it repaired something by itself: four times it put the bar in again, twice it dragged the box straight |
| 26 December 2026 | task 3, stacking and taking apart with nobody helping | 31 of 36 rounds |
| the night to 28 December 2026 | the same, while the code was still being changed | 9 of 17 rounds |
| later that night | the last version | 11 of 12 rounds; in the twelfth a person had taken a ring away. It used a small classifier for tipped rings, trained on our own pictures and switched off since the release |

On 29 and 30 December the release code itself ran for the first time, a few runs each: task 1 once with Gemini deciding, task 2 four swaps of four, task 3
both rings at the first try, once. Before that, the wrist camera calibration had been refused (5.5 pixels), rings had been squeezed out of the fingers until the
wrist camera's view of the desk was calibrated, the flat ring was missed twice, and a ring put down to straighten it was missed when it was gripped again.

## Calibration

**The arm calibrates itself.** "Off" is how far the fingers end from where the picture says.

| Checked against | Off on average | At the worst place |
|---|---|---|
| Simulation, 36 rigs with random cameras, lenses and joint errors | 0.4 mm | 1.1 mm |
| The same after somebody knocked the camera | 0.4 mm | 1.5 mm |
| **Our arm**, 19 places where it had really put the cube, 19 to 41 cm out; two runs | 2.1 and 2.2 mm | 4.7 and 4.4 mm |
| For comparison, by hand with sheet and cube, same 19 places | 2.5 mm | 6.4 mm |
| Our arm again, after the base had been moved 1 cm and clamped; 9 rings set down near the arm | 1.4 mm | |
| Worked out from older pictures of our arm, 8 places / 6 places | 2.4 to 2.8 / 2.8 mm (the sheet: 2.7 / 2.4) | 4.4 / 4.6 mm (the sheet: 6.0 / 3.9) |

The very first run on the real arm was 3.5 mm off, at worst 6.1. It had only poses high in the air; the later ones add poses close to the desk.
In simulation the tasks then run as before with the camera knocked 4 to 6 cm and found again by the arm: 24 of 24, 47 of 48 (once it could not tell
which slot was empty, and asked) and 24 of 24.

**The far part of the desk** (`tools/calibrate.py far`). On the morning of 31 December it broke off at the 8th of 21 places: the hand shook and lashed
out. With the far motion rewritten it went through to the end the same evening: 20 places measured, up to 41 cm out. Photo and hand agreed to 2.2 mm on
average, 4.2 at most.

That was misleading. On the arm's right, 29 to 41 cm out, the leaning hand stopped 6 to 9 mm short of where the photo puts things; but a cube that is picked up
short is put down short as well. The outline of the hand, laid over eight photos, showed it. Most of it is the photo: the arm calibrates the overhead camera with its own
upright hand near the base, and there it moves 99 mm when its joints say 96. Near the base photo and hand are off alike, and nothing shows.

![The fingertips from above, twice; red dots lie well beyond them, yellow dots on their edge](hand_short.jpg)

*The fingertips from above, in the rehearsal. Red: where the program thought the hand was. Yellow: where it was. Left, 34 cm out: 7 mm apart. Right, 38 cm out with
the box beside it: 8 mm.*

So the calibration got a first part in which the arm looks at its own leaning hand from above. **Its first run on the real arm measured wrong.** In half of the
twelve pictures the wrist camera's mount hid the fingers, and the program took the edge of the mount for them. It read anything from 9 mm short to 3 mm too far and still said `passed`. The
simulated hand had no such mount, so no test had shown it. Now it has one; only the fingertip itself counts, and pictures in which it is covered are left out. In the second run 12 of 16
pictures counted: 35 cm out the hand is 7.3 mm short on the right, 5.0 straight ahead and 2.7 on the left. Why it is less on the left is not known, so it is measured and made up for
side by side.

**The wrist camera** (`tools/calibrate_wrist.py`). In the rehearsal it was refused twice: the pictures disagreed by 4.4 and 6.1 pixels, and 4 was the
limit. The old way believed the joints and put their error into the lens. But two things no joint shows: our arm leans sideways by about 2°, and where
the sheet lay, 16 to 23 cm out, it moves about 99 mm when its joints say 96. The new way takes the lens from the pictures alone and finds both on the way. From the same pictures it
puts the sheet within 0.4 mm of where the overhead camera sees it; the old way was 11 and 12 mm off. At 23:47 the same night it ran on the arm and passed the first
time: 44 pictures, 0.7 pixels, 0.2 mm from where the overhead camera sees the sheet. The rehearsal from run 6 on used it.

## Simulation

Layouts spread evenly over all that the arm reaches and the camera sees whole. *Random*: the photo 2.5 mm off, weights and friction at random.
*Harder* (`tools/trials.py sim --harder`): besides, a gripper that loses most of its force after pushing for 1.7 seconds, a base that gives a
little and, from `47f24f2` on, joints as sticky as recorded on our arm. From `a8e01aa` on the simulated fingers have the outline of the real ones, which lets go of things more easily.

| Code | Conditions | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| **this version**, `66d8996` (later commits only change documents) | the thirty layouts in the README, plain | 10 of 10 | 10 of 10 | 10 of 10 |
| | the same, harder | 10 of 10 | 10 of 10 | **9 of 10** |
| `bda8380` | thirty others; plain, then harder | 10 and 10 of 10 | 10 and 10 of 10 | 10 and 10 of 10 |
| `80a25df` | thirty others; plain, then harder | 10 and **9** of 10 | 10 and 10 of 10 | 10 and **6** of 10 |
| `68b4420` | thirty others; plain, then harder | 10 and 10 of 10 | 10 and 10 of 10 | 10 and 10 of 10 |
| | an arm whose leaning hand comes out short as ours does, sixteen layouts anywhere in reach (`python -m sim.anywhere slot_swap --runs 16 --arm real`) | | 16 of 16 | 16 of 16 |
| | the same, calibrated without looking where the hand is (`--arm real-unseen`) | | **15 of 16** | **13 of 16** |
| | that arm, the box as in run 4 of the rehearsal, six times; calibrated without and with looking | | **0 of 6**, then 6 of 6 | |
| `7747e3e` | the same thirty as `68b4420`; plain, then harder | 10 and 10 of 10 | 10 and 10 of 10 | 10 and 10 of 10 |
| `aca96ee` | the same thirty; plain, then harder | 10 and 10 of 10 | 10 and 10 of 10 | 10 and 10 of 10 |
| | the wrist camera drops out at random | | 20 of 20 | 20 of 20 |
| | no wrist camera at all | | 60 of 60 | |
| `972d04b` | thirty others; plain, then harder | **9** and **9** of 10 | 10 and 10 of 10 | 10 and **9** of 10 |
| v2.2, `47f24f2` | harder, the first time with joints that sticky | | **19 of 20** | **17 of 20** |
| v2.1, `eea7716` | the same layouts and conditions | | **8 of 10** | **8 of 10** |
| v2 to `bf5b08b` | task 1 plain, tasks 2 and 3 random | 40 of 40 | 80 of 80 | 40 of 40 |
| | harder, but the joints not that sticky yet | 40 of 40 | 40 of 40 | **35 of 40**; with fallen rings put right and the new far motion 50 of 50 |

Task 1 with the photo 2.5 mm off: 239 of 240 other layouts. Where it failed, the program stopped and said so; once, in v2.2, both rings were on but the flat
one sat askew, and the simulator does not count that. Each version also ran ten layouts per task before it was frozen; those records are in
[results/](../results), and there, next to the plans of `aca96ee`, those of `7747e3e` and `68b4420` too (`sim_68b4420.jsonl` and so on).

## Rounds of changes after feedback from the real arm

One round: the program runs on the arm, something goes wrong, and the code is changed. Counted since v1 was frozen on 30 December 2026; all twelve are from
the two days after. Along the way twelve limits in the tests were loosened; each is listed with its reason in [ITERATIONS.zh-CN.md](../ITERATIONS.zh-CN.md) (Chinese).

| | What the arm showed | What was changed | Commit |
|---|---|---|---|
| 1 | The scored batch: a needless swing before every trial, fingers coming down on the bar, a white box in the dark not recognised | straight to the box when the first photo is clear; a look with the wrist camera before gripping; in the dark pale pink counts as white | `956cc2b` |
| 2 | The first far calibration shook, lashed out and broke off at the 8th place | the far motion rewritten; joint friction in the simulator taken from the arm's readings | `47f24f2` |
| 3 | The first self-calibration was 3.5 mm off, more than by hand (2.5) | about 14 more poses close to the desk | `2a07517` |
| 4 | Rehearsal: the wrist camera calibration was refused, 4.4 pixels where 4 is the limit | the hand really takes the heights and leans asked for | `2870175` |
| 5 | Rehearsal: the far calibration broke off again; of 8 touches it noticed 5 | the moment of contact comes from two straight lines laid along the whole descent | `e8737fc`, `d0d4b04` |
| 6 | Rehearsal: the wrist camera calibration was refused again, 6.1 pixels | the lens from the pictures alone, the mounting from the joints afterwards | `7747e3e` |
| 7 | Rehearsal, run 4: task 2 failed 41 cm out, because the leaning hand stops 6 to 9 mm short there; a box only a little too far was turned for nothing | the far calibration first looks at the leaning hand, and the program reaches that much farther; such a box is towed straight | `34c972b`, `68b4420` |
| 8 | That look at the leaning hand measured wrong: the wrist camera's mount hid the fingers, and it still said `passed` | only the fingertip counts, covered ones are left out; left and right are measured apart; the simulated hand got the camera and its mount | `f02ec4c`, `1fec061` |
| 9 | Rehearsal, run 6: leaning out, the fingers slid off the flat ring seven times and pushed it away | the hand aims beyond the middle of a thing, and after a miss reaches farther; the simulated fingertips became round like the real ones | `87acc7e` |
| 10 | Rehearsal: a tall ring standing 41 cm out was taken for one lying down, and the run did not start | the darkest part of its hole counts, not the average | `d8aedee` |
| 11 | Rehearsal, run 9: the fingers closed above the bar five times | beyond 25 cm the box itself is taken, not the bar in it | `80a25df`, `bda8380` |
| 12 | Rehearsal, run 11: the box slid out of the fingers | they aim at the middle of its side; the simulated fingers got the steps of the real ones too | `a8e01aa` |

## What you can check, and what you cannot

- **The records of the scored batch name commit `e469d0f`**, which GitHub does not have. It is `aeb873e` plus the plan and its ten simulation results; the
  program is the same. Those two files came into this history with `291036e`.
- **The layouts were committed at 22:40 and the first trial ran at 23:11**, but the repository went public only after the last trial. For that order you have our
  word.
- **The films of the scored trials are not here**, only their checksums. A piece of trial 1 is in the README's moving picture.
- **The rehearsal** is here as what the program printed, without films and photos.
- **No raw records are here** for the unattended rounds of 26 and 28 December, for the speeds of the stretched-out arm and for the 190 of 200 of
  the free sentences. Those numbers are our own reading of logs and films.
