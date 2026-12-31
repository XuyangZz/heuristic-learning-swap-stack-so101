# slot_swap: 10 random layouts

- Criterion, fixed before the first trial: The bar stands fully down in the other slot and the box stands flat on the desk; nobody touches anything after the start.
- Code: commit `972d04b60b29d7e53ff42a7cca65e34392233d42`; layouts drawn with seed 424625 (2026-12-31T09:29:25), spread evenly over all of the desk that the arm reaches and the overhead camera shows: that area cut into 10 pieces of the same size, near and far, from left to right, and one random spot for the box in each, headings evenly from -90 to 90 degrees with a large and a small one by turns, in random order. Whether the program manages it there was not asked
- Decisions: fixed rules, no neural network
- Real arm: **not run**
- Simulation, same layouts: 10 of 10 (100 %)
- Simulation, same layouts, harder (weights and friction at random, photo 2.5 mm off, a gripper that tires, a base that gives, joints as sticky as the real arm's): 10 of 10 (100 %)

| # | layout | simulation | harder | real arm | program said on the arm | note |
|---|---|---|---|---|---|---|
| 1 | box 33 cm at 21° right, turned 84° counterclockwise, bar in its right slot | yes, 67 s | yes, 69 s | – | – |  |
| 2 | box 26 cm at 36° right, turned 5° counterclockwise, bar in its right slot | yes, 45 s | yes, 77 s | – | – |  |
| 3 | box 30 cm at 11° left, turned 79° clockwise, bar in its left slot | yes, 79 s | yes, 92 s | – | – |  |
| 4 | box 38 cm at 57° left, turned 52° clockwise, bar in its right slot | yes, 56 s | yes, 56 s | – | – |  |
| 5 | box 36 cm at 23° left, turned 42° counterclockwise, bar in its left slot | yes, 47 s | yes, 50 s | – | – |  |
| 6 | box 30 cm at 57° right, turned 61° counterclockwise, bar in its right slot | yes, 45 s | yes, 68 s | – | – |  |
| 7 | box 35 cm at 37° right, turned 24° counterclockwise, bar in its right slot | yes, 50 s | yes, 57 s | – | – |  |
| 8 | box 34 cm at 84° right, turned 63° clockwise, bar in its left slot | yes, 50 s | yes, 54 s | – | – |  |
| 9 | box 22 cm at 33° left, turned 22° clockwise, bar in its left slot | yes, 23 s | yes, 31 s | – | – |  |
| 10 | box 27 cm at 77° right, turned 12° clockwise, bar in its left slot | yes, 46 s | yes, 48 s | – | – |  |

Distances from the turning axis of the base, left and right as seen from the arm, 0° straight ahead; turned: seen from above, from where the long side of the box (or a face of the cube) points at the arm.
