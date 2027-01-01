# slot_swap: 10 random layouts

- Criterion, fixed before the first trial: The bar stands fully down in the other slot and the box stands flat on the desk; nobody touches anything after the start.
- Code: commit `80a25dfe478999f45017cf782a94d6cdb12b40fa`; layouts drawn with seed 20270102 (2027-01-01T05:37:46), spread evenly over all of the desk that the arm reaches and the overhead camera shows: that area cut into 10 pieces of the same size, near and far, from left to right, and one random spot for the box in each, headings evenly from -90 to 90 degrees with a large and a small one by turns, in random order. Whether the program manages it there was not asked
- Decisions: fixed rules, no neural network
- Real arm: **not run**
- Simulation, same layouts: 10 of 10 (100 %)
- Simulation, same layouts, harder (weights and friction at random, photo 2.5 mm off, a gripper that tires, a base that gives, joints as sticky as the real arm's): 10 of 10 (100 %)

| # | layout | simulation | harder | real arm | program said on the arm | note |
|---|---|---|---|---|---|---|
| 1 | box 29 cm at 6° right, turned 4° clockwise, bar in its left slot | yes, 57 s | yes, 61 s | – | – |  |
| 2 | box 18 cm at 74° right, turned 22° clockwise, bar in its left slot | yes, 43 s | yes, 53 s | – | – |  |
| 3 | box 27 cm at 55° right, turned 65° counterclockwise, bar in its left slot | yes, 56 s | yes, 50 s | – | – |  |
| 4 | box 39 cm at 67° right, turned 77° clockwise, bar in its right slot | yes, 69 s | yes, 73 s | – | – |  |
| 5 | box 23 cm at 22° left, turned 61° clockwise, bar in its right slot | yes, 38 s | yes, 40 s | – | – |  |
| 6 | box 30 cm at 51° left, turned 17° counterclockwise, bar in its left slot | yes, 49 s | yes, 57 s | – | – |  |
| 7 | box 37 cm at 63° left, turned 77° counterclockwise, bar in its right slot | yes, 66 s | yes, 71 s | – | – |  |
| 8 | box 40 cm at 2° right, turned 53° clockwise, bar in its left slot | yes, 53 s | yes, 54 s | – | – |  |
| 9 | box 36 cm at 41° left, turned 36° counterclockwise, bar in its right slot | yes, 72 s | yes, 71 s | – | – |  |
| 10 | box 40 cm at 41° right, turned 48° counterclockwise, bar in its right slot | yes, 52 s | yes, 58 s | – | – |  |

Distances from the turning axis of the base, left and right as seen from the arm, 0° straight ahead; turned: seen from above, from where the long side of the box (or a face of the cube) points at the arm.
