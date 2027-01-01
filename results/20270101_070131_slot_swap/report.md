# slot_swap: 10 random layouts

- Criterion, fixed before the first trial: The bar stands fully down in the other slot and the box stands flat on the desk; nobody touches anything after the start.
- Code: commit `bda8380942b68f34dae4359909fe32d3862db453`; layouts drawn with seed 20270111 (2027-01-01T07:01:30), spread evenly over all of the desk that the arm reaches and the overhead camera shows: that area cut into 10 pieces of the same size, near and far, from left to right, and one random spot for the box in each, headings evenly from -90 to 90 degrees with a large and a small one by turns, in random order. Whether the program manages it there was not asked
- Decisions: fixed rules, no neural network
- Real arm: **not run**
- Simulation, same layouts: 10 of 10 (100 %)
- Simulation, same layouts, harder (weights and friction at random, photo 2.5 mm off, a gripper that tires, a base that gives, joints as sticky as the real arm's): 10 of 10 (100 %)

| # | layout | simulation | harder | real arm | program said on the arm | note |
|---|---|---|---|---|---|---|
| 1 | box 17 cm at 52° right, turned 89° clockwise, bar in its right slot | yes, 24 s | yes, 25 s | – | – |  |
| 2 | box 28 cm at 86° right, turned 33° clockwise, bar in its left slot | yes, 46 s | yes, 51 s | – | – |  |
| 3 | box 31 cm at 24° right, turned 38° counterclockwise, bar in its right slot | yes, 49 s | yes, 51 s | – | – |  |
| 4 | box 36 cm at 22° left, turned 29° counterclockwise, bar in its right slot | yes, 70 s | yes, 69 s | – | – |  |
| 5 | box 24 cm at 0° left, turned 76° counterclockwise, bar in its right slot | yes, 71 s | yes, 66 s | – | – |  |
| 6 | box 40 cm at 41° right, turned 3° clockwise, bar in its left slot | yes, 69 s | yes, 70 s | – | – |  |
| 7 | box 33 cm at 3° left, turned 66° counterclockwise, bar in its left slot | yes, 54 s | yes, 56 s | – | – |  |
| 8 | box 31 cm at 45° left, turned 69° clockwise, bar in its left slot | yes, 49 s | yes, 50 s | – | – |  |
| 9 | box 32 cm at 65° right, turned 49° clockwise, bar in its right slot | yes, 48 s | yes, 71 s | – | – |  |
| 10 | box 24 cm at 59° left, turned 6° counterclockwise, bar in its left slot | yes, 46 s | yes, 46 s | – | – |  |

Distances from the turning axis of the base, left and right as seen from the arm, 0° straight ahead; turned: seen from above, from where the long side of the box (or a face of the cube) points at the arm.
