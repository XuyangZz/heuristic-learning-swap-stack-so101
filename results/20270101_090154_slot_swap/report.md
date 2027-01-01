# slot_swap: 10 random layouts

- Criterion, fixed before the first trial: The bar stands fully down in the other slot and the box stands flat on the desk; nobody touches anything after the start.
- Code: commit `66d8996862315afae2238cc68fd3fa6683f030d3`; layouts drawn with seed 20270121 (2027-01-01T09:01:54), spread evenly over all of the desk that the arm reaches and the overhead camera shows: that area cut into 10 pieces of the same size, near and far, from left to right, and one random spot for the box in each, headings evenly from -90 to 90 degrees with a large and a small one by turns, in random order. Whether the program manages it there was not asked
- Decisions: fixed rules, no neural network
- Real arm: **not run**
- Simulation, same layouts: 10 of 10 (100 %)
- Simulation, same layouts, harder (weights and friction at random, photo 2.5 mm off, a gripper that tires, a base that gives, joints as sticky as the real arm's): 10 of 10 (100 %)

| # | layout | simulation | harder | real arm | program said on the arm | note |
|---|---|---|---|---|---|---|
| 1 | box 16 cm at 66° right, turned 70° clockwise, bar in its right slot | yes, 53 s | yes, 55 s | – | – |  |
| 2 | box 24 cm at 7° right, turned 53° clockwise, bar in its right slot | yes, 38 s | yes, 41 s | – | – |  |
| 3 | box 35 cm at 85° right, turned 11° counterclockwise, bar in its left slot | yes, 52 s | yes, 54 s | – | – |  |
| 4 | box 34 cm at 64° left, turned 36° clockwise, bar in its left slot | yes, 58 s | yes, 60 s | – | – |  |
| 5 | box 31 cm at 56° right, turned 35° counterclockwise, bar in its right slot | yes, 50 s | yes, 57 s | – | – |  |
| 6 | box 37 cm at 43° right, turned 77° counterclockwise, bar in its left slot | yes, 70 s | yes, 74 s | – | – |  |
| 7 | box 24 cm at 22° left, turned 51° counterclockwise, bar in its right slot | yes, 38 s | yes, 41 s | – | – |  |
| 8 | box 33 cm at 6° right, turned 13° clockwise, bar in its right slot | yes, 63 s | yes, 64 s | – | – |  |
| 9 | box 25 cm at 59° left, turned 61° counterclockwise, bar in its left slot | yes, 43 s | yes, 53 s | – | – |  |
| 10 | box 34 cm at 24° left, turned 77° clockwise, bar in its left slot | yes, 50 s | yes, 50 s | – | – |  |

Distances from the turning axis of the base, left and right as seen from the arm, 0° straight ahead; turned: seen from above, from where the long side of the box (or a face of the cube) points at the arm.
