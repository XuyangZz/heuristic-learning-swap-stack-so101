# slot_swap: 10 random layouts

- Criterion, fixed before the first trial: The bar stands fully down in the other slot and the box stands flat on the desk; nobody touches anything after the start.
- Code: commit `aca96ee14f7ff8fa84db51423b110b964144eb7a`; layouts drawn with seed 951897 (2026-12-31T13:55:47), spread evenly over all of the desk that the arm reaches and the overhead camera shows: that area cut into 10 pieces of the same size, near and far, from left to right, and one random spot for the box in each, headings evenly from -90 to 90 degrees with a large and a small one by turns, in random order. Whether the program manages it there was not asked
- Decisions: fixed rules, no neural network
- Real arm: **not run**
- Simulation, same layouts: 10 of 10 (100 %)
- Simulation, same layouts, harder (weights and friction at random, photo 2.5 mm off, a gripper that tires, a base that gives, joints as sticky as the real arm's): 10 of 10 (100 %)

| # | layout | simulation | harder | real arm | program said on the arm | note |
|---|---|---|---|---|---|---|
| 1 | box 38 cm at 73° right, turned 68° clockwise, bar in its right slot | yes, 91 s | yes, 87 s | – | – |  |
| 2 | box 36 cm at 37° left, turned 17° clockwise, bar in its left slot | yes, 52 s | yes, 60 s | – | – |  |
| 3 | box 27 cm at 57° left, turned 41° clockwise, bar in its right slot | yes, 46 s | yes, 46 s | – | – |  |
| 4 | box 33 cm at 49° left, turned 48° counterclockwise, bar in its left slot | yes, 55 s | yes, 51 s | – | – |  |
| 5 | box 32 cm at 6° left, turned 64° counterclockwise, bar in its left slot | yes, 49 s | yes, 74 s | – | – |  |
| 6 | box 31 cm at 22° right, turned 10° counterclockwise, bar in its left slot | yes, 47 s | yes, 49 s | – | – |  |
| 7 | box 30 cm at 56° right, turned 87° counterclockwise, bar in its right slot | yes, 66 s | yes, 68 s | – | – |  |
| 8 | box 31 cm at 74° right, turned 28° counterclockwise, bar in its right slot | yes, 52 s | yes, 57 s | – | – |  |
| 9 | box 28 cm at 22° left, turned 72° clockwise, bar in its right slot | yes, 66 s | yes, 71 s | – | – |  |
| 10 | box 39 cm at 46° right, turned 27° clockwise, bar in its left slot | yes, 52 s | yes, 78 s | – | – |  |

Distances from the turning axis of the base, left and right as seen from the arm, 0° straight ahead; turned: seen from above, from where the long side of the box (or a face of the cube) points at the arm.
