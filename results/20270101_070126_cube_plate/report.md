# cube_plate: 10 random layouts

- Criterion, fixed before the first trial: The cube ends on the plate with its centre within 35 mm of the plate's centre; nobody touches anything after the start.
- Code: commit `bda8380942b68f34dae4359909fe32d3862db453`; layouts drawn with seed 20270110 (2027-01-01T07:01:21), spread evenly over all of the desk that the arm reaches and the overhead camera shows: that area cut into 10 pieces of the same size, near and far, from left to right, and one random spot for the cube in each, headings evenly from -45 to 45 degrees with a large and a small one by turns, likewise for the plate, in random order. Whether the program manages it there was not asked
- Decisions: fixed rules, no neural network
- Real arm: **not run**
- Simulation, same layouts: 10 of 10 (100 %)
- Simulation, same layouts, harder (weights and friction at random, photo 2.5 mm off, a gripper that tires, a base that gives, joints as sticky as the real arm's): 10 of 10 (100 %)

| # | layout | simulation | harder | real arm | program said on the arm | note |
|---|---|---|---|---|---|---|
| 1 | cube 26 cm at 22° right, turned 7° clockwise, plate 31 cm at 67° right | yes, 30 s | yes, 31 s | – | – |  |
| 2 | cube 32 cm at 38° left, turned 7° counterclockwise, plate 27 cm at 51° right | yes, 32 s | yes, 31 s | – | – |  |
| 3 | cube 32 cm at 55° right, turned 33° counterclockwise, plate 30 cm at 27° left | yes, 29 s | yes, 29 s | – | – |  |
| 4 | cube 34 cm at 36° right, turned 19° clockwise, plate 28 cm at 55° left | yes, 34 s | yes, 34 s | – | – |  |
| 5 | cube 36 cm at 83° right, turned 23° counterclockwise, plate 37 cm at 67° left | yes, 30 s | yes, 31 s | – | – |  |
| 6 | cube 22 cm at 68° left, turned 9° counterclockwise, plate 36 cm at 20° left | yes, 30 s | yes, 30 s | – | – |  |
| 7 | cube 22 cm at 76° right, turned 15° clockwise, plate 33 cm at 25° right | yes, 32 s | yes, 33 s | – | – |  |
| 8 | cube 38 cm at 71° left, turned 40° clockwise, plate 37 cm at 13° right | yes, 31 s | yes, 33 s | – | – |  |
| 9 | cube 35 cm at 0° right, turned 34° clockwise, plate 26 cm at 30° right | yes, 28 s | yes, 28 s | – | – |  |
| 10 | cube 22 cm at 27° left, turned 39° counterclockwise, plate 40 cm at 50° right | yes, 29 s | yes, 29 s | – | – |  |

Distances from the turning axis of the base, left and right as seen from the arm, 0° straight ahead; turned: seen from above, from where the long side of the box (or a face of the cube) points at the arm.
