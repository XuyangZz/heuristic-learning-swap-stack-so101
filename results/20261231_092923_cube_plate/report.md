# cube_plate: 10 random layouts

- Criterion, fixed before the first trial: The cube ends on the plate with its centre within 35 mm of the plate's centre; nobody touches anything after the start.
- Code: commit `972d04b60b29d7e53ff42a7cca65e34392233d42`; layouts drawn with seed 725946 (2026-12-31T09:29:23), spread evenly over all of the desk that the arm reaches and the overhead camera shows: that area cut into 10 pieces of the same size, near and far, from left to right, and one random spot for the cube in each, headings evenly from -45 to 45 degrees with a large and a small one by turns, likewise for the plate, in random order. Whether the program manages it there was not asked
- Decisions: fixed rules, no neural network
- Real arm: **not run**
- Simulation, same layouts: 9 of 10 (90 %)
- Simulation, same layouts, harder (weights and friction at random, photo 2.5 mm off, a gripper that tires, a base that gives, joints as sticky as the real arm's): 9 of 10 (90 %)

| # | layout | simulation | harder | real arm | program said on the arm | note |
|---|---|---|---|---|---|---|
| 1 | cube 35 cm at 38° right, turned 12° clockwise, plate 40 cm at 50° left | yes, 32 s | yes, 34 s | – | – |  |
| 2 | cube 34 cm at 5° right, turned 44° clockwise, plate 33 cm at 62° left | yes, 33 s | yes, 34 s | – | – |  |
| 3 | cube 36 cm at 66° left, turned 28° clockwise, plate 37 cm at 11° left | yes, 31 s | yes, 33 s | – | – |  |
| 4 | cube 38 cm at 35° left, turned 19° counterclockwise, plate 34 cm at 54° right | yes, 30 s | yes, 33 s | – | – |  |
| 5 | cube 39 cm at 65° right, turned 41° counterclockwise, plate 39 cm at 4° right | yes, 29 s | yes, 31 s | – | – |  |
| 6 | cube 21 cm at 59° right, turned 29° counterclockwise, plate 38 cm at 45° right | yes, 29 s | yes, 32 s | – | – |  |
| 7 | cube 15 cm at 83° right, turned 6° counterclockwise, plate 32 cm at 33° right | **no**, 2 s | **no**, 2 s | – | – |  |
| 8 | cube 30 cm at 13° left, turned 27° clockwise, plate 23 cm at 62° right | yes, 30 s | yes, 33 s | – | – |  |
| 9 | cube 25 cm at 11° right, turned 9° counterclockwise, plate 32 cm at 23° left | yes, 29 s | yes, 33 s | – | – |  |
| 10 | cube 29 cm at 42° left, turned 2° clockwise, plate 28 cm at 74° right | yes, 30 s | yes, 36 s | – | – |  |

Distances from the turning axis of the base, left and right as seen from the arm, 0° straight ahead; turned: seen from above, from where the long side of the box (or a face of the cube) points at the arm.
