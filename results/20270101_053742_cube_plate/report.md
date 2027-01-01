# cube_plate: 10 random layouts

- Criterion, fixed before the first trial: The cube ends on the plate with its centre within 35 mm of the plate's centre; nobody touches anything after the start.
- Code: commit `80a25dfe478999f45017cf782a94d6cdb12b40fa`; layouts drawn with seed 20270101 (2027-01-01T05:37:40), spread evenly over all of the desk that the arm reaches and the overhead camera shows: that area cut into 10 pieces of the same size, near and far, from left to right, and one random spot for the cube in each, headings evenly from -45 to 45 degrees with a large and a small one by turns, likewise for the plate, in random order. Whether the program manages it there was not asked
- Decisions: fixed rules, no neural network
- Real arm: **not run**
- Simulation, same layouts: 10 of 10 (100 %)
- Simulation, same layouts, harder (weights and friction at random, photo 2.5 mm off, a gripper that tires, a base that gives, joints as sticky as the real arm's): 9 of 10 (90 %)

| # | layout | simulation | harder | real arm | program said on the arm | note |
|---|---|---|---|---|---|---|
| 1 | cube 29 cm at 45° left, turned 6° clockwise, plate 35 cm at 36° right | yes, 30 s | yes, 32 s | – | – |  |
| 2 | cube 33 cm at 22° left, turned 2° counterclockwise, plate 39 cm at 56° left | yes, 32 s | yes, 32 s | – | – |  |
| 3 | cube 25 cm at 55° right, turned 31° counterclockwise, plate 39 cm at 65° right | yes, 29 s | yes, 31 s | – | – |  |
| 4 | cube 39 cm at 51° right, turned 10° clockwise, plate 27 cm at 1° right | yes, 32 s | yes, 34 s | – | – |  |
| 5 | cube 38 cm at 1° right, turned 24° clockwise, plate 40 cm at 32° left | yes, 33 s | yes, 33 s | – | – |  |
| 6 | cube 27 cm at 90° right, turned 22° counterclockwise, plate 29 cm at 36° left | yes, 30 s | yes, 33 s | – | – |  |
| 7 | cube 26 cm at 13° left, turned 32° clockwise, plate 34 cm at 82° right | yes, 30 s | yes, 33 s | – | – |  |
| 8 | cube 35 cm at 88° right, turned 43° clockwise, plate 24 cm at 38° right | yes, 30 s | yes, 30 s | – | – |  |
| 9 | cube 38 cm at 62° left, turned 40° counterclockwise, plate 38 cm at 5° right | yes, 29 s | **no**, 33 s | – | – |  |
| 10 | cube 31 cm at 20° right, turned 15° counterclockwise, plate 30 cm at 58° right | yes, 34 s | yes, 35 s | – | – |  |

Distances from the turning axis of the base, left and right as seen from the arm, 0° straight ahead; turned: seen from above, from where the long side of the box (or a face of the cube) points at the arm.
