# cube_plate: 10 random layouts

- Criterion, fixed before the first trial: The cube ends on the plate with its centre within 35 mm of the plate's centre; nobody touches anything after the start.
- Code: commit `66d8996862315afae2238cc68fd3fa6683f030d3`; layouts drawn with seed 20270120 (2027-01-01T09:01:49), spread evenly over all of the desk that the arm reaches and the overhead camera shows: that area cut into 10 pieces of the same size, near and far, from left to right, and one random spot for the cube in each, headings evenly from -45 to 45 degrees with a large and a small one by turns, likewise for the plate, in random order. Whether the program manages it there was not asked
- Decisions: fixed rules, no neural network
- Real arm: **not run**
- Simulation, same layouts: 10 of 10 (100 %)
- Simulation, same layouts, harder (weights and friction at random, photo 2.5 mm off, a gripper that tires, a base that gives, joints as sticky as the real arm's): 10 of 10 (100 %)

| # | layout | simulation | harder | real arm | program said on the arm | note |
|---|---|---|---|---|---|---|
| 1 | cube 36 cm at 24° left, turned 2° clockwise, plate 28 cm at 68° right | yes, 32 s | yes, 33 s | – | – |  |
| 2 | cube 37 cm at 78° right, turned 41° counterclockwise, plate 28 cm at 25° right | yes, 28 s | yes, 30 s | – | – |  |
| 3 | cube 25 cm at 56° right, turned 32° counterclockwise, plate 32 cm at 56° left | yes, 30 s | yes, 34 s | – | – |  |
| 4 | cube 29 cm at 14° right, turned 22° clockwise, plate 23 cm at 56° right | yes, 30 s | yes, 32 s | – | – |  |
| 5 | cube 37 cm at 47° left, turned 37° clockwise, plate 40 cm at 9° left | yes, 32 s | yes, 33 s | – | – |  |
| 6 | cube 18 cm at 68° right, turned 15° clockwise, plate 39 cm at 52° right | yes, 31 s | yes, 33 s | – | – |  |
| 7 | cube 21 cm at 58° left, turned 12° counterclockwise, plate 34 cm at 37° right | yes, 30 s | yes, 31 s | – | – |  |
| 8 | cube 39 cm at 22° right, turned 2° counterclockwise, plate 29 cm at 6° left | yes, 32 s | yes, 34 s | – | – |  |
| 9 | cube 30 cm at 2° left, turned 33° clockwise, plate 40 cm at 46° left | yes, 31 s | yes, 32 s | – | – |  |
| 10 | cube 38 cm at 1° right, turned 25° counterclockwise, plate 35 cm at 37° left | yes, 28 s | yes, 32 s | – | – |  |

Distances from the turning axis of the base, left and right as seen from the arm, 0° straight ahead; turned: seen from above, from where the long side of the box (or a face of the cube) points at the arm.
