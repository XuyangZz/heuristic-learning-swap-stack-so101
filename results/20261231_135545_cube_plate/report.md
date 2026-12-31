# cube_plate: 10 random layouts

- Criterion, fixed before the first trial: The cube ends on the plate with its centre within 35 mm of the plate's centre; nobody touches anything after the start.
- Code: commit `aca96ee14f7ff8fa84db51423b110b964144eb7a`; layouts drawn with seed 169924 (2026-12-31T13:55:45), spread evenly over all of the desk that the arm reaches and the overhead camera shows: that area cut into 10 pieces of the same size, near and far, from left to right, and one random spot for the cube in each, headings evenly from -45 to 45 degrees with a large and a small one by turns, likewise for the plate, in random order. Whether the program manages it there was not asked
- Decisions: fixed rules, no neural network
- Real arm: **not run**
- Simulation, same layouts: 10 of 10 (100 %)
- Simulation, same layouts, harder (weights and friction at random, photo 2.5 mm off, a gripper that tires, a base that gives, joints as sticky as the real arm's): 10 of 10 (100 %)

| # | layout | simulation | harder | real arm | program said on the arm | note |
|---|---|---|---|---|---|---|
| 1 | cube 30 cm at 79° right, turned 36° counterclockwise, plate 26 cm at 36° right | yes, 30 s | yes, 33 s | – | – |  |
| 2 | cube 20 cm at 62° left, turned 39° clockwise, plate 32 cm at 56° right | yes, 32 s | yes, 33 s | – | – |  |
| 3 | cube 23 cm at 46° right, turned 18° clockwise, plate 33 cm at 79° right | yes, 30 s | yes, 30 s | – | – |  |
| 4 | cube 37 cm at 3° right, turned 14° clockwise, plate 33 cm at 39° left | yes, 33 s | yes, 34 s | – | – |  |
| 5 | cube 40 cm at 48° left, turned 2° clockwise, plate 27 cm at 53° left | yes, 32 s | yes, 32 s | – | – |  |
| 6 | cube 29 cm at 32° left, turned 5° counterclockwise, plate 30 cm at 5° left | yes, 32 s | yes, 35 s | – | – |  |
| 7 | cube 37 cm at 34° left, turned 36° counterclockwise, plate 38 cm at 63° right | yes, 31 s | yes, 36 s | – | – |  |
| 8 | cube 33 cm at 57° right, turned 16° counterclockwise, plate 36 cm at 20° right | yes, 33 s | yes, 33 s | – | – |  |
| 9 | cube 39 cm at 40° right, turned 30° clockwise, plate 37 cm at 15° left | yes, 31 s | yes, 31 s | – | – |  |
| 10 | cube 25 cm at 14° right, turned 20° counterclockwise, plate 39 cm at 37° right | yes, 29 s | yes, 31 s | – | – |  |

Distances from the turning axis of the base, left and right as seen from the arm, 0° straight ahead; turned: seen from above, from where the long side of the box (or a face of the cube) points at the arm.
