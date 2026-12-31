# ring_stack: 10 random layouts

- Criterion, fixed before the first trial: Both rings are on the post, the flat one below the tall one, both fully down, the post standing; nobody touches anything after the start.
- Code: commit `972d04b60b29d7e53ff42a7cca65e34392233d42`; layouts drawn with seed 37304 (2026-12-31T09:29:27), spread evenly over all of the desk that the arm reaches and the overhead camera shows: that area cut into 10 pieces of the same size, near and far, from left to right, and one random spot for the post in each, likewise for each ring, in random order. Whether the program manages it there was not asked
- Decisions: fixed rules, no neural network
- Real arm: **not run**
- Simulation, same layouts: 10 of 10 (100 %)
- Simulation, same layouts, harder (weights and friction at random, photo 2.5 mm off, a gripper that tires, a base that gives, joints as sticky as the real arm's): 9 of 10 (90 %)

| # | layout | simulation | harder | real arm | program said on the arm | note |
|---|---|---|---|---|---|---|
| 1 | post 39 cm at 76° right, flat ring 30 cm at 47° left, tall ring 38 cm at 4° right | yes, 121 s | yes, 199 s | – | – |  |
| 2 | post 16 cm at 77° right, flat ring 37 cm at 15° left, tall ring 39 cm at 75° right | yes, 115 s | yes, 120 s | – | – |  |
| 3 | post 35 cm at 20° right, flat ring 26 cm at 30° right, tall ring 31 cm at 8° left | yes, 96 s | yes, 97 s | – | – |  |
| 4 | post 31 cm at 0° left, flat ring 38 cm at 81° right, tall ring 35 cm at 39° left | yes, 110 s | yes, 123 s | – | – |  |
| 5 | post 23 cm at 36° right, flat ring 35 cm at 15° right, tall ring 31 cm at 68° right | yes, 92 s | yes, 105 s | – | – |  |
| 6 | post 30 cm at 44° right, flat ring 17 cm at 59° right, tall ring 20 cm at 60° left | yes, 76 s | yes, 96 s | – | – |  |
| 7 | post 27 cm at 37° left, flat ring 24 cm at 81° right, tall ring 34 cm at 57° left | yes, 97 s | yes, 105 s | – | – |  |
| 8 | post 28 cm at 20° left, flat ring 37 cm at 34° right, tall ring 23 cm at 60° right | yes, 93 s | yes, 101 s | – | – |  |
| 9 | post 37 cm at 26° left, flat ring 38 cm at 68° left, tall ring 26 cm at 31° right | yes, 96 s | yes, 124 s | – | – |  |
| 10 | post 40 cm at 55° left, flat ring 30 cm at 2° left, tall ring 39 cm at 34° right | yes, 121 s | **no**, 201 s | – | – |  |

Distances from the turning axis of the base, left and right as seen from the arm, 0° straight ahead; turned: seen from above, from where the long side of the box (or a face of the cube) points at the arm.
