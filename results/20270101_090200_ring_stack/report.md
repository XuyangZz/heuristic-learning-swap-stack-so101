# ring_stack: 10 random layouts

- Criterion, fixed before the first trial: Both rings are on the post, the flat one below the tall one, both fully down, the post standing; nobody touches anything after the start.
- Code: commit `66d8996862315afae2238cc68fd3fa6683f030d3`; layouts drawn with seed 20270122 (2027-01-01T09:01:58), spread evenly over all of the desk that the arm reaches and the overhead camera shows: that area cut into 10 pieces of the same size, near and far, from left to right, and one random spot for the post in each, likewise for each ring, in random order. Whether the program manages it there was not asked
- Decisions: fixed rules, no neural network
- Real arm: **not run**
- Simulation, same layouts: 10 of 10 (100 %)
- Simulation, same layouts, harder (weights and friction at random, photo 2.5 mm off, a gripper that tires, a base that gives, joints as sticky as the real arm's): 9 of 10 (90 %)

| # | layout | simulation | harder | real arm | program said on the arm | note |
|---|---|---|---|---|---|---|
| 1 | post 39 cm at 7° right, flat ring 34 cm at 27° right, tall ring 27 cm at 55° right | yes, 113 s | **no**, 211 s | – | – |  |
| 2 | post 34 cm at 54° right, flat ring 35 cm at 68° right, tall ring 39 cm at 56° left | yes, 120 s | yes, 135 s | – | – |  |
| 3 | post 28 cm at 54° left, flat ring 35 cm at 37° left, tall ring 27 cm at 29° right | yes, 117 s | yes, 121 s | – | – |  |
| 4 | post 40 cm at 53° left, flat ring 32 cm at 4° right, tall ring 27 cm at 75° right | yes, 121 s | yes, 126 s | – | – |  |
| 5 | post 36 cm at 21° right, flat ring 25 cm at 10° left, tall ring 35 cm at 58° right | yes, 102 s | yes, 199 s | – | – |  |
| 6 | post 25 cm at 61° right, flat ring 19 cm at 76° right, tall ring 28 cm at 20° left | yes, 76 s | yes, 86 s | – | – |  |
| 7 | post 31 cm at 80° right, flat ring 30 cm at 58° right, tall ring 28 cm at 45° left | yes, 123 s | yes, 131 s | – | – |  |
| 8 | post 33 cm at 40° left, flat ring 30 cm at 67° left, tall ring 37 cm at 13° right | yes, 120 s | yes, 237 s | – | – |  |
| 9 | post 31 cm at 10° right, flat ring 21 cm at 31° right, tall ring 39 cm at 25° right | yes, 90 s | yes, 98 s | – | – |  |
| 10 | post 29 cm at 25° left, flat ring 37 cm at 53° left, tall ring 38 cm at 24° left | yes, 114 s | yes, 121 s | – | – |  |

Distances from the turning axis of the base, left and right as seen from the arm, 0° straight ahead; turned: seen from above, from where the long side of the box (or a face of the cube) points at the arm.
