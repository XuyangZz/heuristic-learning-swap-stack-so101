# ring_stack: 10 random layouts

- Criterion, fixed before the first trial: Both rings are on the post, the flat one below the tall one, both fully down, the post standing; nobody touches anything after the start.
- Code: commit `aca96ee14f7ff8fa84db51423b110b964144eb7a`; layouts drawn with seed 501355 (2026-12-31T13:55:49), spread evenly over all of the desk that the arm reaches and the overhead camera shows: that area cut into 10 pieces of the same size, near and far, from left to right, and one random spot for the post in each, likewise for each ring, in random order. Whether the program manages it there was not asked
- Decisions: fixed rules, no neural network
- Real arm: **not run**
- Simulation, same layouts: 10 of 10 (100 %)
- Simulation, same layouts, harder (weights and friction at random, photo 2.5 mm off, a gripper that tires, a base that gives, joints as sticky as the real arm's): 10 of 10 (100 %)

| # | layout | simulation | harder | real arm | program said on the arm | note |
|---|---|---|---|---|---|---|
| 1 | post 36 cm at 55° right, flat ring 25 cm at 21° right, tall ring 28 cm at 53° right | yes, 101 s | yes, 103 s | – | – |  |
| 2 | post 39 cm at 13° right, flat ring 36 cm at 29° left, tall ring 39 cm at 49° left | yes, 118 s | yes, 177 s | – | – |  |
| 3 | post 17 cm at 72° right, flat ring 30 cm at 63° right, tall ring 29 cm at 65° left | yes, 112 s | yes, 122 s | – | – |  |
| 4 | post 25 cm at 19° right, flat ring 37 cm at 75° right, tall ring 38 cm at 7° left | yes, 92 s | yes, 107 s | – | – |  |
| 5 | post 36 cm at 25° left, flat ring 37 cm at 64° left, tall ring 26 cm at 77° right | yes, 101 s | yes, 222 s | – | – |  |
| 6 | post 24 cm at 53° left, flat ring 36 cm at 11° right, tall ring 24 cm at 1° right | yes, 78 s | yes, 80 s | – | – |  |
| 7 | post 27 cm at 19° left, flat ring 20 cm at 48° right, tall ring 36 cm at 64° right | yes, 91 s | yes, 102 s | – | – |  |
| 8 | post 27 cm at 43° right, flat ring 28 cm at 5° left, tall ring 36 cm at 24° right | yes, 117 s | yes, 124 s | – | – |  |
| 9 | post 40 cm at 30° right, flat ring 21 cm at 43° left, tall ring 22 cm at 26° right | yes, 72 s | yes, 83 s | – | – |  |
| 10 | post 38 cm at 43° left, flat ring 36 cm at 36° right, tall ring 38 cm at 23° left | yes, 119 s | yes, 155 s | – | – |  |

Distances from the turning axis of the base, left and right as seen from the arm, 0° straight ahead; turned: seen from above, from where the long side of the box (or a face of the cube) points at the arm.
