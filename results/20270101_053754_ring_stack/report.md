# ring_stack: 10 random layouts

- Criterion, fixed before the first trial: Both rings are on the post, the flat one below the tall one, both fully down, the post standing; nobody touches anything after the start.
- Code: commit `80a25dfe478999f45017cf782a94d6cdb12b40fa`; layouts drawn with seed 20270103 (2027-01-01T05:37:50), spread evenly over all of the desk that the arm reaches and the overhead camera shows: that area cut into 10 pieces of the same size, near and far, from left to right, and one random spot for the post in each, likewise for each ring, in random order. Whether the program manages it there was not asked
- Decisions: fixed rules, no neural network
- Real arm: **not run**
- Simulation, same layouts: 10 of 10 (100 %)
- Simulation, same layouts, harder (weights and friction at random, photo 2.5 mm off, a gripper that tires, a base that gives, joints as sticky as the real arm's): 6 of 10 (60 %)

| # | layout | simulation | harder | real arm | program said on the arm | note |
|---|---|---|---|---|---|---|
| 1 | post 36 cm at 88° right, flat ring 35 cm at 9° left, tall ring 26 cm at 31° right | yes, 116 s | **no**, 120 s | – | – |  |
| 2 | post 25 cm at 29° right, flat ring 16 cm at 78° right, tall ring 30 cm at 7° left | yes, 80 s | **no**, 73 s | – | – |  |
| 3 | post 39 cm at 6° right, flat ring 33 cm at 61° right, tall ring 20 cm at 34° left | yes, 92 s | yes, 261 s | – | – |  |
| 4 | post 25 cm at 22° left, flat ring 34 cm at 27° right, tall ring 18 cm at 57° right | yes, 77 s | yes, 166 s | – | – |  |
| 5 | post 30 cm at 73° right, flat ring 21 cm at 58° right, tall ring 36 cm at 35° right | yes, 94 s | yes, 472 s | – | – |  |
| 6 | post 26 cm at 59° left, flat ring 24 cm at 34° right, tall ring 40 cm at 9° left | yes, 93 s | yes, 359 s | – | – |  |
| 7 | post 37 cm at 43° left, flat ring 32 cm at 30° left, tall ring 27 cm at 72° right | yes, 117 s | **no**, 107 s | – | – |  |
| 8 | post 37 cm at 26° right, flat ring 20 cm at 66° left, tall ring 37 cm at 71° left | yes, 99 s | **no**, 143 s | – | – |  |
| 9 | post 31 cm at 57° right, flat ring 32 cm at 67° left, tall ring 39 cm at 26° left | yes, 116 s | yes, 145 s | – | – |  |
| 10 | post 36 cm at 15° left, flat ring 25 cm at 4° left, tall ring 37 cm at 55° right | yes, 96 s | yes, 103 s | – | – |  |

Distances from the turning axis of the base, left and right as seen from the arm, 0° straight ahead; turned: seen from above, from where the long side of the box (or a face of the cube) points at the arm.
