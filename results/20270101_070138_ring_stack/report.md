# ring_stack: 10 random layouts

- Criterion, fixed before the first trial: Both rings are on the post, the flat one below the tall one, both fully down, the post standing; nobody touches anything after the start.
- Code: commit `bda8380942b68f34dae4359909fe32d3862db453`; layouts drawn with seed 20270112 (2027-01-01T07:01:35), spread evenly over all of the desk that the arm reaches and the overhead camera shows: that area cut into 10 pieces of the same size, near and far, from left to right, and one random spot for the post in each, likewise for each ring, in random order. Whether the program manages it there was not asked
- Decisions: fixed rules, no neural network
- Real arm: **not run**
- Simulation, same layouts: 10 of 10 (100 %)
- Simulation, same layouts, harder (weights and friction at random, photo 2.5 mm off, a gripper that tires, a base that gives, joints as sticky as the real arm's): 10 of 10 (100 %)

| # | layout | simulation | harder | real arm | program said on the arm | note |
|---|---|---|---|---|---|---|
| 1 | post 20 cm at 40° left, flat ring 25 cm at 37° right, tall ring 38 cm at 23° left | yes, 77 s | yes, 141 s | – | – |  |
| 2 | post 25 cm at 6° left, flat ring 33 cm at 68° left, tall ring 26 cm at 24° right | yes, 90 s | yes, 192 s | – | – |  |
| 3 | post 33 cm at 32° left, flat ring 36 cm at 6° right, tall ring 37 cm at 50° left | yes, 113 s | yes, 125 s | – | – |  |
| 4 | post 33 cm at 1° right, flat ring 30 cm at 50° left, tall ring 39 cm at 56° right | yes, 112 s | yes, 117 s | – | – |  |
| 5 | post 26 cm at 27° right, flat ring 33 cm at 73° right, tall ring 31 cm at 45° right | yes, 111 s | yes, 119 s | – | – |  |
| 6 | post 37 cm at 30° right, flat ring 32 cm at 27° left, tall ring 39 cm at 2° left | yes, 114 s | yes, 267 s | – | – |  |
| 7 | post 34 cm at 79° right, flat ring 22 cm at 81° right, tall ring 38 cm at 22° right | yes, 97 s | yes, 154 s | – | – |  |
| 8 | post 19 cm at 80° right, flat ring 33 cm at 45° right, tall ring 30 cm at 6° left | yes, 117 s | yes, 215 s | – | – |  |
| 9 | post 21 cm at 47° right, flat ring 27 cm at 6° left, tall ring 21 cm at 37° left | yes, 83 s | yes, 87 s | – | – |  |
| 10 | post 34 cm at 62° left, flat ring 17 cm at 57° right, tall ring 27 cm at 83° right | yes, 101 s | yes, 156 s | – | – |  |

Distances from the turning axis of the base, left and right as seen from the arm, 0° straight ahead; turned: seen from above, from where the long side of the box (or a face of the cube) points at the arm.
