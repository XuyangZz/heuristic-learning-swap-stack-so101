# slot_swap: 10 random layouts

- Criterion, fixed before the first trial: The bar stands fully down in the other slot and the box stands flat on the desk; nobody touches anything after the start.
- Code: commit `aeb873ec36a9096bda18748c7264ad0d7ead532c`; layouts drawn with seed 749486 (2026-12-30T22:38:23)
- Decisions: fixed rules, no neural network
- Real arm: **9 of 10 (90 %)**
- Simulation, same layouts: 10 of 10 (100 %)
- Calibration files used on the arm: 6c1a8d8065cc
- Real batches of this code before this one: 0 (so this is the first try of this version on the arm)

| # | simulation | real arm | program said | s | note |
|---|---|---|---|---|---|
| 1 | yes | yes | done | 34 | gripper overload alarm (status 0x20) during the run, cleared by the driver |
| 2 | yes | yes | done | 50 |  |
| 3 | yes | **no** | broke off | 7 | interrupted by our own tool: the control page was restarted while the trial was running, which broke the run off after 7 s; counted as a failure |
| 4 | yes | yes | done | 36 |  |
| 5 | yes | yes | done | 38 |  |
| 6 | yes | yes | done | 38 |  |
| 7 | yes | yes | done | 33 | a lamp was switched back on before the start: in the darker part of the desk the white box read pink and was not recognised |
| 8 | yes | yes | done | 35 |  |
| 9 | yes | yes | done | 36 |  |
| 10 | yes | yes | done | 35 |  |
