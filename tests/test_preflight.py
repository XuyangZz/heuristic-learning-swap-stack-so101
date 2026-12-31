"""What tools/preflight.py tells a person (or their agent) to do next."""
import pytest

from tools.preflight import TASKS, next_step

DONE = {"linux": True, "settings": True, "arm_file": True, "top": True, "wrist": True, "measured": {t: True for t in TASKS},
        "overhead": True, "arm": True, "eye": True, "desk": True}


@pytest.mark.parametrize("task, missing, says", [
    ("cube_plate", {}, "step 8: run it"),
    ("cube_plate", {"linux": False, "settings": False}, "only the simulation runs"),
    ("cube_plate", {"settings": False, "top": False}, "step 3: fill in config/rig.local.yaml"),
    ("cube_plate", {"measured": {"cube_plate": False}}, "measured: true in config/tasks/cube_plate.yaml"),
    ("cube_plate", {"arm": False}, "step 6"),
    ("cube_plate", {"wrist": False, "eye": False, "desk": False}, "step 8: run it"),      # task 1 needs no wrist camera
    ("slot_swap", {"eye": False}, "step 7"),
    ("slot_swap", {"desk": False}, "step 8: run it"),
    ("ring_stack", {"desk": False}, "tools/check_wrist.py --save"),
    ("ring_stack", {"overhead": False, "arm": False}, "step 5"),
    ("cube_plate", {"far": False}, "tools/calibrate.py far"),
    ("cube_plate", {"far": False, "arm": False}, "step 6"),
])
def test_names_the_first_thing_still_missing(task, missing, says):
    assert says in next_step(task, {**DONE, **missing})
