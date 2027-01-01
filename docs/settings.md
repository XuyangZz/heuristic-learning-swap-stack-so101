# Which settings come from our rig

[简体中文](settings.zh-CN.md) · back to the [README](../README.md)

| Setting | Where | On your rig |
|---|---|---|
| Serial port, cameras, LeRobot calibration file | `config/rig.local.yaml` | **fill in** |
| Object sizes | `config/tasks/*.yaml` | **measure**, then `measured: true` |
| Overhead camera: lens and place; joint zeros; desk height | `tools/self_calibrate.py`, or by hand `tools/guide.py`, `tools/find_base.py`, `tools/calibrate.py arm` | **calibrate** |
| Wrist camera: lens and place on the gripper | `tools/calibrate_wrist.py` | **calibrate** (the arm moves) |
| How the wrist camera sees the desk (task 3, also used by task 2) | `tools/check_wrist.py --save` | **calibrate** (the arm moves) |
| The far part of the desk | `tools/calibrate.py far` | **calibrate** if you set `workspace.far_mm` |
| Folded rest pose (`arm.rest_deg`) | `config/rig.yaml` | must be a pose the arm keeps with the power off, which you see only by trying; `tools/preflight.py` checks that it is within your joints' range; change in `rig.local.yaml` |
| What the arm hides in photos (`arm_shadow_mm`, `aside_shadow_mm`) | `config/rig.yaml` | check with `tools/calibrate.py check`; change if your camera sits elsewhere |
| Joint friction and sag (`motion.friction_deg`, `support_deg_per_nm`), weight of the wrist camera | `config/rig.yaml` | start with ours; measure again only if moves jerk or end beside the target |
| Gripper conversion, workspace, speeds | `config/rig.yaml` | keep; `gripper.closed_pct` should be close to what your closed gripper reads |
| Room the wrist camera needs beside the base (`NOOK`), grasping heights (`feel:`) | code and task files | keep unless your camera mount is larger |
| Classifier for a tipped flat ring (`turned_classifier`) | `config/rig.yaml` | leave off; it was trained on our wrist pictures, and scored trials never use it |
