# Troubleshooting

[简体中文](troubleshooting.zh-CN.md) · back to the [README](../README.md#troubleshooting)

Start with `uv run python tools/preflight.py --servos`; it finds most setup problems. Every run leaves `runs/<time>_<task>_<brain>/` with photos,
one JSON file per step and the videos.

## Setting up

| What you see | What to do |
|---|---|
| `... is not set: copy config/rig.example.yaml ...` | Fill in `config/rig.local.yaml` (step 3). |
| `follower port ... not found`, `... camera ... not found` | Check cable and power, and the paths in `rig.local.yaml` against `ls /dev/serial/by-id/` and `ls /dev/v4l/by-id/ /dev/v4l/by-path/`. |
| `... is in use by process N` | Another program (LeRobot, an earlier guide or service) holds the port or camera: stop it. `uv run python -m gso101.service stop` stops the service. |
| `the calibration file does not match what the servos store` | The path points to another arm's file, or the arm was calibrated again since. Point to the right file, or run `lerobot-calibrate` again. |
| `servo settings differ from LeRobot's` | Another program changed them. Connect once with LeRobot (run `lerobot-calibrate` and keep the existing file), then try again. |
| `could not connect to the servos` | Check servo power and cables. The message names the servos that do not answer; each needs its id set (`lerobot-setup-motors`). |
| `joints outside their calibrated range` | A joint turned by hand past its end reads a whole turn off: switch the servo power off and on. If it stays, run `lerobot-calibrate` again. |
| `the servos did not take the starting goal` | A lost packet: try again. If it keeps happening, check the serial cable. |
| Permission denied on `/dev/ttyACM*` | Add yourself to the `dialout` group (and `video` for the cameras), then log in again. |
| A camera cannot be set to 1280×720 or 30 fps | See what it offers with `v4l2-ctl --list-formats-ext`; set `cameras.<name>.fps` in `rig.local.yaml`, or use another camera. |
| The wrist camera drops out while the arm moves | Plug it straight into the computer, not into a hub, and tape its cable to the mount where it leaves the camera. On our arm a loose loop there broke the connection whenever the wrist turned. |

## Calibrating

| What you see | What to do |
|---|---|
| The guide does not see the sheet | Flatten it, avoid glare, keep it fully in view. If the orange boxes are far off, check `above_mm` and `turn_deg`. |
| The guide says a sheet is not flat, or gets stuck | Paper curls: press it flat, or weigh the corners down outside the pattern. All three photos are in `runs/<time>_camera/`. |
| `find_base.py`: model and photo disagree, or it cannot pin the base down | The arm must be folded, uncovered and clearly visible; check the distance you typed in. |
| `calibrate.py arm` ends with `error too large` | Keep only the cube on the desk, check the sizes in `cube_plate.yaml`, and run it again. |
| `self_calibrate.py`: `the outline of the arm does not fit the pictures` | Look at `outline.jpg` in its run folder. The mat must be green and reach under the whole arm, the arm must not be green, and nothing may cover it. Then try again, or go [by hand](calibrate-by-hand.md). |
| `calibrate.py far`: `the finger is not seen clearly, does not count` | Normal for some of the sixteen places: the wrist camera or the other finger covers it. |
| `calibrate.py far`: `the finger was seen clearly in only N of M pictures, 6 are needed` | Nothing was changed. Lay the green mat under all of the reach, light it evenly, keep the camera's cable off the fingertip, and run it again. |
| `calibrate_wrist.py`: only N pictures showed the sheet | The sheet must lie straight ahead, where the wrist camera sees it from above. |
| `calibrate_wrist.py`: `the overhead camera does not see the sheet well enough` | The whole sheet must lie flat in the overhead picture, without glare, and the folded arm must not cover it. The arm has not moved yet. |
| `calibrate_wrist.py`: `not saved: ...` | The line says what is wrong: the sheet is not flat, something moved during the run, the overhead camera and the arm (steps 5 and 6) are off, or something stood in the way and the hand could not lean or rise. The pictures are kept. |

## Running the tasks

| What you see | What to do |
|---|---|
| Things are not found, or "unclear" | Green mat under everything, no strong glare, no dark corners. If task 2 cannot tell which slot the bar is in, switch off a light so that the empty slot shows a shadow, or stick a bit of blue tape on top of the bar. |
| `nothing of the right size on the table` (or `no blob of the right colour and size`), though the cube is in view | Glare is washing out its top. Dim or shade the light, or move the cube off the bright patch. During the calibration fix the light itself: the arm puts the cube down on both sides. |
| Grasps miss on a rig that worked before (`after closing the finger gap is only 3 mm`) | The camera, the base or the mat has probably moved. `uv run python tools/self_calibrate.py --check` tells you without moving the arm; then calibrate again. |
| Grasps always off to one side, or `the post is not inside the ring` again and again | The wrist camera's view of the desk was never calibrated, or the camera was knocked: `uv run python tools/check_wrist.py --save`, or step 7 again. |
| `... the hand cannot take hold of it there, even leaning` | It stands too far out. Put it nearer; on our arm the slot box has not worked beyond 39 cm. |
| `something stands too close to the slot box for the fingers` | Far out the hand takes the box itself and needs room on both sides of it: move the other things away. |
| A ring pops out as the fingers close, or `the fingers closed to 3 mm apart, did not catch` | Photo, arm and wrist camera disagree by a few millimetres, and the fingers have only 8 to spare. `tools/check_wrist.py --save`, then `run.py --task ring_stack --practice aim`. |
| `the rings on the post are in the wrong order`, although they are right | The program reads the stack in the photo from above, and sheets lying flat cannot show where the middle of the lens is. Let the arm calibrate itself: of 46 photos of a correct stack it then read 39 right, with the sheet's calibration none. |
| `no Gemini key found`, or the quota is used up | Only with `--brain gemini`: put the key into `.env`; the free tier allows 20 calls a day. |

## Simulation

| What you see | What to do |
|---|---|
| The simulator fails to create a rendering context | `MUJOCO_GL=osmesa` with OSMesa installed, or a machine with a GPU. |
| The computer runs out of memory | Fewer jobs: a simulated desk takes about 2 GB, and a test process grows to several GB. |
