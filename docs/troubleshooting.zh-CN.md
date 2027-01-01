# 出问题时

[English](troubleshooting.md) · 回到 [README](../README.zh-CN.md#出问题时)

先运行 `uv run python tools/preflight.py --servos`，大部分安装问题它都能查出来。每次运行都会留下 `runs/<时间>_<任务>_<做决定的>/`，里面有照片、每一步一个 JSON 文件，还有录像。

## 安装

| 看到什么 | 怎么办 |
|---|---|
| `... is not set: copy config/rig.example.yaml ...` | 填写 `config/rig.local.yaml`（第 3 步）。 |
| `follower port ... not found`、`... camera ... not found` | 检查线和电源，对照 `ls /dev/serial/by-id/`、`ls /dev/v4l/by-id/ /dev/v4l/by-path/` 检查 `rig.local.yaml` 里的路径。 |
| `... is in use by process N` | 端口或相机被别的程序占着（LeRobot、之前开的网页引导或服务），先关掉。`uv run python -m gso101.service stop` 停服务。 |
| `the calibration file does not match what the servos store` | 路径指向了别的机械臂的文件，或之后又校准过。改成正确的文件，或重新运行 `lerobot-calibrate`。 |
| `servo settings differ from LeRobot's` | 别的程序改过。用 LeRobot 连接一次（运行 `lerobot-calibrate`，直接回车沿用现有文件），再试。 |
| `could not connect to the servos` | 检查舵机的电源和线。提示里会点名没应答的舵机；每个舵机都要设好编号（`lerobot-setup-motors`）。 |
| `joints outside their calibrated range` | 关节被手扳过了头，读数差一整圈：舵机电源关掉再开。还不行就重新运行 `lerobot-calibrate`。 |
| `the servos did not take the starting goal` | 丢包了，再试一次。总这样就检查串口线。 |
| `/dev/ttyACM*` 权限不足 | 把自己加进 `dialout` 组（相机加 `video` 组），重新登录。 |
| 相机设不了 1280×720 或 30 fps | `v4l2-ctl --list-formats-ext` 看支持什么；在 `rig.local.yaml` 里把 `cameras.<名字>.fps` 设成它支持的值，或换一个相机。 |
| 手臂一动，腕部相机就掉线 | 直接插到电脑上，不要经过集线器；把线在相机出线的地方用胶带贴在支架上。我们的机械臂上，那里悬着一圈线，手腕一转就断。 |

## 标定

| 看到什么 | 怎么办 |
|---|---|
| 引导网页认不出标定纸 | 把纸压平、避开反光、整张都在画面里。橙色框偏得很远的话，检查 `above_mm` 和 `turn_deg`。 |
| 引导网页说纸不平，或停在“Stop here” | 纸卷了：压平，或在图案外面压住四角。三张照片都在 `runs/<时间>_camera/`。 |
| `find_base.py` 说模型和照片对不上或定不下来 | 机械臂要折叠、不被遮挡、看得清；重新核对填的到底座的距离。 |
| `calibrate.py arm` 最后显示 `error too large` | 桌上只留方块，核对 `cube_plate.yaml` 的尺寸，重做。 |
| `self_calibrate.py` 说 `the outline of the arm does not fit the pictures` | 看它的运行文件夹里的 `outline.jpg`。桌垫要是绿色的，整条手臂下面都要铺到；手臂不能是绿色的，也不能被东西挡住。改好再试，或改用[人工标定](calibrate-by-hand.zh-CN.md)。 |
| `calibrate.py far`：`the finger is not seen clearly, does not count` | 16 个地方里有几处这样是正常的：手指被腕部相机或另一根手指挡住了。 |
| `calibrate.py far`：`the finger was seen clearly in only N of M pictures, 6 are needed` | 标定没有被改动。绿色桌垫要铺到手够得到的每一处，光要匀，别让相机的线搭在指尖上，再运行一次。 |
| `calibrate_wrist.py`：只有 N 张照片看到了纸 | 纸要放在正前方，手悬到上方时腕部相机看得见。 |
| `calibrate_wrist.py`：`the overhead camera does not see the sheet well enough` | 整张纸要平放在头顶相机的画面里，不能反光，也不能被折叠着的手臂挡住。这时手臂还没动。 |
| `calibrate_wrist.py`：`not saved: ...` | 那一行会说哪里不对：纸没压平、中途有东西动过、头顶相机和机械臂（第 5、6 步）没标好，或者旁边有东西挡着，手没法倾斜和抬高。照片都留着。 |

## 运行任务

| 看到什么 | 怎么办 |
|---|---|
| 找不到东西，或说 unclear | 桌垫铺满，不要有强反光和暗角。任务二分不出白条在哪个槽的话，关掉一盏灯让空槽里有阴影，或在白条顶上贴一小块蓝胶带。 |
| 方块明明在画面里，却报 `nothing of the right size on the table`（或 `no blob of the right colour and size`） | 反光把方块顶面照白了。把灯调暗或挡住，或把方块挪出亮斑。标定时要改灯光本身：方块会被放到左右两边。 |
| 以前能用，现在抓空（`after closing the finger gap is only 3 mm`） | 多半是相机、底座或桌垫动过了。`uv run python tools/self_calibrate.py --check` 能告诉你，机械臂不动；然后重新标定。 |
| 抓取总偏向一边，或反复说 `the post is not inside the ring` | 腕部相机看到的桌面没标定过，或者它被碰歪了：运行 `uv run python tools/check_wrist.py --save`，或重做第 7 步。 |
| `... the hand cannot take hold of it there, even leaning` | 东西放得太远，挪近一点；在我们的机械臂上，槽盒在 39 cm 以外还没做成过。 |
| `something stands too close to the slot box for the fingers` | 在远处，手直接夹盒子，两侧都要留出空位：把旁边的东西挪开。 |
| 手指一合环就飞出去，或说 `the fingers closed to 3 mm apart, did not catch` | 照片、手臂、腕部相机之间差了几毫米，而手指两侧只有 8 mm 余量。先运行 `tools/check_wrist.py --save`，再运行 `run.py --task ring_stack --practice aim`。 |
| 环明明套对了，却说 `the rings on the post are in the wrong order` | 套好的环是从上方的照片里认的，而平放的标定纸定不出镜头的中心。让机械臂自己标定：同样 46 张套对了的照片，它读对 39 张，用标定纸的一张都读不对。 |
| `no Gemini key found`，或额度用完 | 只有用 `--brain gemini` 才会碰到：把密钥写进 `.env`；免费额度每天 20 次。 |

## 仿真

| 看到什么 | 怎么办 |
|---|---|
| 仿真建不出渲染上下文 | 装 OSMesa 并设 `MUJOCO_GL=osmesa`，或换有显卡的电脑。 |
| 内存不够 | 少开几个进程：一张仿真桌面约 2 GB，测试进程会涨到几 GB。 |
