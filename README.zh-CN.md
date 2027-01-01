# heuristic-learning-swap-stack-so101

一条便宜的 SO-101 机械臂做三件事，程序用**启发式学习**写成：编程 agent 写代码，看仿真和真机上哪里做坏了，再改代码。机械臂做的每一步都是代码，不跑神经网络，没有录过示教，也没有训练策略。

[English](README.md)

![真机上的三个任务](docs/three_tasks.gif)

*都是真机。**1**：把 38 cm 外的方块放进盘子。**2**：把白条换到另一个槽，腕部相机视角。**3**：把两个环套到柱子上，也是腕部相机视角。第 2 段是记分试验；第 1、3 段来自不记分的彩排，第 3 段剪掉了扁环的前五次尝试，以及去拿高环的那段。加速 2 到 5 倍。*

## 结果

| 任务 | 真机记分 | 真机彩排，不记分<br>（[全部 12 次](docs/results.zh-CN.md#真机彩排不记分)，到 2027-01-01） | 仿真，随机 10 题<br>（提交 `66d8996`） |
|---|---|---|---|
| **一 · `cube_plate`**<br>方块放进盘子 | 还没做 | 近处：做成，离盘心 3 mm<br>方块、盘子都在 38 cm 外：做成，离盘心 5 mm | 10/10 |
| **二 · `slot_swap`**<br>白条换到另一个槽 | **9/10**<br>v1.1，提交 `aeb873e`，盒子在近处 | 近处：做成<br>33 和 39 cm 外：做成<br>40–41 cm 外：**三次都没成**，都停下来说明了 | 10/10 |
| **三 · `ring_stack`**<br>两个环套上柱子 | 还没做 | 近处：做成，改过后**失败一次**，再改后做成<br>三样都在 38–41 cm 外：做成 | 10/10 |

**怎样算做成**，在第一次试验之前就写定了。任务一：方块中心离盘子中心不超过 35 mm。任务二：白条完全落到另一个槽底，盒子平放在桌上。任务三：两个环都落到底，扁环在下，柱子站着。三个任务都要求：开始以后没有人碰任何东西。

**记分**的意思是：随机出 10 题，第一题开跑前就提交；代码冻结；每一题都留着，失败的也留。任务二这 10 题用的是提交 `aeb873e`：[题目、照片和报告](results/20261230_223903_slot_swap/report.md)。没成的那一题，是我们重启了自己的记分页面，把它打断了。那个版本只在 21 cm 以内做得到，约占手臂够得到的桌面的十分之一；这 10 题就是从那一块里抽的，规划不出来的没有收进来。从 v2 起，题目从整个范围里抽，不管程序在那里做不做得到。接下来要记的是任务一、任务三，以及覆盖全范围的任务二。

**我们的题目**铺满手臂够得到、相机也看得全的整个范围，远近都有，各种角度都有。下面是这个版本在仿真里跑的 30 题（[一](results/20270101_090150_cube_plate/report.md)、[二](results/20270101_090154_slot_swap/report.md)、[三](results/20270101_090200_ring_stack/report.md)）：每个任务 10/10；换成更难的条件（重量和摩擦随机、照片偏 2.5 mm、夹爪会累、底座会晃、关节发涩）再跑，依次是 10/10、10/10、9/10。但仿真代替不了真机，彩排就说明了这一点。

![三个任务各十题](docs/layouts.jpg)

*数字是题号。1：橙色是方块，蓝圈是盘子。2：橙色是白条开始时所在的槽。3：白圈是柱子，蓝圈是扁环，橙圈是高环。*

更早的版本还在真机上无人看管连续跑过：任务二往返 30 轮全部做成；任务三先是 36 轮成 31 轮，改过以后 12 轮成 11 轮。这些和其他所有测量，包括不那么好的，都在 [docs/results.zh-CN.md](docs/results.zh-CN.md)。带视频的文章：[任务一](https://xuyangzz.github.io/projects/so101-cube-plate.html)、[任务二](https://xuyangzz.github.io/projects/so101-slot-swap.html)、[任务三](https://xuyangzz.github.io/projects/so101-ring-stack.html)。

## 三种用法

| 你手上有 | 从这里开始 |
|---|---|
| 只有一台电脑 | [先在仿真里跑](#先在仿真里跑) |
| 一条 SO-101 和两个摄像头 | [在你自己的机械臂上做](#在你自己的机械臂上做)，共九步 |
| 编程 agent（Claude Code、Codex、Cursor 等） | 用它打开这个文件夹，说下面这句话，它会带你做上面任意一种 |

> 读 AGENTS.md，告诉我这套环境现在到哪一步了，然后一步步带我做。

它先看已经配好了什么，不会让机械臂动，再告诉你还缺什么、哪些地方已知做得不好。没有你点头，它不会给机械臂上电或让它动。规矩写在 [AGENTS.md](AGENTS.md) 里。

## 先在仿真里跑

需要 [uv](https://docs.astral.sh/uv/)，电脑是 Linux 或 macOS。Linux 上用 EGL 画图；没有显卡就装 OSMesa，并设 `MUJOCO_GL=osmesa`。

```bash
git clone https://github.com/XuyangZz/heuristic-learning-swap-stack-so101.git
cd heuristic-learning-swap-stack-so101
uv sync
```

**看它做。** 随机摆放，一题接一题，在浏览器里打开 http://localhost:8765：

```bash
uv run python -m sim.watch --task slot_swap --far
```

另外两个任务用 `--task ring_stack --far` 和 `--task cube_plate`。在远程电脑上跑的话要转发端口：`ssh -L 8765:localhost:8765 用户@主机`。

**数一数能成几次。** 先随机出 10 题，再跑（每个进程约 2 GB 内存）：

```bash
uv run python tools/trials.py plan --task slot_swap --n 10 --sim --far 420
uv run python tools/trials.py sim results/<上一条命令给出的文件夹> --jobs 2
```

第二条加上 `--harder`，就是上面说的更难的条件。

**把真机流程空跑一遍。** 给自己的机械臂上电之前值得做一次。程序和后台服务都和真机一样，只是背后换成仿真的机械臂：

```bash
uv run python -m gso101.service run --sim   # 终端一
uv run python tools/self_calibrate.py       # 终端二：机械臂自己标定，约 9 分钟
uv run python run.py --yes                  # 终端二：方块放进盘子
uv run python -m gso101.service stop
```

## 在你自己的机械臂上做

### 需要什么

| | |
|---|---|
| **机械臂** | SO-101 从臂，6 个 STS3215 舵机，装好，用 LeRobot 校准过。不需要主臂。 |
| **头顶相机** | USB 摄像头，能出 1280 × 720 MJPG、每秒 30 帧，在桌面上方约 55 cm 处垂直向下看。挂在哪，[决定了你能用多大一块桌面](#哪些条件决定东西能放在哪)。 |
| **腕部相机** | 同样的摄像头装在夹爪上，朝着指尖（SO-ARM100 项目有可打印的支架）。任务二、三要用。 |
| **绿色桌垫** | 纯色、不反光、**绿色**，铺满整个工作区。程序靠“不是绿色”来找东西。 |
| **物体** | 任务一：约 3 cm 的方块，直径约 14 cm 的白色纸盘。任务二、三：[白色打印件](docs/parts)，有 STL 文件和尺寸。 |
| **标定纸** | [docs/calibration_board_A4.pdf](docs/calibration_board_A4.pdf)，A4 横向，打印时选“实际大小”，不要选“适合页面”。用尺子量一下：黑白格区域应当是 270 × 189 mm。只做任务一、又让机械臂自己标定的话，不用打印。 |
| **电脑** | Linux，有接机械臂和两个相机的 USB 口。 |
| **电源开关** | 伸手够得到，能**立刻**切断机械臂的电。 |

### 安全

- 机械臂会自己动，`calibrate.py` 和 `check_wrist.py` 一运行就动。电源开关放在手边，人看着它。`uv run python -m gso101.service hold` 能让它停在原地，但代替不了断电。
- 通电出力之前，程序会核对串口、标定文件、舵机设置、温度和关节范围，有一项不对就停下。
- 机械臂由后台服务托着：任务程序崩了，手臂停在原处，不会掉下来。
- 相机、底座或桌垫被碰过，要重新标定（第 5、6 步）。

### 哪些条件决定东西能放在哪

东西能放的地方，是三块区域重叠的部分：手臂够得到的、头顶相机**完整**看得到的、桌面空着的。这三块都取决于机械臂和相机怎么装，所以你的范围会和我们的不一样。相机标定好以后，下面这条命令会把范围画在你自己桌面的照片上，并说明被什么限制住了。机械臂不会动：

```bash
uv run python tools/range.py
```

<img src="docs/range.jpg" width="640" alt="作者桌面上东西能放的地方">

这是我们的桌面，距离从底座的转轴算起。绿色：手竖直就够得到（25 cm）。橙色：手要向外前倾才够得到（41 cm，见[伸得更远](#伸得更远可选)）。红色：手臂够得到，但不能放东西。最下面那条红色是相机造成的：照片正好到转轴为止，放在 90° 的盒子会被切掉一半。这样算下来，手臂够得到的地方有 78% 能用。

| | 我们的情况 | 决定什么 | 你的不一样时 |
|---|---|---|---|
| **相机高度** | 离桌面 56 cm | 照片里有多大一块桌面 | 见下面的对照表 |
| **相机位置** | 转轴前方 30 cm，左右居中 | 看到的是哪一块桌面 | 靠近机械臂，两侧看得更全；远离，前方看得更远 |
| **相机朝向** | 垂直向下，机械臂在照片下方 | 照片边缘处的位置和大小准不准 | 倾斜不超过 15°；机械臂在照片另一边时改 `turn_deg` |
| **镜头** | 1280 × 720 时视角 84° × 54° | 和高度一起决定看到多大 | 视角更窄的要挂得更高 |
| **底座夹紧** | 伸远时夹紧 | 手能不能前倾：不夹 25 cm，夹紧 41 cm | 没夹紧就不要设 `workspace.far_mm` |
| **底座关节** | 左右各能转 109° | 两侧能到多偏 | 从你的 LeRobot 标定文件里读 |
| **腕部相机的线** | 手腕转到 ±90° 都够长 | 手腕能不能两边转 | `wrist_checked`，见[第 8 步](#8-运行三个任务) |
| **折叠时的手臂** | 夹爪朝正前方 | 它正前方不能放东西（宽 10 cm、到 21 cm 远） | `arm.rest_deg`、`arm_shadow_mm` |
| **绿色桌垫** | 铺满照片 | 在哪里能认出东西 | 要铺满你想用的整块地方 |
| **空地** | 橙线以内的全部 | 手能扫到哪里，它在桌面上方 5–8 cm 处经过 | 程序不知道墙、柱子和人在哪 |
| **灯光** | 室内灯，有的地方偏暗 | 白色看起来是不是白的；光线暗时白盒子会发粉 | 整块地方都要照匀 |
| **物体尺寸** | [打印件的尺寸](docs/parts) | 手指放多低 | 量你自己的（第 4 步） |
| **标定** | 近处：第 5、6 步；远处：`calibrate.py far` | 手能不能到照片说的位置 | 28 cm 以外必须先做远处的 |

**相机挂多高。** 用我们的镜头，垂直向下，左右居中：

| 高度 | 最合适的位置（转轴前方） | 照片里的桌面 | 手臂够得到的地方能看到多少：竖直 / 前倾 |
|---|---|---|---|
| 45 cm | 20 cm | 79 × 45 cm | 88% / 77% |
| 50 cm | 20 cm | 88 × 49 cm | 94% / 93% |
| 56 cm | 22 cm | 98 × 55 cm | 100% / 100% |
| 65 cm | 26 cm | 114 × 64 cm | 100% / 100% |
| 80 cm | 26 cm | 140 × 79 cm | 100% / 100% |

我们的相机比最合适的位置靠外 8 cm，所以看不全整个半圆，就这样留着没改。我们只试过 56 cm（每像素 0.8 mm），挂得高很多时精度会下降。

### 1. 安装

```bash
sudo apt install ffmpeg v4l-utils psmisc   # 还要装 uv：https://docs.astral.sh/uv/
git clone https://github.com/XuyangZz/heuristic-learning-swap-stack-so101.git
cd heuristic-learning-swap-stack-so101
uv sync
```

### 2. 用 LeRobot 设置机械臂

把 LeRobot 装在它自己的环境里，按它的 [SO-101 指南](https://huggingface.co/docs/lerobot/so101)做：

```bash
lerobot-find-port
lerobot-setup-motors --robot.type=so101_follower --robot.port=/dev/ttyACM0
lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=my_follower
```

校准时，除了 `wrist_roll`，每个关节都要转到**两头**：本程序把中点当作零位。最后一条命令会显示标定文件存在哪，第 3 步要填这个路径。（在 LeRobot 0.6.1 上试过。本程序不依赖 LeRobot，只核对舵机里的数值和这个文件是否完全一致。）

### 3. 描述你的环境

```bash
cp config/rig.example.yaml config/rig.local.yaml
ls -l /dev/serial/by-id/                  # 机械臂的串口
ls -l /dev/v4l/by-id/ /dev/v4l/by-path/   # 相机：用带 ...-video-index0 的链接
```

填 `config/rig.local.yaml`，每一项写什么，文件里都有注释。两个同型号的摄像头常常共用一个 `by-id` 名字，那就用 `by-path`，并且别再换 USB 口。然后把机械臂折成休息姿势，断电时它要能自己待住：

<img src="docs/rest_pose.jpg" width="400" alt="从侧面看折叠的机械臂：大臂和小臂向后叠在底座上方，手朝前下方">

从底座到手腕，五个关节依次是 0、-101、93、55、0 度（`arm.rest_deg`）。打开电源，运行只读检查：

```bash
uv run python tools/preflight.py --servos
```

最后一行会说下一步该做什么。加上 `--task ring_stack`（或别的任务），就问那个任务还缺什么。

### 4. 量你自己的物体

把**你的**尺寸填进 `config/tasks/cube_plate.yaml`（任务二、三还有 `slot_swap.yaml` 和 `ring_stack.yaml`），再设 `measured: true`。在那之前，程序不会在真机上跑这个任务。任务三要量哪 11 个尺寸，见 [docs/ring_sizes.svg](docs/ring_sizes.svg)。

### 5 和 6. 标定头顶相机和机械臂

程序要知道：头顶相机在哪、镜头怎样、关节差几度、桌面多高。有两种做法，选一种。

| | 机械臂自己标定 | [人工标定](docs/calibrate-by-hand.zh-CN.md) |
|---|---|---|
| 要准备 | 清空的桌面 | 打印的标定纸、尺子、方块、清空的桌面 |
| 你要做 | 点头让它动，守着电源开关 | 把纸摆三个位置，量一个距离，放好方块，守着电源开关 |
| 被碰过以后 | 再运行同一条命令，约 3 分钟 | 两步都重做 |
| 手指差多少（我们的机械臂，19 处） | 两次平均 2.1 和 2.2 mm，最大 4.7 | 平均 2.5 mm，最大 6.4 |

**机械臂自己标定**，就是在头顶相机下面摆姿势：程序把手臂三维模型的轮廓套到照片里的手臂上，由此算出相机在哪、关节差几度。中途合拢的手指会在六个地方轻碰桌面。

清空手臂前面的桌面：底座周围 35 cm 以内不能有高过 4 cm 的东西，折叠着的夹爪正前方什么都别放，画面里不要有手和袖子。手腕会向两边各转到 95°，看一下腕部相机的线够不够长。站到电源开关旁边，然后：

```bash
uv run python -m gso101.service run --real --motion   # 终端一，一直开着
uv run python tools/self_calibrate.py                 # 终端二，约 5 分钟
```

**怎样算过：** 出现 `passed, saved into the calibration file`，并且 `runs/<时间>_self_calibration/outline.jpg` 里的红线贴着手臂的边。它信不过自己的结果时，会说明原因，什么都不保存；那就改用[人工标定](docs/calibrate-by-hand.zh-CN.md)。目前它只在一条真机械臂上跑过，就是我们这条。

怀疑相机或底座动过，加 `--check` 问它，机械臂不动；再去掉 `--check` 运行一次，它会重新找到相机。修过机械臂或换了桌子，加 `--all`。

### 7. 标定腕部相机

任务二、三要做。把整张标定纸放在手臂正前方、头顶相机看得到的地方，服务保持运行：

```bash
uv run python tools/calibrate_wrist.py   # 几分钟，最多摆 90 个姿势
```

**怎样算过：** 最后出现 `saved to config/wrist_camera.json`，并且 `runs/<时间>_wrist_camera/fingers.jpg` 里的橙色形状压在两根手指上。两台相机看到的纸相差不到 5 mm 才会保存；否则会显示 `not saved:` 和原因。

它还会报出手臂往侧面歪了多少、手臂自己的“毫米”有多长，这两件事关节读数看不出来。程序已经算进去了，不用你处理。照片都留着：以后重新标定了手臂，只要两台相机都没动过，加上 `--again runs/<时间>_wrist_camera` 就能用这些照片重算，手臂不动。

### 8. 运行三个任务

先把东西放在近处：离底座 25 cm 以内，但不要在折叠着的夹爪正前方。每一步之前，程序会说它要做什么，并问 `Go ahead? [y/N]`。**第一次提问之前手臂就可能会动：** 照片里少了东西时，它会先转到一边再拍一张。每次运行的照片、录像和日志都在 `runs/` 里。

**任务一：方块放进盘子**

```bash
uv run python run.py
```

出现 `local check: passed` 就是做成了。

**任务二：白条换到另一个槽。** 盒子可以转任意角度。头几次把它放在 [docs/slot_box_area.jpg](docs/slot_box_area.jpg) 的绿色区域，槽对着底座，这样不用先拖。前半段连续成功三次，再做完整的换槽：

```bash
uv run python run.py --task slot_swap --practice pull --times 3    # 拔出白条，再放回去
uv run python run.py --task slot_swap --practice shift --times 3   # 再加上移到另一个槽上方
uv run python run.py --task slot_swap --times 3
```

你要先在断电时用手把手腕转到 -90°，确认腕部相机的线够长；在那之前机械臂只往一个方向转，有些角度的盒子夹不了。确认后在 `config/rig.local.yaml` 里写 `wrist_checked: true`。

**任务三：两个环套上柱子。** 柱子和两个环放在 [docs/ring_area.jpg](docs/ring_area.jpg) 的绿色区域，彼此隔开 5 cm 以上。先看手碰到桌面时会不会退回来，再让程序量出腕部相机和照片差多少；在我们的机械臂上，不做后面这一步环会被挤飞：

```bash
uv run python run.py --task ring_stack --practice touch   # 在空桌面上轻点几下
uv run python tools/check_wrist.py --save                 # 约 1.5 分钟，在零件上方较高处动；一运行就动
uv run python run.py --task ring_stack --practice aim     # 约 3 分钟，把环放到几个地方
```

然后练习，再套：

```bash
uv run python run.py --task ring_stack --practice pick --times 3
uv run python run.py --task ring_stack --practice hover --times 3
uv run python run.py --task ring_stack
```

**无人看管连续运行**，只在多次有人看着成功之后再用：任务二（换过去再换回来）或任务三（套上再拆开）加 `--cycles 30`。能自己补救的它会补救，舵机热了会歇；连续失败，或者你在记录文件夹里建一个名叫 `STOP` 的文件，它就停。

### 伸得更远（可选）

手竖直时，程序最远做到离机械臂 25–28 cm。手向外前倾，能到 41 cm：任务一直接在那里抓和放；任务二、三先把太远的东西弄近，再照常做。在真机上，每个任务在远处目前只做成过一两次，见[已知问题](#已知问题)。只在近处做的话，跳过这一节。

1. **把底座夹紧在桌上。** 手臂伸直时，自重会把只是摆在桌上的底座翘起来。夹具和线不能超出底座中线两侧 9 cm，伸出来的部分要低于 5 cm：手现在也会在那里动。
2. **看腕部相机的线。** 断电后用手把手腕转到 -90°，线不能绷紧。
3. **设置距离**，在 `config/rig.local.yaml` 里写：

   ```yaml
   workspace:
     far_mm: 420
   wrist_checked: true
   ```
4. **标定远处**，放在所有标定的最后；每次重新自动标定，或重新跑 `calibrate.py arm` 之后，都要重做。桌上只留方块，放在左前方，[红线以内全部清空](docs/far_cal_layout.jpg)。它先把张开的手伸到 16 个地方让头顶相机拍，再在 8 处轻点桌面，最后把方块放到 21 处。舵机热了，手臂会折起来等几分钟，然后**自己接着动**，手不要伸进去。最后一行以 `passed` 开头就是过了。

   ```bash
   uv run python tools/calibrate.py far   # 约 13 分钟，一运行就动
   ```

   加 `--hand` 只重做给相机看的那一步，约 2 分钟，桌面要清空；要先做过一次完整的远处标定。

### 9. 收工

```bash
uv run python -m gso101.service rest      # 折叠
uv run python -m gso101.service release   # 舵机断力
uv run python -m gso101.service stop
```

## 测出你自己的成功率

我们的题目是我们的；东西能放在哪，取决于你的相机和机械臂，所以**请画你自己的**。在这个文件夹里对编程 agent 说“给我的桌面画测试题”，它要做什么都写在 [.agents/skills/test-layouts/SKILL.md](.agents/skills/test-layouts/SKILL.md) 里。也可以自己来：

```bash
uv run python tools/trials.py plan --task cube_plate --n 10   # 没有机械臂就加 --sim --far 420
git add results && git commit -m "trial plan: cube_plate"     # 第一题开跑前就提交
```

出题前先把你自己的改动提交掉，例如第 4 步的尺寸：计划里写明它是给哪个版本的，还有没提交的改动时，它拒绝出题。

<img src="docs/trial_layouts.jpg" width="520" alt="机械臂周围的彩色半环上，铺开十个带编号的盒子轮廓">

手臂够得到、相机看得全的桌面，有几题就切成几块同样大的，每块里随机取一个位置，不管程序在那里做不做得到。这是设了远处范围（`far_mm`，或加 `--far`）时的做法。没设的话，题目只在近处，规划不出来的也不收；公布成绩时请写明这一点。服务开着，每一题依次：

```bash
uv run python tools/trials.py next results/<文件夹>        # 一张图，标出东西该放哪
uv run python tools/trials.py go results/<文件夹>          # 先核对摆放，再让机械臂动
uv run python tools/trials.py judge results/<文件夹> yes   # 或 no，可加 --note "发生了什么"
```

最后用 `tools/trials.py report` 写出表格。规矩由工具来守：由固定规则做决定，不用神经网络；代码和计划里写的版本不一致就不运行；按顺序做，不能重做，也不能跳过。`trials.py sim` 在仿真里跑同样的题，仿真的相机挂得和你的一样。

## 它怎么做到的

**1. 看。** 从上方拍一张照片。凡是不像绿色桌垫的地方切成一块一块；按已知物体的真实尺寸画出轮廓，套得上的才算。由此得到位置和朝向，单位是毫米：

![从照片到坐标](docs/photo_steps.zh-CN.jpg)

**2. 决定。** 由固定规则选下一步。白条在左槽，就换到右槽；扁环还没套上，就先套它。照片看不清，就不动。

**3. 规划。** 算出各关节的角度，把整条路线检查一遍，再开始动。竖直的手够不到的东西，先拖近或搬近。

**4. 动。** 便宜的舵机会下垂，也会发涩。程序提前把重量和摩擦吃掉的那部分加上去，并且一口气走完，因为关节一停就会卡住。

**5. 摸。** 没有力传感器。关节落后目标多少，就能看出手有没有碰到东西。拔出白条时，手能感觉到槽在哪；照片偏了几毫米时，就听手的。

**6. 核对和补救。** 每做完一步，都再看一眼、再摸一下，才算做成。手指在环的上方空合一下，确认环真的落下去了。没套上的环挪几毫米再试；倒了的扶起来。实在不行，手臂折好，停下来请人。

## 代码是怎么改出来的

方法是翁家翌的启发式学习（[Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/)、[Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/)）：agent 根据反馈改代码，而不是训练权重。

**两个数字**

- **冻结版本第一批真机题的成功率（零样本）：9/10。** 任务二，版本 v1.1。这份代码在冻结之前，已经在真机上反复改过一周，不是一个从没见过真机的程序。
- **按真机反馈改了 12 轮**，从 2026-12-30 冻结 v1 算起（[每一轮是什么](docs/results.zh-CN.md#按真机反馈改的几轮)）。

**其中几步**

| 哪里做坏了 | 改了什么 | 改后 |
|---|---|---|
| **真机，任务一。** 放方块时手停住、打滑，抬起时横扫了 10 mm | 改成一口气走完，提前补上摩擦和重量吃掉的部分 | 41 秒变 28 秒，偏差 4 mm |
| **真机，任务二。** 肘关节比仿真里涩。把这一点放进仿真，旧版在仿真里 49 次也只成 23 次 | 在盒子附近不动肘；插进去之前用腕部相机看一眼 | 仿真 416/416，之后真机连续往返 30 轮 |
| **真机，任务三。** 录像里看到，环卡住了手臂还在往下压，把自己的底座都顶起来了 | 不压。手指松开一点让环自己落，再空合一下确认 | 仿真里一次就套上的，从 76/98 变成 97/100 |
| **真机，手伸远。** 手来回抖 4–9 mm，然后以 830 mm/s 甩出去 | 伸直时关节涩得多。把这一点放进仿真，重写远处的动作 | 当晚再上真机：夹着方块时最快 188 mm/s，抖动大多不到 3 mm |
| **真机，手前倾伸远。** 手指连续 7 次从环边滑开，把环越推越远；仿真里从没出现过 | 仿真的手指原来是平板，换成真手指的圆头形状；手瞄准时越过东西的中心 | 一小时后在真机上做成。仿真里远处的环，20 次成 10 变成 20 次全成 |
| **真机，自动标定。** 仿真里差 0.4 mm，真机上差 3.5 mm | 多摆一些贴近桌面的姿势；从高处往下推算，小误差会被放大 | 2.1 和 2.2 mm |
| **仿真，任务二。** 横着放的盒子在拖动时翻倒，程序却说做成了 | 先把盒子转过来；拖过之后，手摸到白条才算数 | 横放的盒子 24/24，没有误报 |

**仿真原来不知道、后来才补进去的：** 关节有多涩，手臂伸直时尤其涩；手往下压时底座会翘；照片和手之间差几毫米；夹爪使劲 1.7 秒后只剩一小部分力；手指是圆头、带台阶的，不是平板；从上往下看，腕部相机的支架会挡住手指。它到现在还不知道的：我们整条手臂往一侧歪了一点，关节读数看不出来。

更长的记录在 [ITERATIONS.zh-CN.md](ITERATIONS.zh-CN.md)，放宽过哪些测试要求也写在里面。

**借鉴了什么，和原题哪里不同。** 我们按[翁家翌的真机挑战](https://x.com/Trinkle23897/status/2138391328027443515)的规则做，只有一点不同：原题要的是行走移动，我们是桌上的一条机械臂。用这种办法在真机上改进程序，之前已经有人做过，例如 [ENPIRE](https://arxiv.org/abs/2606.19980)。运动学和相机标定用的是教科书方法；拿机械臂自己的轮廓标定相机，之前也有人做过，例如 [EasyHeC++](https://arxiv.org/abs/2410.09293)。这里新的是：用这种办法在便宜的机械臂上写出三个操作任务，桌上的东西都不固定；怎么改出来的全程记录；以及一个给冻结版本随机出题记分的工具。仓库里还有一小块学出来的东西，默认关着：一个线性分类器，用我们自己的照片训练，判断扁环有没有在手指间翻倒。记分试验从不用它。代码由 Claude Code（Claude Opus 5.6 和 Sonnet 5.6）编写，任务三的一部分由 Google Antigravity 编写。人负责定目标、摆东西、判定，以及守在电源开关旁边。

## 已知问题

- **任务一、三还没有记分**，任务二记分的 10 题也都在近处。
- **远处，每个任务在真机上只做成过一两次**，中间还改过程序：任务一在 38 cm，任务二在 33 和 39 cm，任务三的三样东西都在 38–41 cm。任务二在 40–41 cm 处失败过三次，39 cm 以外还没做成过。这算不上成功率，要等记分。
- **手臂还有多余的动作。** 去远处拿东西之前，它会先向左转开拍一张照片；两次拖动之间，也会转开再转回来。正在去掉。
- **只在一条机械臂上跑过，就是我们这条。** 驱动、标定和任务都没有在别的 SO-101、别的相机或别的光线下试过。
- **刚放下的环，再夹时可能夹空**：手指松开时它会滑开几毫米。
- **用标定纸标定的话**，套对了的环常被读成“顺序错了”。机械臂自己标定就好得多：46 张照片读对 39 张，用标定纸的一张都读不对。
- **绿色和透明的东西它看不见**；墙、柱子、人这些障碍，它也不知道在哪。

## 出问题时

`uv run python tools/preflight.py --servos` 能查出大部分安装问题，并告诉你下一步。之后常见的有：

| 看到什么 | 怎么办 |
|---|---|
| 找不到东西，或说 unclear | 桌垫铺满，灯光均匀，白色东西上不要有反光。 |
| `the calibration file does not match what the servos store` | `rig.local.yaml` 里的路径指向了别的机械臂的文件，或之后又校准过。 |
| `joints outside their calibrated range` | 关节被手扳过了头，读数差一整圈：舵机电源关掉再开。 |
| 以前能用，现在抓空 | 相机、底座或桌垫动过了：先运行 `uv run python tools/self_calibrate.py --check`，再重新标定。 |
| 环从手指间弹出去，或抓取总偏向一边 | 先运行 `uv run python tools/check_wrist.py --save`，再运行 `run.py --task ring_stack --practice aim`。 |
| 仿真画不出图 | 装 OSMesa 并设 `MUJOCO_GL=osmesa`，或换有显卡的电脑。 |

所有提示和处理办法：[docs/troubleshooting.zh-CN.md](docs/troubleshooting.zh-CN.md)。哪些设置来自我们的装置、哪些你必须自己量：[docs/settings.zh-CN.md](docs/settings.zh-CN.md)。

## 附加功能：Gemini 和任意一句话

两样都不在上面的结果里。都要在 `.env` 里写上 [Gemini 密钥](https://aistudio.google.com/apikey)（从 `.env.example` 复制），照片会发给 Google。免费额度每天 20 次。

```bash
uv run python run.py --brain gemini   # 由 Gemini 做决定，动作还是同一套
uv run python run.py --task anything --brain gemini --say "把胶棒放进盘子"
```

第二条只能在真机上用，能拿小物件：不超过 5 cm 宽、6 cm 高、100 g，不能是绿色或透明的。仿真 200 次成 190 次，真机上还没测过。Gemini 可能看错照片，这时程序会停下来请人。

## 目录

| 路径 | 内容 |
|---|---|
| `run.py` | 运行任务 |
| `gso101/` | 主程序：识别、动作、三个任务、标定、托着机械臂的后台服务 |
| `sim/` | 仿真 |
| `tools/` | 标定、检查、记分试验 |
| `config/` | 公共设置、各任务的设置，以及你的环境（`rig.local.yaml`） |
| `tests/` | 离线测试：`uv run pytest -n 2`（每个进程要几 GB 内存） |
| `results/` | 所有题目和记分试验，没跑过的题目也在 |
| `docs/` | 图片、可打印的零件，以及上面链接到的长文档 |
| `AGENTS.md` | 给编程 agent 的规矩和步骤 |
| `runs/` | 你自己每次运行的照片、录像和日志（不提交） |

## 许可证

Apache License 2.0，Copyright 2026 XuyangZz，见 [LICENSE](LICENSE)。`sim/assets/` 里的机械臂模型来自 TheRobotStudio 和 Ekumen，同样是 Apache-2.0，见 [NOTICE](NOTICE)。
