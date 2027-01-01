# heuristic-learning-swap-stack-so101

用**启发式学习**让 SO-101 机械臂完成换槽、套环和抓放：编程 agent 写代码，再根据反馈一轮轮改。

用一句话指挥 SO-101 机械臂。**Gemini Robotics-ER 看图做决定，本地代码负责测量、运动和安全。** 不需要训练数据，也不训练策略。

[English](README.md)

![抓放任务在仿真里的演练](docs/rehearsal.jpg)

## 能做什么

| 任务 | 做什么 | 相机 | 作者真机上的结果（2026 年 12 月） |
|---|---|---|---|
| 一 · `cube_plate` | 把方块放进白盘子 | 头顶 | 能做成，包括由 Gemini 做决定时；没有专门统计成功率 |
| 二 · `slot_swap` | 把白条从一个槽拔出来，插进另一个槽 | 头顶 + 腕部 | 无人看管连续往返 30 轮，全部成功 |
| 三 · `ring_stack` | 汉诺塔：把两个环依次套到柱子上 | 头顶 + 腕部 | 无人看管 36 轮成 31 轮；后来改过之后 12 轮成 11 轮 |
| `anything` | “把胶棒放进盘子”：任意小物件，任意一句话 | 头顶 + 腕部 | 仿真 200 次成 190 次；还没在真机上正式测过 |

这些数字来自作者的机械臂、相机、桌子和灯光。你的环境不一样：机械臂、相机和物体都要先标定或测量。过程和视频：
[任务一](https://xuyangzz.github.io/projects/so101-cube-plate.html) ·
[任务二](https://xuyangzz.github.io/projects/so101-slot-swap.html) ·
[任务三](https://xuyangzz.github.io/projects/so101-ring-stack.html)。

## 现状与已知缺口

上表的数字来自整理发布之前的作者代码。发布版在两个晚上上过真机（2026 年 12 月 29 日、30 日，作者的桌面）：

| 任务 | 发布版的结果 |
|---|---|
| 1 · `cube_plate` | 相机被挪动过，重新标定后用 Gemini 成功 1 次 |
| 2 · `slot_swap` | v1.1 版**随机摆放记分 10 题成 9 题**（`results/20261230_223903_slot_swap`），都在近处：盒子离转轴 18–21 cm。没成的一题是被我们自己的辅助网页打断的。在那之前换槽 4 次全成功 |
| 3 · `ring_stack` | 第二晚，做了 `check_wrist.py` 和 `--practice aim` 之后，两个环都一次套上（一轮）。故意瞄偏 6 mm 时，高环被柱子撬歪约 15 度，放下摆平，重夹夹空一次，之后套上 |
| `anything` | 没跑 |

只有任务二的 10 题算成功率，其余每项只有几次，见[记分试验](#记分试验)。

**那之后代码又改了，这一版还没上过真机。** 任务二、三现在直接过去、直接收回，不再转到一边拍第二张照片；任务二夹之前先用腕部相机看一眼。仿真结果：任务二 120 次全成（其中 80 次故意让照片和手差 5 mm 左右），任务三 32 次全成。查到了什么、改了什么，见 [ITERATIONS.zh-CN.md](ITERATIONS.zh-CN.md)。

已知缺口：

- **环顶在柱顶、左右找洞的动作，在真机上一次也没触发过**，只在仿真里验证过。
- **刚放下的环重新夹可能夹空**：松手时它会滑开几毫米，程序仍按放下的位置去夹。
- **照片和机械臂可能差几毫米**（第一晚桌子一侧差 6 mm），足以让抓取失败。`tools/check_wrist.py` 会显示，`--practice aim` 能修正整张画面的平移和转角。任务二夹之前还会用腕部相机看一眼，所以腕部相机要标定；没有标定或被碰歪时，它会往两边各挪一点再试。
- **`aim` 以前反而会帮倒忙。** 手指松开时环会滑一点，它当成照片左右被拉长，把画面压缩了。在作者的机械臂上，任务二的盒子因此偏了 4 到 6 mm，远处的方块偏了 14 mm。现在不再这样修：用同一次测量重算，照片和手在 6 处平均差 2.7 mm，最大 4.9（压缩时是 7.2 和 13.8）。改后还没在真机上重跑。
- **头顶照片里的高物体。** 标定纸平铺时定不出镜头中心，那次偏了 31 像素，套对的叠环会被读成“顺序错了”（两晚都是）。我们手上有 46 张这样的照片：用标定纸的标定一张都读不对，用机械臂自己的标定（`tools/self_calibrate.py`）读对 39 张。
- 任务二经常提示腕部相机看不清盒子（4 次换槽出现 3 次，后来 10 次里 3 次），这时它按手拔出白条时感觉到的槽位来放，每次都放进去了。
- Gemini 可能看错照片（有一次把套着扁环的台柱当成空的），这时程序会请人处理。
- 舵机和相机驱动是为发布重写的，只在作者的机械臂上跑过。
- **够到约 28 cm 以外**（手向前倾，见[下文](#伸得更远可选)）默认关闭。真机上只试过把手伸到 43 cm，和一次没做完的远处标定；远处的任务（抓放、把盒子、柱子和环搬近）都只在仿真里跑过。盒子转任意角度也是如此。
- **`tools/self_calibrate.py` 是新的。** 它给作者的机械臂标定过三次（2026-12-31），后两次用的是现在这套步骤，和人工标定一样准，数字见[第 5、6 步合成一步](#第-56-步合成一步机械臂自己标定)。真机上还没试过：别的机械臂、别的相机、别的光线，以及相机被撞歪后重新找到它。

## 交给你的 agent 带你做

用编程 agent（Claude Code、Codex、Cursor 等）打开这个文件夹，对它说：

> 读 AGENTS.md，告诉我这套环境现在到哪一步了，然后一步步带我做。

它先只读检查已经配好了什么（不动机械臂），告诉你还缺什么、哪些地方已知做得不好、哪些步骤要你动手、哪些它来跑；没有你点头，它不会给机械臂上电或让它动。这些规矩写在 [AGENTS.md](AGENTS.md) 里。

## 原理

- Gemini 拿到一张头顶照片、指令和固定的 JSON 格式，说出把什么移到哪里：换一次槽问 2 次，套一次环问 3 次，任意一句话问 2 到 4 次。免费额度每天 20 次。
- 所有和毫米有关的事都在本地做：找物体、标定、逆运动学、补偿舵机下垂和摩擦的运动，以及每一步前后的检查。
- `--brain local` 用同一套动作，但由固定规则做决定：不联网，不要密钥。先从它开始。

## 先在仿真里试（不用机械臂，不用密钥）

需要 [uv](https://docs.astral.sh/uv/)。Linux 上仿真用 EGL 渲染；没有显卡就设 `MUJOCO_GL=osmesa`（要先装 OSMesa）。macOS 上也能跑仿真（有一个识别测试结果不同）；真机需要 Linux。

```bash
git clone https://github.com/XuyangZz/heuristic-learning-swap-stack-so101.git
cd heuristic-learning-swap-stack-so101
uv sync
uv run python -m sim.watch          # 然后打开 http://localhost:8765
```

`sim.watch` 还可以加 `--task slot_swap`、`--task ring_stack`、`--calibrate`。在远程机器上跑时转发端口：`ssh -L 8765:localhost:8765 用户@主机`。

随机摆放下的成功率（每个进程要几 GB 内存）：

```bash
uv run python -m sim.swap --runs 8 --workers 4
```

```bash
uv run python -m sim.stack --runs 8 --workers 4
```

```bash
uv run python -m sim.things 24 --jobs 4
```

东西放在手臂够得到的任何地方、盒子转任意角度，手向外前倾去取（见[伸得更远](#伸得更远可选)）；想看画面用 `sim.watch --task slot_swap --far`：

```bash
uv run python -m sim.anywhere slot_swap --runs 8 --workers 4
```

```bash
uv run python -m sim.anywhere ring_stack --runs 8 --workers 4
```

**真机流程的空跑**：背后换成仿真机械臂，经过的是和真机一样的常驻服务。给自己的机械臂上电之前值得走一遍。

```bash
uv run python -m gso101.service run --sim          # 终端一
```

```bash
uv run python tools/calibrate.py arm               # 终端二：机械臂校准，要几分钟
```

```bash
uv run python run.py --brain local --yes           # 抓放
```

```bash
uv run python -m gso101.service stop
```

有 [Gemini API 密钥](https://aistudio.google.com/apikey) 的话，可以看看 Gemini 读作者桌面照片读得准不准（10 次调用；免费档每分钟只能调几次，脚本会停一停再继续；照片会发给 Google）：

```bash
cp .env.example .env    # 然后把密钥填进 .env
```

```bash
uv run python tools/try_gemini.py
```

默认模型是 `gemini-robotics-er-2-preview`，想换别的就在 `.env` 里设 `GEMINI_MODEL`。

## 在自己的机械臂上运行

### 需要什么

| | |
|---|---|
| **机械臂** | SO-101 从臂（6 个 STS3215 舵机），装好，用 LeRobot 设好舵机编号并做过校准。不需要主臂。只有要[伸得更远](#伸得更远可选)时才必须把底座夹紧。 |
| **头顶相机** | USB 网络摄像头，能出 1280×720 MJPG 30 fps；离桌面约 55 cm、在底座前方约 30 cm，几乎垂直向下（倾斜 15° 以内）。高度和位置决定东西能放在哪，[见下文](#哪些条件决定东西能放在哪)。 |
| **腕部相机** | 同样的摄像头固定在夹爪上，朝着指尖（SO-ARM100 项目有可打印的支架）。任务二、三和 `anything` 需要它。 |
| **绿色桌垫** | 整个工作区下面铺一块纯色、不反光的**绿色**桌垫。找物体靠它。 |
| **标定纸** | [docs/calibration_board_A4.pdf](docs/calibration_board_A4.pdf)：A4、横向、按 100% 打印（选“实际大小”，不要选“适合页面”）。用尺子量一下：上面的校验线应当是 100 mm，黑白格区域应当是 270 × 189 mm。让机械臂[自己标定](#第-56-步合成一步机械臂自己标定)头顶相机的话，只跑任务一就不用打印；任务二、三的腕部相机仍要用它标一次（第 7 步）。 |
| **物体** | 任务一：边长约 3 cm 的方块（绿色以外的任何颜色）和直径约 14 cm 的白色纸盘。任务二、三：白色 3D 打印件，见下。 |
| **电脑** | Linux，有接机械臂和两个相机的 USB 口。另需 `ffmpeg`（每次运行都会录像）、`v4l-utils` 和 `psmisc`（用于检查）。 |
| **电源开关** | 伸手可及、能**立刻**切断机械臂电源的东西。 |

任务二、三的零件尺寸（单位 mm）。[docs/parts](docs/parts) 里是按这些尺寸生成的 STL（改了任务文件后用 `python tools/make_parts.py` 重新生成），不是作者原来的打印文件。

| 零件 | 尺寸 |
|---|---|
| 槽盒 | 50 × 40 × 30，两个 40 × 10、深 19.5 的槽，中间隔 10 mm |
| 白条 | 38 × 8 × 30 |
| 柱子 | 底座下口直径 39.5、上口 31、高 15；柱身直径 9，高出底座 40 |
| 扁环 | 直径 35.5，孔 10，高 12 |
| 高环 | 直径 27，孔 10，高 37 |

按 100% 打印。两个环都要能在柱子上自由滑动：很多打印机打出来的孔会偏小一点。

### 哪些条件决定东西能放在哪

东西能放的地方，是三块区域的重叠：手臂够得到的、头顶相机能**完整**看到的、桌面空着的。这三块都取决于机械臂和相机怎么装，所以你的范围会和作者的不同。相机标定好以后（第 5 步，或让机械臂自己标定），下面这条命令会把范围画在你自己的桌面照片上，并说明被什么限制住了（机械臂不动）：

```bash
uv run python tools/range.py
```

![作者桌面上东西能放的地方](docs/range.jpg)

这是作者的桌面，距离从底座转轴算。绿色：手竖直就够得到（25 cm）。橙色：手要向外前倾才够得到（41 cm，见[伸得更远](#伸得更远可选)）。红色：手臂够得到，但不能放东西。最下面那条红色是相机造成的：照片正好到底座转轴为止，放在 90° 的盒子会被切掉一半。这样算下来，手臂够得到的地方有 78% 能用。

| | 作者的情况 | 决定什么 | 你的不一样时 |
|---|---|---|---|
| **相机高度**（离桌面） | 56 cm | 照片里有多大一块桌面 | 见下面的对照表 |
| **相机位置** | 底座转轴前方 30 cm，对准机械臂正中 | 看到的是哪一块桌面 | 离机械臂近一些，两侧看得更全；远一些，前方看得更远 |
| **相机朝向** | 垂直向下，机械臂在照片下方 | 照片边缘处大小和位置准不准 | 倾斜不要超过 15°；机械臂在照片另一边时改 `turn_deg` |
| **镜头和分辨率** | 84° × 54°，1280 × 720 | 和高度一起决定看到多大 | 视角更窄的镜头要挂得更高 |
| **底座有没有夹紧** | 只在伸远时夹紧 | 手能不能前倾：不夹 25 cm，夹紧 41 cm | 没夹紧就不要设 `workspace.far_mm` |
| **底座关节能转多少** | 左右各 109° | 两侧能到多偏 | 从你的 LeRobot 标定文件里读 |
| **腕部相机的线** | 转到 ±90° 都够长 | 手腕能不能两边转、手能不能前倾 | `slot_swap.yaml` 里的 `wrist_checked`，以及[伸得更远](#伸得更远可选) |
| **折叠时的姿势** | 夹爪朝正前方 | 折叠着的夹爪正前方不能放东西（约 10 cm 宽、到 21 cm 远），手臂抬起时会撞到 | `rig.local.yaml` 里的 `arm.rest_deg`、`arm_shadow_mm` |
| **绿色桌垫** | 铺满照片 | 靠“不是绿色”来找东西 | 要铺满你想用的整块地方 |
| **机械臂周围的空地** | 上图里的整个范围 | 手能扫到哪里；它从桌面上方 5–8 cm 处经过 | 程序不知道墙、柱子或第二条机械臂在哪，别把东西放到需要手臂去那边的地方 |
| **灯光** | 室内灯，有的地方偏暗 | 白色零件看起来是不是白的：光线暗时盒子发粉，一开始认不出来 | 整个区域都要照匀 |
| **物体尺寸** | 见[需要什么](#需要什么) | 手指放多低；大的东西更早被照片边缘切掉 | 量你自己的（第 4 步） |
| **标定** | 27 cm 以内；更远靠 `calibrate.py far` | 手能不能到照片说的位置 | 28 cm 以外必须先做 |

**相机挂多高。** 用作者的镜头，垂直向下，左右对准机械臂正中：

| 高度 | 最合适的位置（转轴前方） | 照片里的桌面 | 每像素 | 手臂够得到的地方能看到多少：竖直 / 前倾 |
|---|---|---|---|---|
| 45 cm | 20 cm | 79 × 45 cm | 0.64 mm | 88% / 77% |
| 50 cm | 20 cm | 88 × 49 cm | 0.71 mm | 94% / 93% |
| 56 cm | 22 cm | 98 × 55 cm | 0.79 mm | 100% / 100% |
| 65 cm | 26 cm | 114 × 64 cm | 0.92 mm | 100% / 100% |
| 80 cm | 26 cm | 140 × 79 cm | 1.13 mm | 100% / 100% |

要看全整个半圆，作者的相机往外偏了 8 cm，但没有改；程序看得到多少就用多少。被照片边缘切掉一部分的东西，程序不会去碰，并会说明原因。只在每像素 0.8 mm 下试过，挂得高很多时精度会下降。挪动相机后要从第 5 步重新标定。

### 1. 安装

```bash
sudo apt install ffmpeg v4l-utils psmisc
```

```bash
git clone https://github.com/XuyangZz/heuristic-learning-swap-stack-so101.git && cd heuristic-learning-swap-stack-so101 && uv sync
```

离线测试全部跑在仿真里（可选）。每个进程会涨到 3–4 GB，机器小就把 `-n` 调低，或者一次只跑一个文件：

```bash
uv run pytest -n 5
```

### 2. 用 LeRobot 设置机械臂

按 [LeRobot 的 SO-101 指南](https://huggingface.co/docs/lerobot/so101) 做（LeRobot 装在它自己的环境里）：

```bash
lerobot-find-port
```

```bash
lerobot-setup-motors --robot.type=so101_follower --robot.port=/dev/ttyACM0
```

```bash
lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=my_follower
```

校准时，除 `wrist_roll` 外的每个关节都要转到**两端**：本程序把行程的中点当作零位。命令结束时会打印校准文件存在哪里（在 LeRobot 0.6.1 上试过），第 3 步要填这个路径。

本程序不导入 LeRobot。给机械臂上力之前，它会检查舵机里的值和这个文件完全一致、参数和 LeRobot 的默认设置一致，否则拒绝运行；用 LeRobot 连接一次就能恢复这些设置。

### 3. 描述你的环境

```bash
cp config/rig.example.yaml config/rig.local.yaml
```

然后填写 `config/rig.local.yaml`（git 会忽略它）：

```bash
ls -l /dev/serial/by-id/                   # 从臂的端口
```

```bash
ls -l /dev/v4l/by-id/ /dev/v4l/by-path/    # 两个相机（取以 -video-index0 结尾的链接）
```

- 两个同型号摄像头的 `by-id` 名字常常一样：这时用 `by-path`，并且每个相机固定插在同一个 USB 口上。
- `cameras.top.rough`：头顶相机装在哪里，用卷尺量。`above_mm` 依次是：向前（到底座前沿的距离**加 65**）、偏左（相对底座中线）、离桌面的高度。`turn_deg`：照片里机械臂在下方填 0，在左边填 90，在右边填 -90。**高度要量到约 1 cm 以内**：标定用它推出焦距。（只有用标定纸的第 5 步要这些数；让机械臂自己标定就不用量。）

机械臂折叠在休息位（断电时自己也能保持这个姿势），打开电源，运行只读检查。如果你的臂和作者的休息姿势不一样，它会提示你改 `arm.rest_deg`：

```bash
uv run python tools/preflight.py --servos
```

它最后会说下一步还缺什么；加 `--task ring_stack`（或别的任务名）可以按那个任务问。

### 4. 量你自己的物体

打开 `config/tasks/cube_plate.yaml`（任务二、三还要改 `slot_swap.yaml`、`ring_stack.yaml`），填**你的**尺寸，然后设 `measured: true`。在那之前真机拒绝运行该任务。任务三要量哪 11 个尺寸见 [docs/ring_sizes.svg](docs/ring_sizes.svg)。

### 第 5、6 步有两种做法，选一种

两种都是让程序知道：头顶相机在哪、镜头怎样、关节差几度、桌面多高。

| | [机械臂自己标定](#第-56-步合成一步机械臂自己标定) | [人工标定](#5-标定头顶相机) |
|---|---|---|
| 要准备 | 清空的桌面 | 打印的标定纸、尺子、方块、清空的桌面 |
| 你要做 | 同意它动，守着电源开关 | 把纸摆三个位置，量一个距离，放好方块，守着电源开关 |
| 相机被碰过以后 | 再运行同一条命令，约 3 分钟 | 重做第 5、6 步 |
| 在作者的机械臂上手指差多少（方块放下 19 处） | 两次分别是：平均 2.1 和 2.2 mm，最大 4.7 和 4.4 | 平均 2.5 mm，最大 6.4 |

做完任何一种，任务二、三还要做第 7 步（腕部相机，这一步要用那张纸）；想[伸得更远](#伸得更远可选)，过了约 28 cm 就还要做 `calibrate.py far`。

### 第 5、6 步合成一步：机械臂自己标定

机械臂拿自己当标定板：不用标定纸，不用方块，不用卷尺。

**它做什么：** 机械臂在桌面上方摆十二个姿势，头顶相机各拍一张。程序把手臂三维模型的轮廓和照片里的手臂对齐，由此算出相机在哪、镜头参数、关节差几度。然后合上夹爪，在没有东西的地方轻碰桌面六下，量出桌面高度。最后张开手，在离桌面一指高的地方摆十四个左右的姿势，不碰桌面：抓东西就在这个高度，最后几毫米靠这些照片。

**摆桌面：** 绿色桌垫铺满。把手臂前面清空：底座周围 35 cm 内不能有高过 4 cm 的东西，折叠着的夹爪正前方什么都别放；手只在没有东西的地方往下伸，所以桌上越空越准。画面里不要有手和袖子。机械臂本身不能是绿色的。手腕会向两边各转到 95 度，看一下腕部相机的线够不够长。

站到电源开关旁边，然后运行：

```bash
uv run python -m gso101.service run --real --motion     # 终端一，一直开着
```

```bash
uv run python tools/self_calibrate.py                   # 终端二，约 5 分钟
```

**怎样算过：** 最后出现 `passed, saved into the calibration file`，并且 `runs/<时间>_self_calibration/outline.jpg` 里的红线贴着手臂的边。它信不过自己的结果时会说明原因，什么都不保存。接着做第 7 步；只跑任务一就直接到第 8 步。

**以后相机或底座被碰过**，再运行同一条命令。关节没变，所以它只重新找相机（约 3 分钟，不碰桌面），腕部相机的标定继续有效。要不要重标，可以先问它，机械臂不会动（标定纸做的标定，在折叠着的手臂那个高度上本来就不准，所以对它只能发现 3 cm 以上的移动）：

```bash
uv run python tools/self_calibrate.py --check
```

修过机械臂、换了桌子，加 `--all`；重新做过 `lerobot-calibrate` 的话，它自己会发现。开了[伸得更远](#伸得更远可选)的话，每次自己标定之后都要重做那里的 `calibrate.py far`：远处的修正是照旧画面量的。

| 目前验证过的 | 手指差多少 |
|---|---|
| 仿真，36 套随机的相机、镜头和关节误差 | 平均 0.4 mm，最差的位置 1.1 |
| 同上，相机又被撞歪之后 | 平均 0.4 mm，最差的位置 1.5；`--check` 36 次撞歪发现了 36 次 |
| **作者的机械臂**（2026-12-31），和 19 处真实放下方块的位置比（离转轴 19–41 cm） | 两次：平均 2.1 和 2.2 mm，最差的位置 4.7 和 4.4（标定纸加方块是 2.5 和 6.4）。两次结果之间最多差 0.8 mm |
| 用真机跑别的任务时拍的 10 张照片，和手臂 8 次放下方块的位置比 | 平均 2.4 到 2.8 mm，最差的位置 4.4（标定纸加方块是 2.7 和 6.0） |
| 另一天真机录像里的 14 张画面，和 6 处真实放下方块的位置比（离转轴 20–41 cm） | 平均 2.8 mm，最差的位置 4.6（标定纸加方块是 2.4 和 3.9） |

第一次上真机时只有空中的姿势：平均 3.5 mm，最差 6.1。那些照片要往下推算 10 cm 才到桌面，真的手臂和模型对不上的地方，一路被放大。

仿真里把相机撞歪 4 到 6 cm，让机械臂自己重新找到它，三个任务照常完成：24 次成 24 次、48 次成 47 次（有一次看不清哪个槽是空的，停下来问人）、24 次成 24 次。伸得越远越不准：离转轴 41 cm 处，仿真里差 2 到 6 mm。没有机械臂也能试：`uv run python -m sim.self_cal 4`。

### 5. 标定头顶相机

**为什么：** 相机只看得到像素，机械臂只懂毫米。标定纸上每格正好 27 mm，拍三张之后，程序就知道画面里每一点在桌面上的哪里。只要相机、底座、桌垫不动，这一步做一次就够了。

机械臂保持折叠，这两步舵机不出力。之前开的服务如果还在运行，先按第 9 步停掉。

1. 把方块、盘子等东西都从桌上拿走。用尺子量打印出来的标定纸：右下角那条线应当正好 100 mm，黑白格区域应当是 270 × 189 mm。
2. 在接相机的电脑上启动网页引导，然后打开 http://localhost:8766（想先看一遍，网页里有演示按钮）：

   ```bash
   uv run python tools/guide.py
   ```

   网页只在这台电脑上能打开。要在别的电脑上看，先转发端口：`ssh -L 8766:localhost:8766 用户@主机`。
3. **第一张：** 纸平放在夹爪正前方，离指尖 1–2 cm，**有字的一边朝向机械臂**。网页提示放好了（in place）以后，量这条边到底座前沿的距离（我们量的是 100 mm），填进去，点 **Take photo**。
4. **第二、三张：** 按网页里的橙色框，把纸先挪到左边，再挪到右边。手拿开，听到提示音就是拍到了，网页自己往下走。
5. 最后一页，粗蓝线从底座中间穿过，就点 **Yes, finish**。
6. 把纸收走，别碰机械臂，接着运行（约半分钟）：

   ```bash
   uv run python tools/find_base.py
   ```

   它按机械臂的外形找出底座的准确位置，纸放歪了几度在这里改正。

**怎样算过：** 网页给出类似 `camera 557 mm above the desk, error 0.36 px` 的结果（这是我们的数；误差在 0.6 px 以内算好）；`find_base.py` 最后一行是 `saved into the calibration file`；`runs/<时间>_base/overlay.png` 里的红线和黄线压在机械臂的边上。

### 6. 校准机械臂（会动）

**为什么：** 舵机的零位和模型差几度，不校准就抓不准。机械臂先轻碰桌面，量出关节零位和桌面高度；再把方块放到几个位置，拍下实际落在哪里，修正相机和手臂之间剩下的偏差。

**摆桌面：** 只留方块，盘子、标定纸和别的东西全部拿走。方块放在机械臂**左前方**，和折叠着的指尖差不多远、偏左 12–15 cm。正前方那一片是它要碰桌面的地方，要空着：

![机械臂校准时方块放哪里](docs/arm_cal_layout.jpg)

站到电源开关旁边，然后运行：

```bash
uv run python -m gso101.service run --real --motion     # 终端一，一直开着
```

```bash
uv run python tools/calibrate.py arm                    # 终端二，约 4 分钟
```

**你会看到**

1. 夹爪合上，在桌面上轻点十几下，先近后远。
2. 夹起方块（第一次抓时爪子张得稍大），在 9 个位置依次放下，每次拍照看实际落点。
3. 回到折叠姿势。

**怎样算过：** 最后一行是 `passed, you can run the tasks`，也就是校正后平均误差不超过 3 mm、最大不超过 6 mm（我们这次是 1.6 和 3.2）。再用眼睛核对一遍：

```bash
uv run python tools/calibrate.py check                  # 存一张带坐标网格的照片
```

图里粗蓝线应当从底座中间穿过，折叠着的机械臂应当落在红框里（你的相机位置和作者不同的话，在 `config/rig.local.yaml` 里改 `arm_shadow_mm`）。

**正常现象，不用管：** 远处的点可能被跳过（`did not feel the table`）；手指夹着方块时，终端一会打印 `gripper: has held something for a while, its overload protection now limits the force (normal)`，这是舵机夹久了自己限力。

**中途停下怎么办：** 如果停在 `cannot see the cube after putting it down`，先改善灯光（见“出问题时”），**把方块挪回左前方**（它现在可能正在机械臂要碰桌面的地方），再运行一次 `calibrate.py arm`。

### 7. 标定腕部相机（任务二、三和 `anything`）

第 6 步的服务保持运行，把标定纸重新放到正前方：

```bash
uv run python tools/calibrate_wrist.py
```

整张纸要在头顶相机的画面里。机械臂会在纸上方忙几分钟，最多试 90 个姿态（有转、有倾斜，大约一半够得到）。镜头参数只从照片里算；再用关节读数算出相机在夹爪上的位置。顺带会量出两件关节读数看不出来的事：手臂往侧面歪了多少（作者的机械臂约 2 度），以及手臂自己的“毫米”有多长（作者的机械臂在底座附近偏长 3%：关节说走了 96 mm，实际走了 99 mm）。任务用的也是手臂的毫米，所以不用管它。

腕部相机算出来的纸的位置，和头顶相机看到的相差不到 5 mm 才会保存，否则会说明哪里不对。看 `runs/<时间>_wrist_camera/fingers.jpg`：橙色形状应当压在两根手指上。

**怎样算过：** 最后出现 `saved to config/wrist_camera.json`。作者的机械臂上，两台相机相差 0.4 mm（用 2026-12-31 拍的照片算出来的；现在这个版本的工具还没在真机上跑过）。

照片都留着。以后重新标定了手臂的关节，只要两台相机都没动过，运行 `tools/calibrate_wrist.py --again runs/<时间>_wrist_camera` 就能用这些照片重算，手臂不动。

不做这一步任务也能跑，只靠头顶相机和关节读数，可靠性会低一些。任务三的腕部相机还要多做一步，要用它的柱子和环（见第 8 步）。

### 8. 运行

**任务一：把方块放进盘子。** 第 6 步的服务要保持运行（停掉过的话，带 `--motion` 重新启动）。

1. 方块和盘子放在左前方或右前方：不要放在正前方 24 cm 以内（那里被夹爪挡住），也尽量别离底座超过 25 cm 左右（太远手臂够得不准，见[伸得更远](#伸得更远可选)）。方块不要放在盘子上。
2. 手离开桌面，先运行由固定规则做决定的版本：

   ```bash
   uv run python run.py --brain local
   ```

3. 每个动作之前它会问 `next: ... Go ahead? [y/N]`。看清楚它要做什么，再输入 `y`。任务一问两次：抓起、放下。
4. **怎样算过：** 最后出现类似 `local check: passed (cube is 4 mm from the centre of plate)` 的一行。每次运行的照片、视频和日志在 `runs/<时间>_cube_plate_<决策器>/`。

跑通之后换 Gemini 做决定：

```bash
uv run python run.py --brain gemini
```

**任务二：换槽。** 盒子可以放在 `tools/range.py` 画出的绿色区域里任何地方（见[上文](#哪些条件决定东西能放在哪)），转任意角度，只是不要放在折叠着的夹爪正前方。原地换不了时，手臂会先夹住白条，把盒子拖到换得了的地方，换完盒子就留在那里。头几次先放在不用拖的地方：[docs/slot_box_area.jpg](docs/slot_box_area.jpg) 的绿色区域，槽的长边对着底座。前半段连续成功 3 次，再做完整交换：

```bash
uv run python run.py --task slot_swap --practice pull --times 3
```

```bash
uv run python run.py --task slot_swap --practice shift --times 3
```

```bash
uv run python run.py --task slot_swap --times 3
```

```bash
uv run python run.py --task slot_swap --brain gemini --times 10
```

`config/tasks/slot_swap.yaml` 里是 `wrist_checked: false`：在你亲手确认手腕转到 -90° 时腕部相机线够长之前，真机只往一个方向转，这时有些角度的盒子夹不了。确认后把它改成 `true`，或者写在 `config/rig.local.yaml` 里：那样代码不变，记分试验需要这样。`--to left` 和 `--to right` 指从机械臂这边顺着槽看过去的左和右；盒子横着放时分不清左右，程序会要求改用 `--to other`（默认）。

**任务三：汉诺塔。** 柱子和两个环放在 [docs/ring_area.jpg](docs/ring_area.jpg) 的绿色区域（要放得更远，见[伸得更远](#伸得更远可选)），彼此隔开 5 cm 以上，环平放或立着，不能侧躺。先只看一眼，服务用只读方式（去掉 `--motion` 重启）：

```bash
uv run python run.py --task ring_stack --look
```

然后带 `--motion` 重启服务，趁柱子和两个环立在桌上，**标定腕部相机看桌面的位置**（手臂只在它们上方高处移动，约 1.5 分钟）：

```bash
uv run python tools/check_wrist.py --save
```

这一步不要跳过。作者的机械臂上不做它时，腕部相机偏 4 到 5 mm，环会被夹指挤飞。程序同时会打印腕部相机和头顶照片相差多少。

接着量整个桌面上照片和手差多少（约 3 分钟，会保存修正后的标定），确认手碰到桌面会退开，再练习：

```bash
uv run python run.py --task ring_stack --practice aim
```

```bash
uv run python run.py --task ring_stack --practice touch
```

```bash
uv run python run.py --task ring_stack --practice pick --times 3
```

```bash
uv run python run.py --task ring_stack --practice hover --times 3
```

```bash
uv run python run.py --task ring_stack
```

```bash
uv run python run.py --task ring_stack --brain gemini --times 5
```

**无人看管连续运行**（任务二、三），只在多次有人看着成功之后用。手臂能自己补救的会自己补救，连续失败会停下，舵机发热会歇一歇；在记录文件夹里放一个叫 `STOP` 的空文件，做完当前这一步就停：

```bash
uv run python run.py --task slot_swap --cycles 30
```

```bash
uv run python run.py --task ring_stack --cycles 30
```

**任意一句话**（只能在真机上，需要 Gemini）：

```bash
uv run python run.py --task anything --brain gemini --say "把胶棒放进盘子"
```

物体最窄处不超过 5 cm、高不超过 6 cm、100 g 以内；绿色的和透明的认不出来。“左”“右”是照片里的左右，也就是从机械臂那边看过去的左右。

### 伸得更远（可选）

手竖直朝下时，程序最远只用到离机械臂 25–28 cm，看是什么东西。机械臂本身能更远：作者这台让手向外前倾，指尖到过 43 cm。要让任务用上这段距离：

1. **把底座夹紧在桌上。** 伸直时手臂自重会把只是摆在桌上的底座翘起来。手现在也会在底座两侧干活：夹具和线不能超出底座中线两侧 9 cm，伸出来的部分要低于 5 cm。
2. **看一眼腕部相机的线。** 手前倾时手腕会转到约 -90°。断电后用手把手腕转到那里，线不能绷紧。
3. **设置距离**，在 `config/rig.local.yaml` 里加：

   ```yaml
   workspace:
     far_mm: 420
   wrist_checked: true
   ```
4. **标定远处。** 前面量的点都在 27 cm 以内，那里比例上的一点误差，到 40 cm 处就是一厘米。这一步放在最后做：先做完第 5–7 步，用到 `--practice aim` 的话也先做完。重新跑 `calibrate.py arm` 会清掉它的结果。

   桌上只留方块，和第 6 步一样放在左前方。红线以内手都会经过，要全部清空（`calibrate.py check` 会用橙色把这条线画在你自己的照片上，机械臂不动）：

   ![标定远处时要清空的范围](docs/far_cal_layout.jpg)

   第 6 步的服务保持运行，站到电源开关旁边，然后：

   ```bash
   uv run python tools/calibrate.py far                 # 约 9 分钟
   ```

   前倾的手先在 8 个位置轻点桌面，再把方块依次放到 21 个位置，每次拍照看实际落点。舵机热了（伸直时肩关节很吃力），它会自己折叠起来等几分钟。

   **怎样算过：** 最后一行以 `passed` 开头。要么照片和机械臂现在平均只差 3 mm 以内，要么本来就对得上（`nothing to correct`）。没过的话标定保持原样，最后一行会说明原因。

要知道的：

- 超过约 28 cm 时手会前倾，搬运途中保持相近的倾角，物体放下时仍是平的。两指尽量横着合拢；方块转了角度就贴着它的一个面去夹，手腕转不到那么多时横着夹，由指垫把它拧正；从指缝宽度看出还夹歪着，就张开再合一次。
- 只有任务一：远处夹的倾角和近处放的接不上（或反过来）时，带着倾角松手，方块落进盘子自己放平。被收起的臂挡住的东西，把臂挪到一侧再拍一张。
- 任务一直接在远处抓放。任务二、三先把太远的东西弄近，再照常做：盒子夹住里面的白条拖回来，柱子夹住杆拖回来，环抓起来放近；做完就留在近处。`anything` 仍只用近处范围。
- 盒子可以转任意角度。远处横着放的，指尖会先推它的一头，把它转过来；35 cm 以外的，手先夹住它两头搬近，因为一推它就会到够不着的地方。拖动时东西贴着桌面滑，每秒 3–4 cm：回来的路上不能有别的东西，桌垫要平。
- 标定远处的效果（9 台仿真机械臂，照片带有 3–4% 的左右拉伸，和 `aim` 当时在作者桌面上留下的一样）：33 cm 以外，照片和机械臂原来差 5–8 mm，标定后差 1–3 mm。任务一摆 45 次，方块落点离盘心从 8.5 mm 降到 4.5 mm，抓空从 8 次降到 0 次。另外 4 台没有这种误差，它没有改动。
- 手臂伸直以后关节涩得多，底座的转动关节最明显，所以远处的动法不一样：下放和抬起只转肩关节；转移时每个关节各走一条直线；每个关节要多大推力，边动边学。它不该抖、不该停住、更不该猛甩；要是出现了，请告诉我们（出错前各关节的数据在 `runs/fault_*.npy`）。
- **真机上的情况：** 第一次远处标定（2026-12-31）放了 21 处里的 7 处，方块上方会抖，猛甩了两次，然后中断。上面这些动作是在那之后写的，还没在真机上跑过；远处的任务也还没跑过。

仿真里的成功率，题目均匀铺满手臂够得到、相机看得全的整个范围（41 cm 以内、左右最多各 90°）。任务二、三的重量和摩擦随机，照片偏 2.5 mm。“更难”就是 `trials.py sim --harder`，更接近真机：三个任务的照片都偏、摩擦都随机，另外夹爪会疲劳、夹紧的底座会微微晃、关节更涩；任务二、三的腕部相机还装歪一点。

| | 成功 | 更难 |
|---|---|---|
| 任务一，方块任意朝向，盘子一样远 | 40/40 | 40/40 |
| 任务二，盒子转任意角度 | 80/80，其中 24 次横着放 | 40/40 |
| 任务三，柱子和两个环 | 40/40 | 35/40：多半是高环在搬近的路上掉了 |

没有一次是没做成却说做成了。这个版本之前不久任务二、三另有 176 次完全随机摆放，失败 1 次：盒子在最远的边缘。每搬近一样东西多花约 25 秒。

把仿真关节调到和作者手臂一样涩（`SimWorld(stiff=0.29)`），再让夹爪会疲劳、底座微晃：任务二 19/20，任务三 17/20（没成的三次里，有一次两个环都套上了，只是扁环歪着，仿真不算成功）。在这之前的动法各是 8/10。

### 9. 收工

```bash
uv run python -m gso101.service rest
```

```bash
uv run python -m gso101.service release
```

```bash
uv run python -m gso101.service stop
```

## 记分试验

要对外发布的成功率，不要靠手数。`tools/trials.py` 用记录下来的种子随机出题，写明是哪一个提交，每一次都记下来，失败的也在内。

<img src="docs/trial_layouts.jpg" width="520" alt="机械臂周围的彩色半环上，铺开十个带编号的盒子轮廓">

题目覆盖手臂能做的整个范围，不只挑容易的地方。打开“伸得更远”以后（见[伸得更远](#伸得更远可选)），把手臂够得到、头顶相机也看得全的整块桌面切成同样大的小块（上图的颜色），有几题就切几块，远近都有，从左排到右；每块里随机取一个位置，不管程序在那里做不做得到。任务一的方块还会转 -45° 到 45°，盘子也像方块一样铺开；任务二的盒子转 -90° 到 90°，大角度和小角度交替；任务三的两个环也像柱子一样铺开。没有打开“伸得更远”时，所有任务都在 25 cm 以内，左右两边各一半。

上图是作者的题。**请画你自己的**：东西能放在哪，取决于你的相机和机械臂。在这个文件夹里对编程 agent（Codex、Claude Code、Cursor 等）说“给我的桌面画测试题”，它要做什么都写在 [.agents/skills/test-layouts/SKILL.md](.agents/skills/test-layouts/SKILL.md) 里。也可以自己来：

```bash
uv run python tools/trials.py plan --task cube_plate --n 10    # 也可以是 slot_swap、ring_stack；没有机械臂就加 --sim --far 420
```

它写出题目，并把全部题画在一张你桌面的图上（`layouts.jpg`）。第一次试验之前先提交，把题目定下来：

```bash
git add results && git commit -m "trial plan: cube_plate"
```

```bash
uv run python tools/trials.py sim results/<文件夹> --jobs 4    # 同一批题目在仿真里跑，相机挂得和你的一样
```

加上 `--harder` 是更接近真机的仿真：重量和摩擦随机、照片偏 2.5 mm、夹爪会疲劳、底座微微晃、关节和作者真机记录的一样涩。结果单独记。

然后带 `--motion` 启动机械臂服务，每一题依次：

```bash
uv run python tools/trials.py next results/<文件夹>            # 生成一张图，标出东西该放哪
```

```bash
uv run python tools/trials.py go results/<文件夹>              # 先核对摆放，再让机械臂动
```

```bash
uv run python tools/trials.py judge results/<文件夹> yes       # 或 no，可加 --note "发生了什么"
```

最后 `report` 写出 `results/<文件夹>/report.md`。脚本强制这些规则：只用固定规则做决定（不用 Gemini，不用任何神经网络，学出来的翻倒环分类器关闭）；代码和计划里写的提交不一致就不运行；每一题都不带前面试验的记忆；按顺序做，不能重做或跳过。是否成功由现场的人按计划里写好的标准判定。录像不进 git，记录里留有指纹。代码是怎么改到现在的见 [ITERATIONS.zh-CN.md](ITERATIONS.zh-CN.md)。

## 哪些能照搬，哪些要重做

| 项目 | 位置 | 在你这里 |
|---|---|---|
| 串口、相机设备、校准文件、相机位置 | `config/rig.local.yaml` | **要填** |
| 物体尺寸 | `config/tasks/*.yaml` | **要量**，然后设 `measured: true` |
| 头顶相机镜头和位置 | `tools/guide.py`，或 `tools/self_calibrate.py` | **要标定**（拍 3 张），或让机械臂自己来 |
| 底座位置 | `tools/find_base.py` | 自动 |
| 折叠休息位（`arm.rest_deg`） | `config/rig.yaml` | 用 `tools/preflight.py` 检查；不合适就在 `rig.local.yaml` 里改 |
| 关节零位、桌面高度 | `tools/calibrate.py arm`，或 `tools/self_calibrate.py` | **要标定**（手臂会动） |
| 腕部相机镜头和位置 | `tools/calibrate_wrist.py` | **要标定**（手臂会动） |
| 腕部相机看桌面的位置（任务三，任务二也用） | `tools/check_wrist.py --save` | **要标定**（手臂会动） |
| 手臂在照片里挡住的区域（`arm_shadow_mm`、`aside_shadow_mm`） | `config/rig.yaml` | 用 `calibrate.py check` 核对；相机位置不同就改 |
| 关节摩擦和下垂（`motion.friction_deg`、`support_deg_per_nm`）、腕部相机重量 | `config/rig.yaml` | 先照用；动作发颤或落点偏了再重新量 |
| 夹爪换算、工作区、速度 | `config/rig.yaml` | 照用；`gripper.closed_pct` 应接近你的夹爪合拢时的读数 |
| 腕部相机顶底座的余量（`NOOK`）、抓取高度（`feel:`） | 代码和任务文件 | 相机支架不比作者的大就照用 |
| 翻倒环的分类器（`turned_classifier`） | `config/rig.yaml` | 保持关闭，除非你的环境和作者的很像 |

## 安全

- 手臂会自己动。电源开关放在手边，看着它。`python -m gso101.service hold` 只是让它停在原处，不能代替断电。
- 上力之前程序会检查端口、有没有别的程序占用、校准文件和舵机寄存器是否一致、舵机参数、温度，以及每个关节的读数是否在校准范围内。有一项不对就不写任何东西，直接停止。上力前还会把发下去的初始目标读回来核对。
- 手臂由常驻服务托着：任务程序崩了，手臂停在原位，不会掉下来。
- 相机、底座或桌垫被碰过，就重新标定（第 5、6 步，或 `tools/self_calibrate.py`）。`tools/calibrate.py check` 能看出画面还对不对得上，`tools/self_calibrate.py --check` 会直接告诉你。

## 出问题时

| 现象 | 处理 |
|---|---|
| `... is not set: copy config/rig.example.yaml ...` | 填写 `config/rig.local.yaml`（第 3 步）。 |
| `follower port ... not found`、`... camera ... not found` | 检查线和电源，对照 `ls /dev/serial/by-id/`、`ls /dev/v4l/by-id/ /dev/v4l/by-path/` 检查 `rig.local.yaml` 里的路径。 |
| `... is in use by process N` | 端口或相机被别的程序占着（LeRobot、之前开的网页引导或服务），先关掉。`python -m gso101.service stop` 停服务。 |
| `the calibration file does not match what the servos store` | 路径指向了别的臂的文件，或之后又校准过。指向正确的文件，或重新运行 `lerobot-calibrate`。 |
| `servo settings differ from LeRobot's` | 别的程序改过舵机参数。用 LeRobot 连接一次（比如运行 `lerobot-calibrate` 时直接回车沿用现有文件），再试。 |
| `could not connect to the servos` | 检查舵机电源和线。报错里会点名没应答的舵机；每个舵机都要设好编号（`lerobot-setup-motors`）。 |
| `joints outside their calibrated range` | 带电时用手把关节扳过头，读数会差一整圈：舵机电源关掉再开。还不行就重新运行 `lerobot-calibrate`。 |
| `the servos did not take the starting goal` | 丢包了，再试一次。总这样就检查串口线。 |
| `/dev/ttyACM*` 权限不足 | 把自己加进 `dialout` 组（相机加 `video` 组），重新登录。 |
| 相机设不了 1280×720 或 30 fps | `v4l2-ctl --list-formats-ext` 看支持什么；在 `rig.local.yaml` 里把 `cameras.<名字>.fps` 设成它支持的值，或换一个相机。 |
| 引导网页认不出标定纸 | 把纸压平、避开反光、整张都在画面里。橙色框偏得很远的话，检查 `above_mm` 和 `turn_deg`。 |
| 引导网页说纸不平，或停在“Stop here” | 纸卷了：压平，或在图案外面压住四角。三张照片都在 `runs/<时间>_camera/`。 |
| `find_base.py` 说模型和照片对不上或定不下来 | 机械臂要折叠、不被遮挡、看得清；重新核对填的到底座的距离。 |
| `calibrate.py arm` 最后显示 `error too large`（平均超过 3 mm 或最大超过 6 mm） | 桌上只留方块，核对 `cube_plate.yaml` 的尺寸，重做。 |
| 找不到物体或说 unclear | 用绿色桌垫，避免强反光和暗角；记分试验前 `tools/trials.py next` 会说哪些位置太暗。任务二如果分不出白条在哪个槽，关掉一盏灯让空槽里有阴影（或在白条顶上贴一小块蓝胶带）。 |
| 方块明明在画面里，却报 `nothing of the right size on the table`（或 `no blob of the right colour and size`） | 反光把方块顶面照白了。挪开、调暗或挡住灯，或把方块挪出亮斑。机械臂校准时要改灯光本身：方块会被放到左右两边。 |
| 以前能用，现在抓空（`after closing the finger gap is only 3 mm, cube was missed`） | 多半是相机、底座或桌垫动过了。运行 `tools/calibrate.py check`：蓝线不再穿过底座的话，把它挪回原处，或先停掉服务（第 9 步），重做第 5、6 步。也可以让机械臂自己重新找相机：`tools/self_calibrate.py`。 |
| `self_calibrate.py` 说 `the outline of the arm does not fit the pictures` | 看它的运行文件夹里的 `outline.jpg`。桌垫要是绿色的，整条手臂下面都要铺到；手臂不能是绿色的，也不能被东西挡住。改好再试，或者手动做第 5、6 步。 |
| `calibrate_wrist.py`：只有 N 张照片看到了纸 | 纸要放在正前方，手悬到上方时腕部相机看得见。 |
| `calibrate_wrist.py`：`not saved: ...` | 那一行会说哪里不对：纸没压平、中途有东西动过、头顶相机和机械臂（第 5、6 步）没标好，或者旁边有东西挡着，手没法倾斜和抬高。照片都留着。 |
| 抓取总偏向一边，或反复说 “the post is not in the ring” | 腕部相机看桌面的位置没标定过，或相机被碰歪、被线拽歪了：运行 `tools/check_wrist.py --save`（用任务三的柱子和环），或重新运行 `tools/calibrate_wrist.py`。 |
| 夹指一合环就飞出去，或报 `the fingers closed to 3 mm apart, did not catch` | 照片、手臂、腕部相机之间差了几毫米，而夹指两侧只有 8 mm 余量。先运行 `tools/check_wrist.py --save`，再运行 `run.py --task ring_stack --practice aim`。 |
| 环明明套对了，却说 `the rings on the post are in the wrong order` | 先用眼睛确认。套好的环是靠头顶照片认的，标定对高出桌面的东西可能解得不准。把标定纸压平，重做第 5、6 步，可能会好。 |
| `no Gemini key found` / 额度用完 | 把密钥写进 `.env`；免费额度每天 20 次。期间可以用 `--brain local`。 |
| 仿真建不出渲染上下文 | 设 `MUJOCO_GL=osmesa`（要装 OSMesa），或换有显卡的机器。 |

## 目录

| 位置 | 内容 |
|---|---|
| `AGENTS.md` | 编程 agent 带人配置和运行时要看的说明 |
| `run.py` | 运行任务的入口 |
| `config/` | 通用设置（`rig.yaml`）、你的环境（`rig.local.yaml`）、任务 |
| `gso101/brain.py` | Gemini 和规则版决策 |
| `gso101/skills.py`、`motion.py`、`kinematics.py`、`safety.py` | 抓放、执行器、路径检查 |
| `gso101/camera_cal.py`、`table.py`、`vision.py`、`arm_cal.py`、`far_cal.py`、`hand_eye.py`、`wrist*.py` | 标定和找东西 |
| `gso101/outline.py`、`self_cal.py` | 机械臂自己标定 |
| `gso101/swap*.py`、`slot*.py`、`drag.py` | 任务二 |
| `gso101/fetch.py`、`reach.py` | 把远处的东西弄近；东西能放在哪 |
| `gso101/rings.py`、`stack*.py`、`unstack.py`、`upright.py`、`cycles.py`、`seek.py`、`aim.py`、`checks.py` | 任务三 |
| `gso101/things.py`、`anything*.py` | 任意一句话 |
| `gso101/record.py` | 每次运行用了什么：提交号、配置、标定 |
| `gso101/real.py`、`service.py`、`film.py`、`hardware/` | 真机：检查、常驻服务、录像、舵机和相机驱动 |
| `tools/` | 标定和检查工具 |
| `sim/` | 仿真 |
| `tests/` | 离线测试，带几张作者桌面的照片 |
| `runs/` | 每次运行的照片、视频和日志（自动生成，不提交） |
| `results/` | 记分试验：题目、记录、报告（要提交） |

## 致谢与许可

代码：Apache License 2.0，版权所有 2026 XuyangZz（见 [LICENSE](LICENSE)）。`sim/assets/` 里的机械臂模型来自 TheRobotStudio 和 Ekumen，同样是 Apache-2.0，见 [NOTICE](NOTICE)。

做法是翁家翌提出的启发式学习（[Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/)、[Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/)）：由编码代理根据反馈改代码，不训练权重。让代理用这种方式在真机上改进机器人程序，在我们之前就有人做过，例如 [ENPIRE](https://arxiv.org/abs/2606.19980)。本仓库的贡献是：用这种方式在一台便宜、什么都不固定的 SO-101 上写出三个操作任务，附迭代记录，以及一套对冻结版本做随机出题记分的脚本。代码由 Claude Code（Claude Opus 5.6、Sonnet 5.6）编写，任务三有一部分由 Google Antigravity 完成。运行时可选用 Gemini Robotics-ER 做决定，记分试验不使用它。
