# 人工标定：第 5、6 步

[English](calibrate-by-hand.md) · 回到 [README](../README.zh-CN.md#5-和-6-标定头顶相机和机械臂)

机械臂自己标定在你那里不成功，或者你想对比一下，就用这个办法。要准备打印的标定纸、尺子和方块。只要相机、底座、桌垫不动，做一次就够。

## 开始之前

`config/rig.local.yaml` 里的 `cameras.top.rough` 写的是头顶相机装在哪，用卷尺量：

- `above_mm`：三个数依次是往前多远（离底座前沿的距离**再加 65**）、在底座中线左边多远、离桌面多高。**高度要量到 1 cm 左右**：平放的纸看不出镜头焦距，只能靠高度。
- `turn_deg`：机械臂在照片下方写 0，在左边写 90，在右边写 -90。

## 第 5 步：头顶相机

相机只看得到像素，机械臂只懂毫米。标定纸上每格正好 27 mm，拍三张之后，程序就知道照片里每一点在桌面上的哪里。

这一步机械臂保持折叠，不会动。电源要开着：`find_base.py` 要读关节角度。之前开的服务如果还在，先停掉（[第 9 步](../README.zh-CN.md#9-收工)）。

1. 把桌上的东西全部拿走。用尺子量打印出来的纸：右下角那条线应当正好 100 mm，黑白格区域应当是 270 × 189 mm。不对的话，选“实际大小”重新打印。
2. 在接相机的电脑上启动网页引导，再打开 http://localhost:8766（想先看一遍，网页里有演示按钮）：

   ```bash
   uv run python tools/guide.py
   ```

   网页只在这台电脑上能打开。要在别的电脑上看：`ssh -L 8766:localhost:8766 用户@主机`。
3. **第一张：** 纸平放在夹爪正前方，离指尖 1–2 cm，**有字的一边朝向机械臂**。网页说放好了（in place）以后，量这条边到底座前沿的距离（我们是 100 mm），填进去，点 **Take photo**。
4. **第二、三张：** 按网页里的橙色框，把纸挪到左边，再挪到右边。手拿开，听到提示音就是拍到了，网页自己往下走。
5. 最后一页，粗蓝线从底座中间穿过，就点 **Yes, finish**。
6. 把纸收走，别碰机械臂，再运行（约半分钟）：

   ```bash
   uv run python tools/find_base.py
   ```

   它按机械臂的外形找出底座的准确位置，纸放歪了几度就在这里改正。

**怎样算过：** 网页给出类似 `camera 557 mm above the desk, error 0.36 px` 的结果（这是我们的数，误差在 0.6 px 以内算好）；`find_base.py` 最后一行是 `saved into the calibration file`；`runs/<时间>_base/overlay.png` 里的红线和黄线压在机械臂的边上。

## 第 6 步：机械臂（会动）

舵机的零位和模型差几度，这样抓不准。机械臂先轻碰桌面，量出关节零位和桌面高度；再把方块放到几个地方，看它实际落在哪里。

**摆桌面。** 只留方块，盘子、标定纸和别的东西全部拿走。方块放在机械臂**左前方**，和折叠着的指尖差不多远、偏左 12–15 cm。正前方是它要碰桌面的地方，要空着：

![机械臂校准时方块放哪里](arm_cal_layout.jpg)

站到电源开关旁边，然后：

```bash
uv run python -m gso101.service run --real --motion   # 终端一，一直开着
uv run python tools/calibrate.py arm                  # 终端二，约 4 分钟
```

你会看到：

1. 夹爪合上，在桌面上轻点十几下，先近后远。
2. 夹起方块（第一次张得稍大），在 9 个地方依次放下，每次都拍照看它落在哪。
3. 回到折叠姿势。

**怎样算过：** 最后一行是 `passed, you can run the tasks`，也就是平均误差不超过 3 mm、最大不超过 6 mm（我们是 1.6 和 3.2）。

正常现象，不用管：远处的点可能被跳过（`did not feel the table`）；手指夹着方块时，终端一会显示 `gripper: has held something for a while, its overload protection now limits the force (normal)`。

**中途停下**，停在 `cannot see the cube after putting it down`：先改善灯光（见[出问题时](troubleshooting.zh-CN.md)），**把方块挪回左前方**（它现在可能正在机械臂要碰桌面的地方），再运行一次 `calibrate.py arm`。

## 用眼睛核对

```bash
uv run python tools/calibrate.py check   # 存一张带坐标网格的照片，机械臂不动
```

- 粗蓝线应当从底座中间穿过。
- 折叠着的机械臂应当落在红框里。你的相机位置和我们不同的话，在 `config/rig.local.yaml` 里改 `arm_shadow_mm`。
- 设了 `workspace.far_mm` 的话，图里的橙线是做 `calibrate.py far` 之前要清空的范围。

## 之后

任务二、三接着做[第 7 步](../README.zh-CN.md#7-标定腕部相机)，任务一直接到[第 8 步](../README.zh-CN.md#8-运行三个任务)。相机、底座或桌垫被碰过，两步都要重做，也可以让机械臂自己找相机：`tools/self_calibrate.py`。它的 `--check` 对用标定纸做的标定，只能发现 3 cm 以上的移动，因为这种标定在折叠着的手臂那个高度上本来就不准。
