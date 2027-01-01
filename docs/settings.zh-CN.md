# 哪些设置来自我们的装置

[English](settings.md) · 回到 [README](../README.zh-CN.md)

| 设置 | 在哪 | 在你那里 |
|---|---|---|
| 串口、相机、LeRobot 标定文件 | `config/rig.local.yaml` | **要填** |
| 物体尺寸 | `config/tasks/*.yaml` | **要量**，再设 `measured: true` |
| 头顶相机的镜头和位置、关节零位、桌面高度 | `tools/self_calibrate.py`；人工做是 `tools/guide.py`、`tools/find_base.py`、`tools/calibrate.py arm` | **要标定** |
| 腕部相机的镜头和在夹爪上的位置 | `tools/calibrate_wrist.py` | **要标定**（手臂会动） |
| 腕部相机看到的桌面（任务三，任务二也用） | `tools/check_wrist.py --save` | **要标定**（手臂会动） |
| 桌面的远处部分 | `tools/calibrate.py far` | 设了 `workspace.far_mm` 就**要标定** |
| 折叠时的休息姿势（`arm.rest_deg`） | `config/rig.yaml` | 断电时手臂要能自己待在这个姿势，这只有试了才知道；`tools/preflight.py` 只检查它在不在关节范围内。不合适就在 `rig.local.yaml` 里改 |
| 手臂在照片里挡住的地方（`arm_shadow_mm`、`aside_shadow_mm`） | `config/rig.yaml` | 用 `tools/calibrate.py check` 核对，相机位置不同就改 |
| 关节摩擦和下垂（`motion.friction_deg`、`support_deg_per_nm`）、腕部相机的重量 | `config/rig.yaml` | 先用我们的；动作发颤或停偏了再重新量 |
| 夹爪换算、工作区、速度 | `config/rig.yaml` | 照用；`gripper.closed_pct` 应当接近你的夹爪合拢时的读数 |
| 腕部相机在底座旁边需要的空隙（`NOOK`）、抓取高度（`feel:`） | 代码和任务文件 | 相机支架不比我们的大就照用 |
| 判断扁环翻歪的分类器（`turned_classifier`） | `config/rig.yaml` | 保持关闭；它是用我们的腕部照片训练的，记分时从来不用 |
