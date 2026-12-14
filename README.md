<p align="center">
  <img src="assets/Picture.png" alt="Logo" height="120">
</p>

<h1 align="center"><b>ITL_AutoAim (ITL_Vision)</b></h1>

<p align="center">ROS 2 Humble RoboMaster 多兵种视觉自瞄与火控工作区</p>

---

## 项目概览

基于 ROS 2 Humble 的模块化 C++ 视觉自瞄框架，采用 `AppConfig` 统一配置加载与校验，串联相机采集 → 装甲板检测（YOLOv5 / YOLOv11 + 传统灯条精修）→ PnP / 坐标解算 → 双模型 EKF 跟踪（`Vehicle11D` / `SingleArmor`）→ MPC 规划与火控 → 串口 / 桥接输出。支持哨兵（默认 `run_mode:=bridge`，经 `ITL_SentryNav/sentry_bridge` 独占 `/dev/gimbal`）、步兵、英雄、能量机关、飞镖及 `rm_aim_sim` 离线仿真。

## 目录概览

- `src/Messages/`：跨仓共享消息包 `autoaim_msgs`（须与平级 `ITL_SentryNav/src/Messages/` 严格一致）。
- `src/config/`：各兵种与仿真 YAML 配置（`sentry.yaml`、`standard3.yaml`、`hero.yaml`、`sim.yaml` 等）。
- `src/core/`：配置校验 `app_config`、核心自瞄 `auto_aim`（检测/解算/跟踪/规划/火控）、`auto_buff`、`auto_base`。
- `src/io/`：硬件封装层 `deveice/`（相机/云台/IMU/下位机驱动，保留历史目录名）与串口通信 `serial/`。
- `src/model/`：OpenVINO / ONNX 推理权重（`yolov5.xml`、`yolo11.xml`、`tiny_resnet.onnx` 等）。
- `src/node/`：实车运行节点包 `pipeline`（`sentry_node`、`standard3_node`、`hero_node` 等）。
- `src/test_node/`：标定、采集、同步录包与离线回放节点包 `test_pipeline`（`capture_node`、`camera_calib_node`、`record_node`、`replay_node` 等）。
- `src/node_sim/`：`rm_aim_sim` 仿真桥接包 `sim_bridge`。
- `scripts/`、`tools/`：udev 规则、启动/自启脚本，以及联调许可与时间延迟测量工具。
- `build/`、`install/`、`log/`、`logs/` 为构建与运行产物，不直接编辑。

## 核心依赖

ROS 2 Humble、OpenCV、Eigen3、OpenVINO 2024.06、yaml-cpp、fmt、libserial、libusb-1.0，以及海康 MVS / 迈德威视相机 SDK。

## 构建与基础运行

```bash
source /opt/ros/humble/setup.bash
colcon build --base-paths src --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
source install/setup.bash

# 示例：哨兵桥接模式（先在 ITL_SentryNav 侧启动 sentry_bridge，并对齐 cohost_env.sh）
ros2 run pipeline sentry_node src/config/sentry.yaml

# 示例：查看节点参数帮助
ros2 run pipeline sentry_node --help
```

常用本机回归测试：

```bash
ctest --test-dir build/app_config --output-on-failure
ctest --test-dir build/auto_aim --output-on-failure
ctest --test-dir build/deveice --output-on-failure
ctest --test-dir build/sim_bridge --output-on-failure
```

## 文档约定（独立私有知识库）

本主仓 Git 仅保留本根 `README.md`。团队内部操作手册（硬件标定、哨兵共机联调、调参验收、同步录包与 PlotJuggler、现场排障）、架构事实源、跨组验收契约、决策台账及交接记录，统一维护在本地独立私有 Git 仓库 `docs/`（由主仓 `.git/info/exclude` 忽略，离线可查）：

- 接手与日常速查入口：`docs/README.md`、`docs/guide/README.md`
- 若新克隆主仓后本地缺少 `docs/`，请从团队内部文档仓库克隆至 `<ITL_AutoAim>/docs/`（与主仓分支状态分开版本管理）。
