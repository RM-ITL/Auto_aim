<p align="center">
  <img src="assets/Picture.png" alt="Logo" height="120">
</p>

<h1 align="center"><b>ITL_AutoAim (ITL_Vision)</b></h1>

<p align="center">ROS 2 Humble RoboMaster 多兵种视觉自瞄与火控工作区</p>

---

## 1. 项目概览与目录结构

基于 ROS 2 Humble + C++17 的模块化视觉自瞄框架，通过 `AppConfig` 统一加载与校验分层 YAML 配置，串联相机采集 → 装甲板检测（YOLOv5 + 传统灯条精修）→ PnP / 坐标解算 → 双模型 EKF 跟踪（`Vehicle11D` / `SingleArmor`）→ TinyMPC 规划与火控 → 串口 / 桥接输出。

| 路径 | 职责与边界 |
|---|---|
| `src/Messages/` | 跨仓共享消息包 `autoaim_msgs`（须与平级 `ITL_SentryNav/src/Messages/` 保持一致） |
| `src/config/` | 公共基线 `base_common.yaml` 与各车型配置（`sentry.yaml`、`standard3.yaml`、`hero.yaml` 等） |
| `src/core/` | `app_config`（配置加载/校验）、`auto_aim`（检测/解算/跟踪/规划/火控）、`auto_base`；`auto_buff` 冻结未入主链 |
| `src/utils/` | 公共基础库 `utils`（数学、日志、弹道与自车速度估计） |
| `src/io/` | 硬件封装层 `deveice/`（相机/云台/IMU，历史包名勿擅改）与串口通信 `serial/` |
| `src/model/` | OpenVINO / ONNX 推理权重（`yolov5.xml`、`tiny_resnet.onnx` 等） |
| `src/node/` | 实车节点包 `pipeline`（`sentry_node`、`standard3_node`、`hero_node`） |
| `src/test_node/` | 标定、录包、回放与串口测试节点包 `test_pipeline` |
| `src/node_sim/` | 仿真桥接包 `sim_bridge` |
| `scripts/`、`tools/` | udev/启动/systemd/本地 CI 脚本，以及标定、延迟、哨兵台架诊断与 Web 监控工具 |

---

## 2. 环境依赖与构建

### 核心依赖
- **系统与基础库**：Ubuntu 22.04、ROS 2 Humble、OpenCV、Eigen3、yaml-cpp、fmt、libusb-1.0、OpenVINO 2024.06
- **可选工具依赖**：`ros-humble-plotjuggler-ros`（曲线分析）、Ceres（手眼标定 `-m=robotworld --ba=true`）
- **相机 SDK**：
  - **海康 MVS**（默认路径 `/opt/MVS`，当前 `deveice` 构建强依赖）
  - **迈德威视 SDK**（默认路径 `/opt/MindVision`，可选，不存在时自动跳过）

### 编译工作空间

首次全量构建 10 个核心包（含 `autoaim_msgs` 与测试目标）：

```bash
source /opt/ros/humble/setup.bash
colcon build --base-paths src \
  --packages-select autoaim_msgs serial utils app_config deveice auto_aim auto_base pipeline test_pipeline sim_bridge \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
source install/setup.bash
```

日常算法/节点增量构建（修改 `app_config` / `auto_aim` 头文件 ABI 时建议同时编这 5 包）：

```bash
source /opt/ros/humble/setup.bash
colcon build --base-paths src \
  --packages-select app_config auto_aim pipeline test_pipeline sim_bridge \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
source install/setup.bash
```

也可一键执行构建与本地快速检查（10 包编译 + CTest + Python 工具单测）：

```bash
bash scripts/ci_local.sh --quick
```

---

## 3. 实车运行

### 注意安全
1. **未标定硬锁**：选中镜头的 `profiles.<lens>` 含 `uncalibrated: true` 时（当前 `src/config/sentry.yaml` 默认 `cs016_6mm` 即带此保护），运行节点强锁 `control=false, fire=false`，完成内参标定并删除该字段后才解锁。
2. **多层禁火**：无弹调试与新改参联调时务必物理断摩擦轮，并确认配置文件中 `Shooter.auto_fire: false`（注意当前 `src/config/sentry.yaml` 默认为 `true`，哨兵侧须同时保持桥端 `allow_fire:=false` 或决策禁火许可）。
3. **哨兵串口独占**：`sentry_node` 默认 `run_mode:=bridge`，`/dev/gimbal` 归 `ITL_SentryNav/sentry_bridge` 独占；临时许可脚本 `tools/decision_debug_permit.py` 仅用于**导航共机且无 `sentry_brain`** 场景，严禁与 `sentry_brain` 同机混跑。

### 一次性串口 udev 映射（普通车直连或哨兵桥接机）

```bash
sudo bash scripts/setup_gimbal_udev.sh
ls -l /dev/gimbal
```

> 哨兵 STM32 USB CDC（`/dev/ttyACM*`）须先禁用 `ModemManager`（`sudo systemctl disable --now ModemManager`）防止抢占串口；多串口场景建议改用 `ITL_SentryNav/scripts/deploy/udev/99-itl-sentry.rules` 按 `ATTRS{serial}` 绑定并设置 `ID_MM_DEVICE_IGNORE`。

### 普通车（步兵 / 英雄 · 直连 `io::Gimbal`）

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash

# 步兵 3 号（英雄替换为 hero_node src/config/hero.yaml）
ros2 run pipeline standard3_node src/config/standard3.yaml

# 常用调试写法：开启内置 RingBag 接敌自录包（不落空闲帧）与按需压缩调试流
ros2 run pipeline standard3_node src/config/standard3.yaml --ros-args \
  -p enable_visualization:=false \
  -p enable_debug_stream:=true \
  -p enable_ring_bag:=true \
  -p ring_bag_dir:=bags/std3_$(date +%Y%m%d_%H%M) \
  -p ring_bag_fps:=15.0
```

### 哨兵（默认 `run_mode:=bridge` · 经 `ITL_SentryNav/sentry_bridge`）

> `sentry_bridge` 仅负责串口协议桥接，**`sentry_node` 才是相机采集与视觉自瞄主程序**；无相机电控台架脚本 `run_sentry_bench_suite.sh`（激励模式）会代发 `/gimbal/cmd`，须与 `sentry_node` 互斥运行。

1. **单调自瞄**：
   - 终端 1（`ITL_SentryNav` 侧；若实机导航仓带后缀如 `ITL_SentryNav_field_*`，可用 `ls -d ../ITL_SentryNav*/scripts/cohost_env.sh` 确认并替换下方路径）先加载 ROS 2、工作空间与共机 DDS 环境，再启动 `autoaim_debug.launch.py`：

```bash
cd ../ITL_SentryNav
source /opt/ros/humble/setup.bash
source install/local_setup.bash
source scripts/cohost_env.sh   # 须在 setup.bash 之后，双仓共享同一份 DDS 配置

# 底盘恒零速，默认 allow_gimbal:=true、allow_fire:=false（已放行云台并禁火，勿再叠加 decision_debug_permit.py）
ros2 launch sentry_bridge autoaim_debug.launch.py device_name:=/dev/gimbal
# 标定/调焦/防甩头排查禁控：追加 allow_gimbal:=false allow_fire:=false
# 无电控仅看相机画面/推流：   追加 use_serial:=false mock_serial:=true
# 靶场确认安全后实弹测试：    追加 allow_fire:=true
```

   - 终端 2（本仓 `ITL_AutoAim` 侧）**先加载 ROS 2 与本工作空间，再 `source` 同一份共机 DDS 环境**，然后启动 `sentry_node`：

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
source ../ITL_SentryNav/scripts/cohost_env.sh   # 须在 install/setup.bash 之后

ros2 run pipeline sentry_node src/config/sentry.yaml
# 本地有屏看画面：追加 --ros-args -p enable_visualization:=true
# 接敌留图复盘：  追加 --ros-args -p enable_ring_bag:=true -p ring_bag_fps:=15.0
```

> `sentry_node` 收到 `/gimbal/state` 后才进入检测与推流；默认无本地弹窗，无头环境看图可另开终端（同样先 `source cohost_env.sh`）运行 `python3 -s tools/web_monitor.py --port 8088`。

2. **导航 + 自瞄共机联调（无 `sentry_brain` 临时许可与边走边打）**：
   - 整车导航运行时 `/dev/gimbal` 已由导航侧 `sentry_bridge` 独占，**不要再起 `autoaim_debug.launch.py`**。
   - 仅在导航共机且**未启动 `sentry_brain`**（桥端默认 `gimbal_permit=false`）时，才另开终端受控下发云台许可（默认硬禁火，需显式 `--allow-fire` 才放行；严禁与 `sentry_brain` 混跑，也勿与 `autoaim_debug.launch.py` 混用）：

```bash
source /opt/ros/humble/setup.bash && source install/setup.bash
source ../ITL_SentryNav/scripts/cohost_env.sh
python3 -s tools/decision_debug_permit.py
```

   - 导航共机如需启用「边走边打」自车速度前馈（依赖导航侧 `/odom`，须先实车核验 `odom_yaw_offset_rad`）：

```bash
# 须先按上方加载 ROS 2、本工作空间与 cohost_env.sh
ros2 run pipeline sentry_node src/config/sentry.yaml --ros-args \
  -p enable_self_vel_comp:=true -p odom_yaw_offset_rad:=0.0
```

3. **带设备等待的启动脚本与自启服务**：

```bash
# 哨兵 bridge 模式（自动跳过串口检测；COHOST_ENV_SCRIPT 建议传绝对路径对齐共机 DDS 环境）
COHOST_ENV_SCRIPT="$(cd ../ITL_SentryNav && pwd)/scripts/cohost_env.sh" \
  bash scripts/start_node.sh pipeline sentry_node

# 普通车直连（自动等待相机与 /dev/gimbal）
bash scripts/start_node.sh pipeline standard3_node
```

> 开机自启模板见 `scripts/auto_aim.service`（部署前替换 `<WORKSPACE_DIR>`；哨兵建议在 `[Service]` 中注入 `Environment=COHOST_ENV_SCRIPT=<ITL_SentryNav 绝对路径>/scripts/cohost_env.sh` 完整对齐 DDS 环境变量）。更多节点参数可运行 `ros2 run pipeline sentry_node --help` 或 `standard3_node --help`。

---

## 4. 配置分层与高频调参

实车配置（`sentry.yaml`、`standard3.yaml`、`hero.yaml`、`uav.yaml`、`config.yaml`）均通过顶部 `extends: "base_common.yaml"` 继承公共算法基线，仅保留单车硬件标定与差异覆写。`CalibParam`、`camera`、`Solver.coord_converter`、`Gimbal` 严禁写入 `base_common.yaml`。

| 参数路径 | 含义与常见调整点 |
|---|---|
| `camera.lens` | 切换已标定镜头 profile（如 `"8mm"`、`"cs016_6mm"`），须与 `target_width/target_height` 匹配 |
| `CalibParam...profiles.<lens>.uncalibrated` | 标定占位保护；实机内参替换后删除该键以解锁控火 |
| `Tracker.enemy_color` | 敌方颜色（`"red"` / `"blue"`，唯一生效真源；建议同步修改 `yolo.enemy_color`） |
| `Planner.yaw_offset` / `pitch_offset` | 静态机械偏置（deg），静靶微调落点 |
| `Planner.low_speed_delay_time` / `high_speed_delay_time` | 云台通信+响应预测提前量（s），由延迟工具实测标定 |
| `Shooter.auto_fire` | 是否允许自瞄自动下发开火指令（调车阶段置 `false`；当前仅 `standard3.yaml` 为 `false`，`sentry.yaml` / `hero.yaml` 为 `true`） |

> 配置文件启动时会做 schema 强校验（未知键告警、分辨率/主点错配或非法值直接拒启）。

---

## 5. 标定与诊断工具速查

以下所有命令默认已执行 `source /opt/ros/humble/setup.bash && source install/setup.bash`（哨兵在线订阅话题前另须 `source ../ITL_SentryNav/scripts/cohost_env.sh`；`run_sentry_bench_suite.sh` 内置自动加载）；各工具完整参数均可通过追加 `--help` 查看。

### 相机内参、手眼与安装 Pitch 标定

| 环节 | 命令示例 | 说明 |
|---|---|---|
| 采集标定图+姿态 | `ros2 run test_pipeline capture_node src/config/standard3.yaml -o assets/calib_01 --ros-args -p pose_source:=gimbal` | `pose_source` 可选 `gimbal\|bridge\|dm_imu\|none`；无屏环境自动降级无头 |
| 纯内参标定 | `ros2 run test_pipeline camera_calib_node assets/calib_01 --lens=8mm --holdout=5` | 输出可直接粘贴进 YAML `profiles.<lens>` 的内参块 |
| 手眼外参标定 | `ros2 run test_pipeline handeye_calib_node assets/calib_01 -c=src/config/standard3.yaml -m=handeye` | 支持 `handeye` / `robotworld`（OpenCV 参数须用 `=` 连接），校验重投影与 IPPE 二义性 |
| 平地 Pitch 外参微调 | `python3 -s tools/calib/calibrate_camera_pitch.py --bag <bag_dir> --yaml src/config/standard3.yaml` | 利用平地目标 `/target` 的 `z` 方差反推相机安装 Pitch 残差 |

> 哨兵标定请换用 `src/config/sentry.yaml` 与对应 `--lens=`；纯内参采集设 `pose_source:=none`，手眼采集设 `pose_source:=bridge`（先 `source cohost_env.sh`，勿用 `gimbal` 抢占串口）。

### 通信压测、延迟标定与哨兵 250 Hz 台架工具链

| 场景 | 命令示例 | 说明 |
|---|---|---|
| 普通车串口/前馈测试 | `ros2 run test_pipeline gimbal_comm_test --port /dev/gimbal --baud 921600` | 仅普通车 legacy/v2（哨兵 wire v4 请改用下方 `run_sentry_bench_suite.sh`）；默认测丢包与 RTT，加 `--mode sine --axis yaw` 做 `±10° / 0.5 Hz` 正弦前馈测试 |
| 图像↔IMU 时间偏移 | `python3 -s tools/latency/measure_image_imu_offset.py` | 标定 `Gimbal.image_imu_offset` |
| 控制滞后与健康体检 | `python3 -s tools/latency/measure_comm_latency.py --bag <bag_dir> --decision-speed 7.0` | 支持离线 `--bag` 或在线订阅 `/debug`+`/target`，输出滞后与电控健康红绿灯 |
| 哨兵台架统一入口 | `bash tools/latency/run_sentry_bench_suite.sh <子命令>` | 自动加载 ROS 2 与 `cohost_env.sh`；详见下方常用子命令 |

哨兵台架工具链（`run_sentry_bench_suite.sh`）常用子命令（自动探测并加载 ROS 2、`cohost_env.sh`、`install/` 与 `python3 -s`）：

```bash
# ① 无相机电控激励（前置：终端 1 已启 autoaim_debug.launch.py，且已停 sentry_node、物理断摩擦轮）
bash tools/latency/run_sentry_bench_suite.sh imu_quat                # 四元数序与链路快检（手眼标定前置）
bash tools/latency/run_sentry_bench_suite.sh gate                    # 电控闭环核心门禁（9 工况）
bash tools/latency/run_sentry_bench_suite.sh ab                      # 速度前馈 A/B 对比
bash tools/latency/run_sentry_bench_suite.sh full                    # 全量无相机电控体检（不含 wrap；默认逐工况 Enter 确认，连跑加 --yes）
bash tools/latency/run_sentry_bench_suite.sh wrap --allow-slew-to-pi # 跨 ±π 最短弧专项
# 若本车 Pitch 物理行程更紧，可追加：--pitch-min-deg <下限> --pitch-max-deg <上限>

# ② 配合 sentry_node 录包与离线复盘（只读订阅，不发 /gimbal/cmd）
bash tools/latency/run_sentry_bench_suite.sh record-5pose pose5      # 5 姿态外参录包并定量验收（桥端锁 allow_gimbal:=false）
bash tools/latency/run_sentry_bench_suite.sh record run_tag          # 视觉闭环 5 话题轻量录包，Ctrl-C 自动出分锅卡
bash tools/latency/run_sentry_bench_suite.sh check latest --brief    # 只读复盘最新录包
bash tools/latency/run_sentry_bench_suite.sh diff <base> latest      # 跨版本 Before->After 指标对比
```

### 远程监控、拉包与 PlotJuggler 曲线分析

```bash
# 哨兵 bridge 模式请先 source ../ITL_SentryNav/scripts/cohost_env.sh
# 无头远程 MJPEG + JSON 监控面板（默认监听 0.0.0.0:8088，不启动零开销）
python3 -s tools/web_monitor.py --port 8088

# 在线健康检查
ros2 topic echo /autoaim/health std_msgs/msg/String --once
```

| 预置模板 | 适用场景 | 预置内容 |
|---|---|---|
| `tools/plotjuggler/sentry_bench_diag.xml` | 哨兵 250 Hz 台架 / Stage 3 轻量包 | 3 Tab：Yaw 250Hz + `yaw_acc_250hz` / Pitch 250Hz / 桥状态 + `quat_zyx_roll_deg` |
| `tools/plotjuggler/autoaim_diag.xml` | 普通车 / `RingBag` 100 Hz 视觉闭环 | 4 Tab：Yaw/Pitch 体检、速度/弹速、小陀螺与重捕、5 姿态外参 |

**车端拉包 + PlotJuggler 一键打开**（将 `REMOTE` / `REMOTE_WS` 改为车端实际地址与路径；包已在本地 `bags/` 下时直接跳过 `ssh`/`rsync` 两行）：

```bash
REMOTE="<user>@<host>"
REMOTE_WS="<remote_ws>"   # 如 ~/ros_ws/ITL_AutoAim
mkdir -p bags/remote

# 场景 A：哨兵 250 Hz 台架指定工况（改 CASE= 为报告中 [FAIL] 工况名；须叠加 ITL_SentryNav 以解析 /sentry_bridge/status）
source /opt/ros/humble/setup.bash
source ../ITL_SentryNav/install/local_setup.bash && source install/local_setup.bash
LATEST_DIR="$(ssh "$REMOTE" "ls -td ${REMOTE_WS}/bags/sentry_bench_* 2>/dev/null | head -n 1")"
[[ -n "$LATEST_DIR" ]] && rsync -avzP "${REMOTE}:${LATEST_DIR}" bags/remote/
CASE=03_step_yaw
LATEST_LOCAL="$(find "$PWD/bags" -type d -name 'sentry_bench_*' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2-)"
META="${LATEST_LOCAL:+${LATEST_LOCAL}/${CASE}/bag/metadata.yaml}"
[[ -f "$META" ]] || META="$(find "$PWD/bags" -path '*/sentry_bench_*/*/bag/metadata.yaml' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2-)"
[[ -f "$META" ]] && ros2 run plotjuggler plotjuggler -n -d "$META" -l "$PWD/tools/plotjuggler/sentry_bench_diag.xml"

# 场景 B：哨兵 Stage 3 轻量包（sentry_stage3_*，用 250 Hz 模板 sentry_bench_diag.xml）
source /opt/ros/humble/setup.bash
source ../ITL_SentryNav/install/local_setup.bash && source install/local_setup.bash
LATEST_S3="$(ssh "$REMOTE" "ls -td ${REMOTE_WS}/bags/sentry_stage3_* 2>/dev/null | head -n 1")"
[[ -n "$LATEST_S3" ]] && rsync -avzP "${REMOTE}:${LATEST_S3}" bags/remote/
META="$(find "$PWD/bags" -path '*/sentry_stage3_*/metadata.yaml' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2-)"
[[ -f "$META" ]] && ros2 run plotjuggler plotjuggler -n -d "$META" -l "$PWD/tools/plotjuggler/sentry_bench_diag.xml"

# 场景 C：普通车 / RingBag 100 Hz 视觉闭环包（engage_* 为 RingBag 按接敌自动切分的子包，用 autoaim_diag.xml）
source /opt/ros/humble/setup.bash && source install/setup.bash
LATEST_BAG="$(ssh "$REMOTE" "ls -td ${REMOTE_WS}/bags/*/engage_* 2>/dev/null | head -n 1")"
[[ -n "$LATEST_BAG" ]] && rsync -avzP "${REMOTE}:${LATEST_BAG}" bags/remote/
META="$(find "$PWD/bags" -path '*/engage_*/metadata.yaml' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2-)"
[[ -f "$META" ]] && ros2 run plotjuggler plotjuggler -n -d "$META" -l "$PWD/tools/plotjuggler/autoaim_diag.xml"
```

> PlotJuggler 必须传 `metadata.yaml` 的**绝对路径**（直接传 `.db3` 会显示空白）


