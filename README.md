<p align="center">
  <img src="assets/Picture.png" alt="Logo" height=140>
</p>

<h1 align="center"><b>ITL_Vision</b></h1>

<div align="center">

**兵种通用视觉框架**

</div>

---

## 项目简介

本项目主要参考同济大学 SuperPower 战队 2025 赛季开源的自瞄算法，并在其各个模块基础上进行再开发与框架自行搭建。

整体框架设计思路为以 **ROS2** 框架为底层，使用 Node 节点组合调用独立 C++ 封装的各个模块，组成 Pipeline。整体简单易用，同时可兼容使用 ROS2 的多种调试工具，在使用过程中主要搭配 **PlotJuggler** 订阅 Topic 数据进行调试。

项目整体按照界限明显的文件框架组织，核心文件夹 `src` 下存储包含 `core`（核心算法层）、`io`（硬件封装层）、`Messages`（自定义消息包）、`Node`（节点应用层）等层级，同时在编写核心算法的时候做到兼容性和高可读性，以做到**全兵种通用视觉框架**为目标。

## 项目依赖

| 依赖 | 说明 |
| --- | --- |
| MVS | 海康相机底层 SDK |
| linux_sdk | 迈德威视相机 SDK |
| Eigen3 | 线性代数库 |
| OpenCV | 计算机视觉库 |
| fmt | 格式化库 |
| OpenVINO 2024.06 | 模型推理框架 |
| libserial | 串口通信库 |
| libusb-1.0 | USB 通信库 |
| ROS2 Humble | 机器人操作系统 |
| yaml-cpp | YAML 配置解析 |

## 部署

```bash
# 编译
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=release

# 环境加载
source install/setup.bash

# 运行节点
ros2 run [package] [node]
```

## 调试

`test_node` 中存储的主要为调试专用的 Node 节点，与实际最终部署的 Node 的区别为可视化调试与 Topic 调试数据的发布。在自行编写好对应的发布数据之后，启动 PlotJuggler 进行数据曲线的订阅：

```bash
ros2 run plotjuggler plotjuggler
```

## rm_aim_sim：单板模式与识别可视化

`sim_bridge/sim_node` 使用仿真相机和 IPC 替代硬件，复用现有检测、解算、Tracker、Planner 和火控。先在 `rm_aim_sim` 根目录启动图形仿真：

```bash
./run.sh -- --remote
```

另一个终端在本视觉仓库根目录运行：

```bash
source install/setup.bash
ros2 run sim_bridge sim_node --config="$PWD/src/config/sim.yaml" --mode=image
```

`image` 使用真实渲染帧和现有 Detector；`--mode=ideal` 使用理想角点、绕过检测，可配合仿真 `--headless`，不能作为识别验收。默认不开火，仅显式传入 `--fire` 才允许火控。

`src/config/sim.yaml` 的开关（修改后重启 `sim_node`）：

```yaml
Tracker:
  dual_model_enabled: true   # true：自动切换 Vehicle11D / SingleArmor；false：旧 Vehicle11D
  single_plate_debug: false  # true：强制 SingleArmor 调试，并绕过部分健康重置
```

正常自动模式为 `true/false`；关闭 SingleArmor 为 `false/false`。调试强制项优先于自动开关，不建议用于正常验收。关闭模型切换不删除旧 Vehicle11D 的低速单板选板兼容行为；客户端分别显示“实际模型”和“单板选板”状态。仅修改仿真配置，不改变实车兵种配置。

自动切换要求连续有效单板观测，静止且持续可见双板时保持整车。单板恢复整车前会先更新候选模型，检查几何、观测残差及输出连续性；恢复期间继续输出单板结果。规划器按观测时间维护选板滞回，模型过渡和换板稳定期暂缓开火。上述核心策略也适用于使用相同 `Target` / `Planner` 的实车节点，仍需实车验证。

`sim.yaml` 显式使用秒制切换参数：`single_observation_time: 0.90`、`model_switch_debounce_time: 0.23`、`model_switch_cooldown_time: 0.45`、`switch_blend_time: 0.14`；这些值是仿真起点。其他配置未填写这些字段或设为 `0` 时，保留原有帧数参数。`Planner.plate_switch_margin`、`plate_switch_hold_time`、`max_fire_aim_jump` 默认分别为 `0.03 m`、`0.15 s`、`0.04 rad`，可按兵种独立覆盖；没有改动各兵种现有噪声值。

节点向同通道的 `detection.json` 回传检测角点、编号/置信度、独立诊断 PnP、观测时刻预测装甲、模型健康与切换原因、规划和实际控制/开火使能。新版仿真显示主画面和相机预览叠加，可用“显示自瞄识别 / 预测”关闭；合成板以灰色虚线 `S` 区别于观测板。UI 标注不进入原始相机像素；会话/标定改变、暂停、断流时清除旧反馈。

验证命令：

```bash
source install/setup.bash
ctest --test-dir build/auto_aim --output-on-failure
ctest --test-dir build/app_config --output-on-failure
ctest --test-dir build/sim_bridge --output-on-failure
# 使用独立临时通道测试开关三种组合；--image 额外测试真实检测及客户端显示，需图形会话。
python3 src/node_sim/tests/test_sim_integration.py --sim-root=../rm_aim_sim --image
```

## 自启动脚本

自启动脚本存储在 `scripts` 文件夹中，部署时需要修改以下两处路径：

1. `sh` 脚本中的 `[WORKSPACE_DIR]`
2. `service` 服务中的 `[ExecStart]`

然后按照开机自启动教程 txt 中的步骤部署即可。


## 串口端口自映射

为解决场上电控软件复位后，上位机串口端口号随之变化导致通信中断的问题，编写了对应的一键配置脚本。脚本通过读取下位机的设备 VID，将其固定映射至 `/dev/gimbal` 端口。

映射完成后，下位机无论如何复位，端口号均保持不变；若通信出现异常，也可直接在代码层尝试重连，无需手动干预。

在 `scripts` 文件夹下，赋予脚本执行权限后直接运行即可：

```bash
sudo chmod +x setup_gimbal_udev.sh
sudo bash ./setup_gimbal_udev.sh
```

## 文件树

```
scripts
│   ├── 99-gimbal.rules            # udev 规则文件，定义串口端口映射规则
│   ├── 串口设备映射.txt           # 串口端口自映射配置教程
│   ├── 开机自启动.txt             # 开机自启动配置教程
│   ├── auto_aim.service           # systemd 服务文件，用于开机自启动
│   ├── setup_gimbal_udev.sh       # 一键配置串口端口映射脚本
│   ├── start_node.sh              # 节点启动脚本
src
├── Messages/              # ROS2 自定义消息 msg
│   └── msg/
├── config/                # 配置文件 yaml
│   ├── config.yaml            # 通用配置（测试用）
│   ├── dart.yaml              # 飞镖
│   ├── hero.yaml              # 英雄
│   ├── sentry.yaml            # 哨兵
│   ├── standard3.yaml         # 步兵 3 号
│   ├── standard4.yaml         # 步兵 4 号
│   └── uav.yaml               # 无人机
├── core/                  # 核心算法层
│   ├── auto_aim/              # 基础自瞄功能包
│   │   ├── aimer/                 # 传统瞄准器
│   │   ├── detected/              # 检测模块
│   │   ├── planner/               # 规划器
│   │   ├── shooter/               # 传统火控决策器
│   │   ├── solver/                # 解算模块
│   │   ├── target/                # EKF 整车状态估计器
│   │   └── tracker/               # 跟踪器
│   ├── auto_base/             # 基地引导灯识别
│   │   ├── aimer/                 # 瞄准器：计算像素偏差
│   │   ├── detect/                # 检测器
│   │   ├── target/                # EKF 状态管理
│   │   └── tracker/               # 追踪器
│   └── auto_buff/             # 能量机关击打
│       ├── buff_aimer/            # 瞄准器
│       ├── buff_data_type/        # 通用数据结构
│       ├── buff_detect/           # 检测器
│       ├── buff_solver/           # 解算模块
│       └── buff_target/           # EKF 状态管理
├── io/                    # 硬件封装层
│   ├── device/                # 驱动包
│   │   ├── camera/                # 相机封装
│   │   ├── gimbal/                # 云台
│   │   ├── imu/                   # IMU 封装（DM_IMU）
│   │   ├── lower_dart/            # 飞镖下位机封装
│   │   └── lower_sentry/         # 哨兵下位机封装（含导航数据）
│   └── serial/                # 串口通讯包
├── model/                 # 权重文件
│   ├── Katrin.xml                 # 基地引导灯识别
│   ├── tiny_resnet.onnx           # 传统数字分类
│   ├── yolo11.xml                 # YOLOv11 装甲板分类（无英雄）
│   ├── yolo11_buff_int8.xml       # 能量机关识别
│   └── yolov5.xml                 # YOLOv5 装甲板分类（主要使用）
├── node/                  # 实车部署节点
│   └── include/
│       ├── sentry.hpp             # 哨兵实车部署节点
│       └── standard3.hpp          # 步兵实车部署节点
│       └── hero.hpp          # 步兵实车部署节点
├── test_node/             # 调试测试节点
│   └── include/
│       ├── base_hit_node.hpp      # 飞镖引导灯识别测试节点
│       ├── capture_node.hpp       # 图像捕获测试节点
│       ├── test_node_aimer.hpp    # 传统瞄准器节点
│       ├── test_node_cv.hpp       # 传统视觉节点
│       ├── test_node_deep.hpp     # 深度视觉 YOLO 节点
│       └── video_node.hpp         # 视频测试节点
└── utils/                 # 工具包
```
