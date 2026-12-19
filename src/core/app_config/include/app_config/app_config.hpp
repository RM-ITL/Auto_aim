// ===================================================================================
// app_config.hpp
//
// Sprint 1.C 引入：参数集中加载与 SubConfig 类型视图。
//
// 设计原则（严格遵守，1.C 不破坏）：
//
//   1. 字段名 1:1 映射当前 yaml 字面字段名（snake_case 保留，不规整命名）。
//   2. 严格零行为变化：默认值与原模块硬编码默认值字节级一致；同名漂移（如
//      Planner.yaw_offset vs Aimer.yaw_offset）保留独立字段不合并。语义合并
//      留给 Sprint 1.C.1。
//   3. 单位保留 yaml 字面值（如 yaw_offset 存 deg），模块构造时再换算（/ 57.3）。
//   4. required 字段不在结构体声明处给默认值，from_yaml 用 utils::read<T>(node, key)
//      无默认重载，缺崩；可选字段给默认值，from_yaml 用 utils::read<T>(node, key,
//      default) 三参数重载。
//   5. 整组可缺的嵌套段（如 Gimbal.q_calib）用 std::optional<T>。
//   6. 不引入 enum（camera.type / camera.lens 仍是 string）；schema 校验留给后续。
//
// AppConfig::load 在入口处一次解析整份 yaml，按 SubConfig 分发到各模块。
//
// 当前 SubConfig 字段速查表见每个结构体上方的注释：来源 yaml 节点 / 使用模块。
// ===================================================================================
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace app_config
{

// ===================================================================================
// Camera
// ===================================================================================

// 来源：yaml["camera"]["parameters"]（type=hik 时生效）
// 使用：camera::HikCamera 构造
//
// 注意：HikCamera 内部对 exposure_ms × 1000 得到 exposure_us，SubConfig 保留 ms。
struct CameraHikConfig
{
  double exposure_ms{};            // required
  double gain{};                   // required
  double fps{};                    // required
  int target_width{};              // required
  int target_height{};             // required
  std::string image_topic{};       // required
  bool hardware_roi = false;       // 可选：true 时通过 MVS SDK 设传感器居中硬件 ROI（零拉伸）
};

// 来源：yaml["camera"]["parameters"]（type=mindvision 时生效）
// 使用：camera::Camera 外壳提取后逐字段传入 camera::MindVision 构造
struct CameraMindVisionConfig
{
  double exposure_ms = 5.0;
  double gamma = 100.0;
  std::string vid_pid = "2bdf:0283";
};

// 来源：yaml["camera"]
// 使用：camera::Camera 外壳根据 type 选用 hik / mindvision
struct CameraConfig
{
  std::string lens{};              // required；用于选择 CalibParam...profiles.<lens>
  std::string type = "hik";        // 默认 hik；外壳条件读
  CameraHikConfig hik{};
  CameraMindVisionConfig mindvision{};
};

// ===================================================================================
// Detector（auto_aim）
// ===================================================================================

// 来源：yaml["yolo"]（yolo_name="yolov5" 时生效）
// 使用：armor_auto_aim::YOLOV5Detector 构造
struct DetectorYOLOv5Config
{
  std::string yolov5_model_path{};   // required
  std::string device{};              // required（注意：YOLO11 是 default "CPU"，此处 required）
  double min_confidence{};           // required
  float score_threshold = 0.7f;
  float nms_threshold = 0.3f;
  bool use_traditional = false;
};

// 来源：yaml["yolo"]（yolo_name="yolo11" 时生效）
// 使用：armor_auto_aim::YOLO11Detector 构造
struct DetectorYOLO11Config
{
  std::string yolo11_model_path{};   // required
  std::string device = "CPU";
  double min_confidence = 0.8;
  float score_threshold = 0.7f;
  float nms_threshold = 0.3f;
  std::string enemy_color = "red";   // 条件读取；YOLOV5Detector 不读此字段
};

// 来源：yaml["Traditional_Detector"]
// 使用：armor_auto_aim::Traditional_Detector 构造（同时由 YOLOV5Detector 内嵌使用）
//
// 注意：分类器输出过滤阈值 min_confidence 已迁到 ClassifierConfig，本段不再持有。
// 注意单位换算：max_angle_error / max_rectangular_error 在 yaml 是 deg，
//   模块构造时除 57.3 转 rad。SubConfig 保留 yaml 字面 deg 值。
struct DetectorTraditionalConfig
{
  double threshold{};                // required（yaml["Traditional_Detector"]["threshold"]，int→double）
  double max_angle_error{};          // required（deg, 模块 / 57.3）
  double min_lightbar_ratio{};       // required
  double max_lightbar_ratio{};       // required
  double min_lightbar_length{};      // required
  double min_armor_ratio{};          // required
  double max_armor_ratio{};          // required
  double max_side_ratio{};           // required
  double max_rectangular_error{};    // required（deg, 模块 / 57.3）
  bool enable_pca_subpixel = false;  // 可选：true 时对胜出双灯条启用灰度加权二阶矩亚像素端点精修
};

// 来源：yaml["Classifier"]
// 使用：armor_auto_aim::Classifier 构造（由 Traditional_Detector 内嵌使用）
//      min_confidence 消费点在 Traditional_Detector::check_name()
//
// 注意：Classifier 类自身只输出 armor.confidence，不执行 min_confidence 过滤；
//       过滤仍发生在 Traditional_Detector::check_name()。
// 注意：classifier 内部 openvino 推理设备硬编码 "AUTO"，非 yaml 字段。
struct ClassifierConfig
{
  std::string classify_model{};      // required（yaml["Classifier"]["classify_model"]）
  double min_confidence{};           // required（yaml["Classifier"]["min_confidence"]）
};

// 来源：yaml["yolo"]["yolo_name"] + yaml["yolo"] / yaml["Traditional_Detector"] / yaml["Classifier"]
// 使用：armor_auto_aim::Detector 外壳根据 yolo_name 选 yolov5 / yolo11
struct DetectorConfig
{
  std::string yolo_name = "yolo11";  // 条件读 + 外壳默认 "yolo11"
  DetectorYOLOv5Config yolov5{};
  DetectorYOLO11Config yolo11{};
  DetectorTraditionalConfig traditional{};
  ClassifierConfig classifier{};
};

// ===================================================================================
// Solver / 三个子模块（auto_aim）
// ===================================================================================
// 注意：Sprint 1.C.3 Phase 2 后，PnPSolver / CoordConverter / YawOptimizer 不再
//       各自持有 focal_length / principal_point / disto_param。相机内参统一由
//       SolverConfig.camera_intri 提供，消费侧通过 CameraIntriConfig 注入。

// 来源：yaml["CalibParam"]["INTRI"]["Camera"][0]["value"]["ptr_wrapper"]["data"]
//       下的 profiles[camera.lens]
// 使用：作为 PnPSolver / CoordConverter / YawOptimizer 三个模块的共享注入数据源。
struct CameraIntriConfig
{
  std::vector<double> focal_length{};     // required（取 [0]=fx, [1]=fy）
  std::vector<double> principal_point{};  // required（取 [0]=cx, [1]=cy）
  std::vector<double> disto_param{};      // 条件读；缺则 empty
  int img_width = 0;                      // 优先 profiles.<lens>.img_width，回退 data.img_width
  int img_height = 0;                     // 优先 profiles.<lens>.img_height，回退 data.img_height
  bool has_img_size = false;              // YAML 是否显式声明了 img_width 或 img_height
  bool uncalibrated = false;              // 可选：true 表示理论初值占位，尚未实机标定
};

// 使用：solver::PnPSolver 构造的非内参配置。
// 注意：PnPSolver 不再持有内参字段；内参由 SolverConfig.camera_intri 提供。
struct PnPSolverConfig
{
};

// 来源：yaml["Solver"]["coord_converter"]["rotation_matrix_*"]
//       + yaml["Solver"]["coord_converter"]["t_camera_to_gimbal"]
// 使用：solver::CoordConverter 构造
//
// 注意：CoordConverter 不再持有内参字段；内参由 SolverConfig.camera_intri 提供。
//       本结构只保留 rotation/t 非内参字段。
struct CoordConverterConfig
{
  std::vector<double> rotation_matrix_camera_to_gimbal{};      // 条件读，缺则 identity
  std::vector<double> rotation_matrix_gimbal_to_imu{};         // 条件读，缺则 identity
  std::vector<double> t_camera_to_gimbal{};                    // 条件读（Solver.coord_converter），缺则 zero
};

// 使用：solver::YawOptimizer 构造的非内参配置。
//
// 注意：search_range = 80 deg、search_step = 1 deg 在模块中硬编码（启动日志带
//       (HARDCODED) 标注），不进 SubConfig。
// 注意：YawOptimizer 不再持有内参字段；内参由 SolverConfig.camera_intri 提供。
struct YawOptimizerConfig
{
};

// 来源：上面三块整合
// 使用：solver::Solver 外壳分发给 PnPSolver / CoordConverter / YawOptimizer
struct SolverConfig
{
  CameraIntriConfig camera_intri{};  // PnPSolver / CoordConverter / YawOptimizer 共享内参来源
  PnPSolverConfig pnp{};
  CoordConverterConfig coord_converter{};
  YawOptimizerConfig yaw_optimizer{};
};

// ===================================================================================
// Tracker（auto_aim）
// ===================================================================================

// 来源：yaml["Tracker"]
// 使用：tracker::Tracker 构造
//
// 注意：Tracker.omega_threshold 与 Planner.omega_threshold（AimPlanner）同名不同
//       语义：前者是单板模式触发，后者是高低速模式切换。1.C 保留独立。
struct TrackerConfig
{
  std::string enemy_color{};            // required
  int min_detect_count{};               // required
  int max_temp_lost_count{};            // required
  int outpost_max_temp_lost_count{};    // required
  int outpost_min_detect_count{};       // required
  int outpost_detect_fail_tolerance{};  // required
  int single_plate_threshold = 50;
  double omega_threshold = 0.5;
  bool single_plate_debug = false;

  // uv 像素观测（默认关闭；关闭时行为与原 YPDA 路径完全一致）
  bool use_uv_observation = false;  // 打开后 EKF 观测改为灯条端点像素 uv（单灯条 4 维）
  double uv_pixel_std = 6.0;        // uv 观测噪声标准差(px)，R = uv_pixel_std²·I₄（A 库≈6.3px）
  double radius_min = 0.10;         // 状态 clamp：半径下界(m)，防 r 穿负
  double radius_max = 0.40;         // 状态 clamp：半径上界(m)
  bool uv_jacobian_analytic = true; // uv 雅可比：true=混合解析(§9-C)，false=数值中心差分(对拍用)

  // 双模型目标跟踪（整车 11D EKF / 单装甲板模型）
  bool dual_model_enabled = true;
  double model_switch_low_omega = 0.4;
  double model_switch_high_omega = 0.8;
  int model_switch_debounce_frames = 5;
  int model_switch_cooldown_frames = 10;
  int inactive_resync_interval_frames = 15;
  int inactive_max_stale_frames = 60;
  double vehicle_model_min_confidence = 0.4;
  double armor_model_min_confidence = 0.5;
  double vehicle_nis_fail_rate_threshold = 0.4;
  double armor_nis_fail_rate_threshold = 0.4;
  double switch_max_xy_jump = 0.15;
  double switch_max_yaw_jump = 0.20;
  int switch_blend_frames = 3;
  // Optional seconds override the corresponding legacy frame counters; 0 keeps legacy timing.
  double single_observation_time = 0.0;
  double model_switch_debounce_time = 0.0;
  double model_switch_cooldown_time = 0.0;
  double switch_blend_time = 0.0;
  double switch_max_z_jump = 0.10;    // m, observed plate height continuity
  double switch_max_aim_jump = 0.04;  // rad, line-of-sight yaw/pitch continuity

  // h 过程噪声与上限
  double q_h = 0.12;        // h 过程噪声谱密度(m²/s)，Q(10,10) = q_h·|dt|
  double max_var_h = 0.01;  // P(10,10) 上限，σ_h = 0.1m
  // 按可观测性切单板
  double unobs_timeout = 1.0;           // s，另一类槽位连续未观测超过此时间切单板
  double geom_var_threshold = 0.04;     // P(8,8)/P(9,9) 低于此值才把 r/l 记为可靠几何
  double radius_margin = 0.05;          // m，r 或 r+l 距发散边界 (0.05,0.5) 小于此值即降级
  double vehicle_nis_warn_rate = 0.25;  // 整车 NIS 失败率预警线，须低于 vehicle_nis_fail_rate_threshold
  // 单板模式关联门限
  double single_assoc_max_xy = 0.15;   // m
  double single_assoc_max_yaw = 0.40;  // rad
};

// ===================================================================================
// Planner / AimPlanner / Aimer / Shooter（auto_aim）
// ===================================================================================

// 来源：yaml["Planner"]
// 使用：plan::Planner 构造（ctor + setup_yaw_solver + setup_pitch_solver 三段读取）
//
// 注意：yaw_offset / pitch_offset 在 yaml 是 deg，模块构造时 / 57.3。SubConfig 存 deg。
//
// 同名漂移：yaw_offset 字段在 Planner / AimPlanner / Aimer 三处独立（1.C 不合并）。
struct PlannerConfig
{
  // Plate selection is evaluated once per observation, then fixed over the MPC horizon.
  double plate_switch_margin = 0.03;       // m, required range improvement
  double plate_switch_hold_time = 0.15;    // s, sustained improvement / post-switch settling
  double max_fire_aim_jump = 0.04;         // rad, inhibit fire on a discontinuous command

  // ctor 段
  double yaw_offset{};                  // required（deg, 模块 / 57.3）
  double pitch_offset{};                // required（deg, 模块 / 57.3）
  double fire_thresh{};                 // required
  double decision_speed{};              // required
  double high_speed_delay_time{};       // required
  double low_speed_delay_time{};        // required
  double shoot_delay{};                 // 拨盘发弹延迟(s)，缺省 0（缺 key 不报错）
  double air_drag_k = 0.0;              // 二次空气阻力系数 (1/m)，缺省 0.0 走真空闭式解（17 mm 典型值约 0.01903）
  // 弹速合法区间与变化触发一阶低通（支持分兵种覆盖：如英雄 42mm 可配 [8, 18] 默认 15.5）
  double bullet_speed_min = 10.0;       // m/s
  double bullet_speed_max = 28.0;       // m/s（较旧硬编码 25.0 留出摩擦轮 25 m/s 上限抖动余量）
  double bullet_speed_default = 22.0;   // m/s，首次缺失/非法弹速兜底值
  double bullet_speed_lpf_alpha = 0.3;  // (0, 1] 变化触发一阶低通系数（1.0=直通）
  // 超临界中心退化入口显式上限覆写 (rad/s)：0.0=关闭（由加速度与闭环延迟带宽自动决定）；
  // >0 时使 CenterDegraded 入口 <= max_track_spin_omega（可作电控欠阻尼现场应急护栏）。
  double max_track_spin_omega = 0.0;
  // 上位机下发速度前馈安全护栏（BL-16）：仅作用于最终输出 yaw_vel / pitch_vel，
  // 不改变 TinyMPC 位置轨迹与 check_yaw/check_pitch；冷启动/换目标期线性 0->1 软渐入。
  double max_yaw_vel = 8.0;        // rad/s
  double max_pitch_vel = 5.0;      // rad/s
  double vel_ff_ramp_time = 0.05;  // s，0.0 表示关闭冷启动软渐入
  // setup_yaw_solver 段
  double max_yaw_acc{};                 // required
  std::vector<double> Q_yaw{};          // required
  std::vector<double> R_yaw{};          // required
  // setup_pitch_solver 段
  double max_pitch_acc{};               // required
  std::vector<double> Q_pitch{};        // required
  std::vector<double> R_pitch{};        // required
};

// 来源：yaml["Planner"]（hero.yaml 才有完整字段）
// 使用：plan::AimPlanner 构造（hero 入口当前实际仍用 plan::Planner，AimPlanner
//       为孤儿构造函数；本 sprint 仍预留 SubConfig）
//
// 注意：armor_hysteresis / omega_threshold / window_angle 是 AimPlanner 独有，
//       Planner ctor 不读这三个字段，所以当前 hero.cpp 用 Planner 时这些字段被忽略。
struct AimPlannerConfig
{
  // 与 PlannerConfig 完全重复的 12 个字段
  double yaw_offset{};                  // required（deg）
  double pitch_offset{};                // required（deg）
  double fire_thresh{};                 // required
  double decision_speed{};              // required
  double high_speed_delay_time{};       // required
  double low_speed_delay_time{};        // required
  double max_yaw_acc{};                 // required
  std::vector<double> Q_yaw{};          // required
  std::vector<double> R_yaw{};          // required
  double max_pitch_acc{};               // required
  std::vector<double> Q_pitch{};        // required
  std::vector<double> R_pitch{};        // required
  // AimPlanner ctor 独有 3 个字段
  double armor_hysteresis{};            // required（仅 hero）
  double omega_threshold{};             // required（仅 hero；与 Tracker.omega_threshold 同名不同语义）
  double window_angle{};                // required（deg, 模块 / 57.3，仅 hero）
};

// 来源：yaml["Aimer"]
// 使用：aimer::Aimer 构造
//
// 注意：yaw_offset / pitch_offset / comming_angle / leaving_angle 是 deg，
//       模块 / 57.3。注意拼写 "comming_angle" 不是 "coming_angle"。
//       left_yaw_offset / right_yaw_offset 已于 2026-04-30 删除（audit §5.1.b §5）。
struct AimerConfig
{
  double yaw_offset{};                  // required（deg）
  double pitch_offset{};                // required（deg）
  double comming_angle{};               // required（deg）
  double leaving_angle{};               // required（deg）
  double high_speed_delay_time{};       // required
  double low_speed_delay_time{};        // required
  double decision_speed{};              // required
};

// 来源：yaml["Shooter"]
// 使用：shooter::Shooter 构造
struct ShooterConfig
{
  double first_tolerance{};   // required（deg, 模块 / 57.3）
  double second_tolerance{};  // required（deg, 模块 / 57.3）
  double judge_distance{};    // required
  bool auto_fire{};           // required
};

// ===================================================================================
// IO（io::*）
// ===================================================================================

// 来源：yaml["Gimbal"]
// 使用：io::Gimbal 构造
//
// 注意：baud 在 Gimbal 实现里硬编码 115200（启动日志带 (HARDCODED) 标注），
//       不进 SubConfig。q_calib 整组可缺，缺则模块用 identity 并 warn。
struct GimbalConfig
{
  std::string com_port{};                              // required
  int baud = 115200;                                   // 串口波特率，可缺默认 115200(与下位机握手，两端须一致)
  std::optional<Eigen::Quaterniond> q_calib;           // 整组可缺；存在则 w/x/y/z 四子键 required
  // 图像<->IMU 相对时间偏移 Δt（秒），可缺，默认 0。查询曝光时刻姿态时用
  // q_for_image(t) = q(t - image_imu_offset)。由 measure_image_imu_offset.py 标定。
  double image_imu_offset{0.0};
  // 串口协议模式："legacy"（默认，42B RX / 28B TX，100% 兼容现有下位机）或 "crc16"（尾字节前附加 2B 小端 CRC16）
  std::string protocol_mode{"legacy"};
  // 建连后（曾收到有效帧）持续静默触发主动重连的超时秒数（0 表示禁用，避免未上电/桌面模式重连风暴）
  double rx_silence_reconnect_sec{2.0};
  // 无目标或状态过期时发送 mode=0 安全停控心跳帧的频率 (Hz)，0 表示禁用空闲心跳
  double tx_heartbeat_hz{20.0};
};

// 来源：yaml["DM_IMU"]（1.D 已真嵌套）
// 使用：io::DmImu 构造
//
// 注意：模块用 publish_rate 算 interval_ms = clamp(round(1000/rate), 1, 100)。
struct DmImuConfig
{
  std::string imu_com_port{};   // required
  int baud = 921600;
  int publish_rate = 333;
};

// 来源：复用 yaml["Gimbal"] 段（lower_sentry 不引入独立 Sentry 段，
//       决策见 DECISIONS 2026-05-12）
// 使用：io::Sentry 构造
//
// 字段含义同 GimbalConfig。baud 同样硬编码 115200。
struct SentryConfig
{
  std::string com_port{};                              // required
  int baud = 115200;                                   // 同 GimbalConfig，串口波特率，默认 115200
  std::optional<Eigen::Quaterniond> q_calib;           // 整组可缺
  double image_imu_offset{0.0};                        // 同 GimbalConfig，图像<->IMU 偏移 Δt(秒)
};

// 来源：yaml["lower_Dart"]（1.D 已真嵌套）
// 使用：io::Dart 构造
//
// 注意：baud 同样硬编码 115200。
struct DartConfig
{
  std::string com_port{};   // required
};

// ===================================================================================
// auto_base
// ===================================================================================

// 来源：yaml["Base_Hit"]
// 使用：auto_base::OpenvinoInfer 构造（由 auto_base::Detector 外壳透传）
//
// 注意：Openvino_Deveice 已于 2026-04-30 重命名为 device（audit §5.1.b §6）。
//       input_width / input_height 来自模型 shape，不进 SubConfig。
struct OpenvinoInferConfig
{
  std::string Openvino_XML{};        // required
  std::string device = "CPU";
  float score_threshold = 0.5f;
  float nms_threshold = 0.45f;
};

// 来源：yaml["Base_Hit"] 整段
// 使用：auto_base::Detector 外壳分发给 OpenvinoInfer
struct BaseHitConfig
{
  OpenvinoInferConfig openvino{};
};

// 来源：yaml["LightTracker"]
// 使用：auto_base::LightTracker 构造
struct LightTrackerConfig
{
  int min_detect_count{};       // required
  int max_temp_lost_count{};    // required
};

// 来源：yaml["LightAimer"]
// 使用：auto_base::LightAimer 构造
//
// 注意：begin_x / base_offset / offsets 三字段都用 IsDefined 守卫 + warn 缺失。
//       offsets 是 map<int, double> 遍历未知 key 集合（key 是飞镖编号 1..4）。
struct LightAimerConfig
{
  double begin_x = 0.0;
  double base_offset = 0.0;
  std::map<int, double> offsets{};
};

// ===================================================================================
// utils
// ===================================================================================

// 来源：yaml["Video"]（1.D 已真嵌套）
// 使用：utils::Video 构造
struct VideoConfig
{
  std::string video_path{};   // required
};

// ===================================================================================
// 顶层 AppConfig
// ===================================================================================

struct AppConfig
{
  CameraConfig camera{};
  DetectorConfig detector{};
  SolverConfig solver{};
  TrackerConfig tracker{};
  PlannerConfig planner{};
  AimPlannerConfig aim_planner{};
  AimerConfig aimer{};
  ShooterConfig shooter{};
  GimbalConfig gimbal{};
  DmImuConfig dm_imu{};
  SentryConfig sentry{};
  DartConfig dart{};
  BaseHitConfig base_hit{};
  LightTrackerConfig light_tracker{};
  LightAimerConfig light_aimer{};
  VideoConfig video{};

  // 元信息（迁移自 1.B.1 沉淀的 log_config_file_info）
  // 由 AppConfig::load 填充；模块层若需打印 yaml 来源信息可读这些字段。
  std::string source_path{};
  std::uintmax_t source_file_size = 0;
  std::int64_t source_last_write_raw = 0;

  // 工厂：成功返回 AppConfig，失败 exit(1)（与现有 utils::load 行为一致）。
  // 内部只 YAML::LoadFile 一次，按 SubConfig 逐段填充。
  static AppConfig load(const std::string & yaml_path);
};

}  // namespace app_config
