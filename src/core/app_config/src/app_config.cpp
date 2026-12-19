// ===================================================================================
// app_config.cpp
//
// Sprint 1.C 引入：AppConfig::load 实现。
//
// 内部一次 YAML::LoadFile（走 utils::load，失败 exit(1)）拿到 root Node，
// 按 SubConfig 逐段填充。每段 from_yaml-style 函数贴着原模块 yaml 读取语义：
//
//   - required 字段：utils::read<T>(node, key) 无默认重载，缺崩 exit(1)
//   - 可选字段：utils::read<T>(node, key, default) 三参数重载
//   - 整组可缺嵌套段：IsDefined 守卫
//   - 条件读取（CalibParam / Solver.coord_converter 下 rotation_matrix_* / t_camera_to_gimbal 等）：
//     与原模块相同的 if(node[key]) 守卫
//
// 不在 AppConfig::load 内部打模块级启动日志（[Gimbal]/[Planner]/... 这些日志
// 是模块构造时的事，Phase 1~5 改造后由各模块自行打印）。本文件只打
// AppConfig 级别的加载诊断（来源文件路径 / 大小 / mtime）。
// ===================================================================================
#include "app_config/app_config.hpp"
#include "app_config/validator.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <unordered_set>

#include <yaml-cpp/yaml.h>

#include "logger.hpp"
#include "yaml.hpp"

namespace app_config
{
namespace
{

// ---------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------

// 与 PnPSolver / CoordConverter / YawOptimizer 内部一致：
// CalibParam.INTRI.Camera[0].value.{ptr_wrapper.data 或 直接 value 节点}。
// 返回最终承载相机参数（focal_length / principal_point / disto_param）的 Node；
// 若上层 Camera 节点缺失，返回 invalid Node。
YAML::Node camera_intri_data_node(const YAML::Node & root)
{
  if (!root["CalibParam"] || !root["CalibParam"]["INTRI"] ||
      !root["CalibParam"]["INTRI"]["Camera"]) {
    return YAML::Node{};
  }
  const auto camera_node = root["CalibParam"]["INTRI"]["Camera"][0]["value"];
  if (camera_node["ptr_wrapper"] && camera_node["ptr_wrapper"]["data"]) {
    return camera_node["ptr_wrapper"]["data"];
  }
  return camera_node;
}

// ---------------------------------------------------------------------------------
// Camera
// ---------------------------------------------------------------------------------

void load_camera(CameraConfig & out, const YAML::Node & root)
{
  if (!root["camera"]) {
    utils::logger()->error("[AppConfig] camera section missing (camera.lens is required)");
    std::exit(1);
  }
  const auto camera_yaml = root["camera"];

  // lens 是 1.C.3 Phase 1 新增 required 字段，不给默认值，避免静默选错内参。
  out.lens = utils::read<std::string>(camera_yaml, "lens");

  // type 条件读 + 默认 hik（同 camera.cpp:45 的 .as<string>("hik")）。
  out.type = utils::read<std::string>(camera_yaml, "type", out.type);

  const auto params = camera_yaml["parameters"];
  if (!params) return;

  // 按 type 条件填充：与原代码"按 type 选择性 new"等价。
  // type=hik：HikCamera::load_config 全 required（裸 .as<T>()）。
  // type=mindvision：Camera 外壳读时全部 .as<T>(default)。
  if (out.type == "hik") {
    out.hik.exposure_ms = params["exposure_ms"].as<double>();
    out.hik.gain = params["gain"].as<double>();
    out.hik.fps = params["fps"].as<double>();
    out.hik.target_width = params["target_width"].as<int>();
    out.hik.target_height = params["target_height"].as<int>();
    out.hik.image_topic = params["image_topic"].as<std::string>();
    out.hik.hardware_roi =
      params["hardware_roi"] ? params["hardware_roi"].as<bool>() : out.hik.hardware_roi;
  } else if (out.type == "mindvision") {
    out.mindvision.exposure_ms =
      params["exposure_ms"] ? params["exposure_ms"].as<double>() : out.mindvision.exposure_ms;
    out.mindvision.gamma =
      params["gamma"] ? params["gamma"].as<double>() : out.mindvision.gamma;
    out.mindvision.vid_pid =
      params["vid_pid"] ? params["vid_pid"].as<std::string>() : out.mindvision.vid_pid;
  }
  // 其他 type 值：原代码会 cerr "Unsupported camera type" 但不退出；这里我们也不退出。
}

// ---------------------------------------------------------------------------------
// Detector / Classifier / Traditional
// ---------------------------------------------------------------------------------

void load_detector_yolov5(DetectorYOLOv5Config & out, const YAML::Node & yolo_yaml)
{
  out.yolov5_model_path = yolo_yaml["yolov5_model_path"].as<std::string>();
  out.device = yolo_yaml["device"].as<std::string>();
  out.min_confidence = yolo_yaml["min_confidence"].as<double>();
  out.score_threshold = yolo_yaml["score_threshold"].as<float>(out.score_threshold);
  out.nms_threshold = yolo_yaml["nms_threshold"].as<float>(out.nms_threshold);
  out.use_traditional = yolo_yaml["use_traditional"].as<bool>(out.use_traditional);
}

void load_detector_yolo11(DetectorYOLO11Config & out, const YAML::Node & yolo_yaml)
{
  out.yolo11_model_path = yolo_yaml["yolo11_model_path"].as<std::string>();
  out.device = yolo_yaml["device"].as<std::string>(out.device);
  out.min_confidence = yolo_yaml["min_confidence"].as<double>(out.min_confidence);
  out.score_threshold = yolo_yaml["score_threshold"].as<float>(out.score_threshold);
  out.nms_threshold = yolo_yaml["nms_threshold"].as<float>(out.nms_threshold);
  if (yolo_yaml["enemy_color"]) {
    out.enemy_color = yolo_yaml["enemy_color"].as<std::string>();
  }
}

void load_detector_traditional(DetectorTraditionalConfig & out, const YAML::Node & traditional_yaml)
{
  // Traditional_Detector 9 个几何字段 required；缺段/缺字段保持裸读失败。
  out.threshold = traditional_yaml["threshold"].as<double>();
  out.max_angle_error = traditional_yaml["max_angle_error"].as<double>();
  out.min_lightbar_ratio = traditional_yaml["min_lightbar_ratio"].as<double>();
  out.max_lightbar_ratio = traditional_yaml["max_lightbar_ratio"].as<double>();
  out.min_lightbar_length = traditional_yaml["min_lightbar_length"].as<double>();
  out.min_armor_ratio = traditional_yaml["min_armor_ratio"].as<double>();
  out.max_armor_ratio = traditional_yaml["max_armor_ratio"].as<double>();
  out.max_side_ratio = traditional_yaml["max_side_ratio"].as<double>();
  out.max_rectangular_error = traditional_yaml["max_rectangular_error"].as<double>();
  out.enable_pca_subpixel = traditional_yaml["enable_pca_subpixel"]
                              ? traditional_yaml["enable_pca_subpixel"].as<bool>()
                              : out.enable_pca_subpixel;
}

void load_classifier(ClassifierConfig & out, const YAML::Node & classifier_yaml)
{
  out.classify_model = classifier_yaml["classify_model"].as<std::string>();
  out.min_confidence = classifier_yaml["min_confidence"].as<double>();
}

void load_detector(DetectorConfig & out, const YAML::Node & root)
{
  // detect_node.cpp:14 条件读 + 默认 yolo11
  if (root["yolo"] && root["yolo"]["yolo_name"]) {
    out.yolo_name = root["yolo"]["yolo_name"].as<std::string>();
  }

  // 按 yolo_name 条件填充。规则：与原代码"按 yolo_name 选择性 new"等价。
  if (out.yolo_name == "yolov5" && root["yolo"]) {
    load_detector_yolov5(out.yolov5, root["yolo"]);
    // YOLOv5 内部 new Traditional_Detector + Classifier，所以这两段也必须填。
    load_detector_traditional(out.traditional, root["Traditional_Detector"]);
    load_classifier(out.classifier, root["Classifier"]);
  } else if (out.yolo_name == "yolo11" && root["yolo"]) {
    load_detector_yolo11(out.yolo11, root["yolo"]);
    // YOLO11 不嵌套 Traditional/Classifier，但 SubConfig 仍预留默认值。
  }
}

// ---------------------------------------------------------------------------------
// Solver / PnP / CoordConverter / YawOptimizer
// ---------------------------------------------------------------------------------

void load_camera_intri(
  CameraIntriConfig & out,
  const YAML::Node & data_node,
  const YAML::Node & selected_profile)
{
  out.focal_length = utils::read<std::vector<double>>(selected_profile, "focal_length");
  out.principal_point = utils::read<std::vector<double>>(selected_profile, "principal_point");
  out.disto_param.clear();
  if (selected_profile["disto_param"]) {
    out.disto_param = selected_profile["disto_param"].as<std::vector<double>>();
  }

  // 分辨率元数据：优先读取 profiles.<lens>.img_width/height，缺失时回退顶层 data.img_width/height。
  const bool has_profile_w = static_cast<bool>(selected_profile["img_width"]);
  const bool has_profile_h = static_cast<bool>(selected_profile["img_height"]);
  const bool has_data_w = static_cast<bool>(data_node["img_width"]);
  const bool has_data_h = static_cast<bool>(data_node["img_height"]);

  out.has_img_size = has_profile_w || has_profile_h || has_data_w || has_data_h;
  out.img_width = 0;
  out.img_height = 0;
  if (has_profile_w) {
    out.img_width = selected_profile["img_width"].as<int>();
  } else if (has_data_w) {
    out.img_width = data_node["img_width"].as<int>();
  }
  if (has_profile_h) {
    out.img_height = selected_profile["img_height"].as<int>();
  } else if (has_data_h) {
    out.img_height = data_node["img_height"].as<int>();
  }

  out.uncalibrated = selected_profile["uncalibrated"]
                       ? selected_profile["uncalibrated"].as<bool>()
                       : false;
}

void load_coord_converter_non_intri(CoordConverterConfig & out, const YAML::Node & root)
{
  // rotation_matrix_camera_to_gimbal / _gimbal_to_imu / t_camera_to_gimbal：
  // 在 Solver.coord_converter 守卫下读。
  // rotation_matrix_* 守卫内若 .data 字段缺会抛——保持与 coord_converter.cpp:326 行为：守卫存在但内部裸读。
  // SubConfig 加载阶段统一为 IsDefined 守卫（保护性更高），消费侧若需"裸抛"语义自行判断。
  if (root["Solver"] && root["Solver"]["coord_converter"]) {
    const auto cc = root["Solver"]["coord_converter"];
    if (cc["rotation_matrix_camera_to_gimbal"] &&
        cc["rotation_matrix_camera_to_gimbal"]["data"]) {
      out.rotation_matrix_camera_to_gimbal =
        cc["rotation_matrix_camera_to_gimbal"]["data"].as<std::vector<double>>();
    }
    if (cc["rotation_matrix_gimbal_to_imu"] &&
        cc["rotation_matrix_gimbal_to_imu"]["data"]) {
      out.rotation_matrix_gimbal_to_imu =
        cc["rotation_matrix_gimbal_to_imu"]["data"].as<std::vector<double>>();
    }
    if (cc["t_camera_to_gimbal"]) {
      out.t_camera_to_gimbal = cc["t_camera_to_gimbal"].as<std::vector<double>>();
    }
  }
}

void load_solver(SolverConfig & out, const YAML::Node & root, const std::string & lens)
{
  const auto data = camera_intri_data_node(root);
  if (!data) {
    utils::logger()->error(
      "[AppConfig] CalibParam.INTRI.Camera[0].value.ptr_wrapper.data missing "
      "(camera.lens='{}')",
      lens);
    std::exit(1);
  }

  const auto profiles = data["profiles"];
  if (!profiles) {
    utils::logger()->error(
      "[AppConfig] CalibParam.INTRI.Camera[0].value.ptr_wrapper.data.profiles missing "
      "(camera.lens='{}')",
      lens);
    std::exit(1);
  }

  const auto selected_profile = profiles[lens];
  if (!selected_profile) {
    utils::logger()->error(
      "[AppConfig] CalibParam.INTRI.Camera[0].value.ptr_wrapper.data.profiles['{}'] missing",
      lens);
    std::exit(1);
  }

  load_camera_intri(out.camera_intri, data, selected_profile);
  load_coord_converter_non_intri(out.coord_converter, root);
}

// ---------------------------------------------------------------------------------
// Tracker
// ---------------------------------------------------------------------------------

void load_tracker(TrackerConfig & out, const YAML::Node & root)
{
  const auto tr = root["Tracker"];
  if (!tr) return;
  out.enemy_color = tr["enemy_color"].as<std::string>();
  out.min_detect_count = tr["min_detect_count"].as<int>();
  out.max_temp_lost_count = tr["max_temp_lost_count"].as<int>();
  out.outpost_max_temp_lost_count = tr["outpost_max_temp_lost_count"].as<int>();
  out.outpost_min_detect_count = tr["outpost_min_detect_count"].as<int>();
  out.outpost_detect_fail_tolerance = tr["outpost_detect_fail_tolerance"].as<int>();
  out.single_plate_threshold = tr["single_plate_threshold"].as<int>(out.single_plate_threshold);
  out.omega_threshold = tr["omega_threshold"].as<double>(out.omega_threshold);
  out.single_plate_debug = tr["single_plate_debug"].as<bool>(out.single_plate_debug);
  out.use_uv_observation = tr["use_uv_observation"].as<bool>(out.use_uv_observation);
  out.uv_pixel_std = tr["uv_pixel_std"].as<double>(out.uv_pixel_std);
  out.radius_min = tr["radius_min"].as<double>(out.radius_min);
  out.radius_max = tr["radius_max"].as<double>(out.radius_max);
  out.uv_jacobian_analytic = tr["uv_jacobian_analytic"].as<bool>(out.uv_jacobian_analytic);
  out.dual_model_enabled = tr["dual_model_enabled"].as<bool>(out.dual_model_enabled);
  out.model_switch_low_omega =
    tr["model_switch_low_omega"].as<double>(out.model_switch_low_omega);
  out.model_switch_high_omega =
    tr["model_switch_high_omega"].as<double>(out.model_switch_high_omega);
  out.model_switch_debounce_frames =
    tr["model_switch_debounce_frames"].as<int>(out.model_switch_debounce_frames);
  out.model_switch_cooldown_frames =
    tr["model_switch_cooldown_frames"].as<int>(out.model_switch_cooldown_frames);
  out.inactive_resync_interval_frames =
    tr["inactive_resync_interval_frames"].as<int>(out.inactive_resync_interval_frames);
  out.inactive_max_stale_frames =
    tr["inactive_max_stale_frames"].as<int>(out.inactive_max_stale_frames);
  out.vehicle_model_min_confidence =
    tr["vehicle_model_min_confidence"].as<double>(out.vehicle_model_min_confidence);
  out.armor_model_min_confidence =
    tr["armor_model_min_confidence"].as<double>(out.armor_model_min_confidence);
  out.vehicle_nis_fail_rate_threshold =
    tr["vehicle_nis_fail_rate_threshold"].as<double>(out.vehicle_nis_fail_rate_threshold);
  out.armor_nis_fail_rate_threshold =
    tr["armor_nis_fail_rate_threshold"].as<double>(out.armor_nis_fail_rate_threshold);
  out.switch_max_xy_jump = tr["switch_max_xy_jump"].as<double>(out.switch_max_xy_jump);
  out.switch_max_yaw_jump = tr["switch_max_yaw_jump"].as<double>(out.switch_max_yaw_jump);
  out.switch_blend_frames = tr["switch_blend_frames"].as<int>(out.switch_blend_frames);
  out.single_observation_time = tr["single_observation_time"].as<double>(out.single_observation_time);
  out.model_switch_debounce_time = tr["model_switch_debounce_time"].as<double>(out.model_switch_debounce_time);
  out.model_switch_cooldown_time = tr["model_switch_cooldown_time"].as<double>(out.model_switch_cooldown_time);
  out.switch_blend_time = tr["switch_blend_time"].as<double>(out.switch_blend_time);
  out.switch_max_z_jump = tr["switch_max_z_jump"].as<double>(out.switch_max_z_jump);
  out.switch_max_aim_jump = tr["switch_max_aim_jump"].as<double>(out.switch_max_aim_jump);
  out.q_h = tr["q_h"].as<double>(out.q_h);
  out.max_var_h = tr["max_var_h"].as<double>(out.max_var_h);
  out.unobs_timeout = tr["unobs_timeout"].as<double>(out.unobs_timeout);
  out.geom_var_threshold = tr["geom_var_threshold"].as<double>(out.geom_var_threshold);
  out.radius_margin = tr["radius_margin"].as<double>(out.radius_margin);
  out.vehicle_nis_warn_rate = tr["vehicle_nis_warn_rate"].as<double>(out.vehicle_nis_warn_rate);
  out.single_assoc_max_xy = tr["single_assoc_max_xy"].as<double>(out.single_assoc_max_xy);
  out.single_assoc_max_yaw = tr["single_assoc_max_yaw"].as<double>(out.single_assoc_max_yaw);
}

// ---------------------------------------------------------------------------------
// Planner / AimPlanner
// ---------------------------------------------------------------------------------

void load_planner(PlannerConfig & out, const YAML::Node & root)
{
  if (!root["Planner"]) return;
  const auto pl = root["Planner"];
  out.yaw_offset = utils::read<double>(pl, "yaw_offset");
  out.pitch_offset = utils::read<double>(pl, "pitch_offset");
  out.fire_thresh = utils::read<double>(pl, "fire_thresh");
  out.decision_speed = utils::read<double>(pl, "decision_speed");
  out.high_speed_delay_time = utils::read<double>(pl, "high_speed_delay_time");
  out.low_speed_delay_time = utils::read<double>(pl, "low_speed_delay_time");
  out.shoot_delay = utils::read<double>(pl, "shoot_delay", 0.0);
  out.air_drag_k = pl["air_drag_k"].as<double>(out.air_drag_k);
  out.bullet_speed_min = pl["bullet_speed_min"].as<double>(out.bullet_speed_min);
  out.bullet_speed_max = pl["bullet_speed_max"].as<double>(out.bullet_speed_max);
  out.bullet_speed_default = pl["bullet_speed_default"].as<double>(out.bullet_speed_default);
  out.bullet_speed_lpf_alpha = pl["bullet_speed_lpf_alpha"].as<double>(out.bullet_speed_lpf_alpha);
  out.max_track_spin_omega = pl["max_track_spin_omega"].as<double>(out.max_track_spin_omega);
  out.max_yaw_vel = pl["max_yaw_vel"].as<double>(out.max_yaw_vel);
  out.max_pitch_vel = pl["max_pitch_vel"].as<double>(out.max_pitch_vel);
  out.vel_ff_ramp_time = pl["vel_ff_ramp_time"].as<double>(out.vel_ff_ramp_time);
  out.plate_switch_margin = pl["plate_switch_margin"].as<double>(out.plate_switch_margin);
  out.plate_switch_hold_time = pl["plate_switch_hold_time"].as<double>(out.plate_switch_hold_time);
  out.max_fire_aim_jump = pl["max_fire_aim_jump"].as<double>(out.max_fire_aim_jump);
  out.max_yaw_acc = utils::read<double>(pl, "max_yaw_acc");
  out.Q_yaw = utils::read<std::vector<double>>(pl, "Q_yaw");
  out.R_yaw = utils::read<std::vector<double>>(pl, "R_yaw");
  out.max_pitch_acc = utils::read<double>(pl, "max_pitch_acc");
  out.Q_pitch = utils::read<std::vector<double>>(pl, "Q_pitch");
  out.R_pitch = utils::read<std::vector<double>>(pl, "R_pitch");
}

void load_aim_planner(AimPlannerConfig & out, const YAML::Node & root)
{
  // AimPlanner 在 hero.yaml 才有 armor_hysteresis / omega_threshold / window_angle 三字段；
  // 其余 12 字段同 Planner。为避免非 hero yaml 加载 AimPlanner 时 required 缺崩，
  // 整段读取用 IsDefined 守卫：缺三字段则跳过整段 AimPlanner 填充（其他 SubConfig 仍正常）。
  if (!root["Planner"]) return;
  const auto pl = root["Planner"];
  if (!pl["armor_hysteresis"] || !pl["omega_threshold"] || !pl["window_angle"]) {
    return;  // 非 hero 兵种 yaml：AimPlanner SubConfig 不填充，沿用默认 0 值
  }
  out.yaw_offset = utils::read<double>(pl, "yaw_offset");
  out.pitch_offset = utils::read<double>(pl, "pitch_offset");
  out.fire_thresh = utils::read<double>(pl, "fire_thresh");
  out.decision_speed = utils::read<double>(pl, "decision_speed");
  out.high_speed_delay_time = utils::read<double>(pl, "high_speed_delay_time");
  out.low_speed_delay_time = utils::read<double>(pl, "low_speed_delay_time");
  out.max_yaw_acc = utils::read<double>(pl, "max_yaw_acc");
  out.Q_yaw = utils::read<std::vector<double>>(pl, "Q_yaw");
  out.R_yaw = utils::read<std::vector<double>>(pl, "R_yaw");
  out.max_pitch_acc = utils::read<double>(pl, "max_pitch_acc");
  out.Q_pitch = utils::read<std::vector<double>>(pl, "Q_pitch");
  out.R_pitch = utils::read<std::vector<double>>(pl, "R_pitch");
  out.armor_hysteresis = utils::read<double>(pl, "armor_hysteresis");
  out.omega_threshold = utils::read<double>(pl, "omega_threshold");
  out.window_angle = utils::read<double>(pl, "window_angle");
}

// ---------------------------------------------------------------------------------
// Aimer / Shooter
// ---------------------------------------------------------------------------------

void load_aimer(AimerConfig & out, const YAML::Node & root)
{
  if (!root["Aimer"]) return;
  const auto ai = root["Aimer"];
  out.yaw_offset = ai["yaw_offset"].as<double>();
  out.pitch_offset = ai["pitch_offset"].as<double>();
  out.comming_angle = ai["comming_angle"].as<double>();
  out.leaving_angle = ai["leaving_angle"].as<double>();
  out.high_speed_delay_time = ai["high_speed_delay_time"].as<double>();
  out.low_speed_delay_time = ai["low_speed_delay_time"].as<double>();
  out.decision_speed = ai["decision_speed"].as<double>();
}

void load_shooter(ShooterConfig & out, const YAML::Node & root)
{
  if (!root["Shooter"]) return;
  const auto sh = root["Shooter"];
  out.first_tolerance = sh["first_tolerance"].as<double>();
  out.second_tolerance = sh["second_tolerance"].as<double>();
  out.judge_distance = sh["judge_distance"].as<double>();
  out.auto_fire = sh["auto_fire"].as<bool>();
}

// ---------------------------------------------------------------------------------
// IO
// ---------------------------------------------------------------------------------

// 通用：从 yaml["Gimbal"] 段读 com_port + 可选 q_calib（Gimbal / Sentry 复用）。
void load_gimbal_like(
  std::string & com_port_out,
  int & baud_out,
  std::optional<Eigen::Quaterniond> & q_calib_out,
  double & image_imu_offset_out,
  const YAML::Node & gimbal_yaml)
{
  com_port_out = utils::read<std::string>(gimbal_yaml, "com_port");

  // 串口波特率：可缺，默认保留结构体初值 115200（与下位机握手，两端须一致）。
  baud_out = utils::read<int>(gimbal_yaml, "baud", baud_out);

  // 图像<->IMU 偏移 Δt(秒)：可缺，默认保留结构体初值 0.0。
  image_imu_offset_out =
    utils::read<double>(gimbal_yaml, "image_imu_offset", image_imu_offset_out);

  // 与 gimbal.cpp:19 一致：if (q_calib_node) 即 IsDefined。
  // 存在则 w/x/y/z 子键 required（.as<double>() 缺则抛），与原行为一致。
  if (gimbal_yaml["q_calib"]) {
    const auto qc = gimbal_yaml["q_calib"];
    const double w = qc["w"].as<double>();
    const double x = qc["x"].as<double>();
    const double y = qc["y"].as<double>();
    const double z = qc["z"].as<double>();
    q_calib_out = Eigen::Quaterniond(w, x, y, z).normalized();
  }
  // 整组缺：保留 nullopt；消费侧改造时按 .has_value() 选 identity。
}

void load_gimbal(GimbalConfig & out, const YAML::Node & root)
{
  if (!root["Gimbal"]) return;
  const auto gm = root["Gimbal"];
  load_gimbal_like(out.com_port, out.baud, out.q_calib, out.image_imu_offset, gm);
  out.protocol_mode = utils::read<std::string>(gm, "protocol_mode", out.protocol_mode);
  out.rx_silence_reconnect_sec =
    utils::read<double>(gm, "rx_silence_reconnect_sec", out.rx_silence_reconnect_sec);
  out.tx_heartbeat_hz = utils::read<double>(gm, "tx_heartbeat_hz", out.tx_heartbeat_hz);
}

void load_dm_imu(DmImuConfig & out, const YAML::Node & root)
{
  if (!root["DM_IMU"]) return;
  const auto dm = root["DM_IMU"];
  out.imu_com_port = utils::read<std::string>(dm, "imu_com_port");
  out.baud = utils::read<int>(dm, "baud", out.baud);
  out.publish_rate = utils::read<int>(dm, "publish_rate", out.publish_rate);
}

void load_sentry(SentryConfig & out, const YAML::Node & root)
{
  // Sentry 复用 yaml["Gimbal"] 段（DECISIONS 2026-05-12）。
  if (!root["Gimbal"]) return;
  load_gimbal_like(out.com_port, out.baud, out.q_calib, out.image_imu_offset, root["Gimbal"]);
}

void load_dart(DartConfig & out, const YAML::Node & root)
{
  if (!root["lower_Dart"]) return;
  out.com_port = utils::read<std::string>(root["lower_Dart"], "com_port");
}

// ---------------------------------------------------------------------------------
// auto_base
// ---------------------------------------------------------------------------------

void load_openvino_infer(OpenvinoInferConfig & out, const YAML::Node & base_hit)
{
  out.Openvino_XML = base_hit["Openvino_XML"].as<std::string>();
  out.device = base_hit["device"].as<std::string>(out.device);
  out.score_threshold = base_hit["score_threshold"].as<float>(out.score_threshold);
  out.nms_threshold = base_hit["nms_threshold"].as<float>(out.nms_threshold);
}

void load_base_hit(BaseHitConfig & out, const YAML::Node & root)
{
  if (!root["Base_Hit"]) return;
  load_openvino_infer(out.openvino, root["Base_Hit"]);
}

void load_light_tracker(LightTrackerConfig & out, const YAML::Node & root)
{
  if (!root["LightTracker"]) return;
  const auto lt = root["LightTracker"];
  out.min_detect_count = lt["min_detect_count"].as<int>();
  out.max_temp_lost_count = lt["max_temp_lost_count"].as<int>();
}

void load_light_aimer(LightAimerConfig & out, const YAML::Node & root)
{
  if (!root["LightAimer"]) return;
  const auto la = root["LightAimer"];
  if (la["begin_x"].IsDefined()) out.begin_x = la["begin_x"].as<double>();
  if (la["base_offset"].IsDefined()) out.base_offset = la["base_offset"].as<double>();
  if (la["offsets"].IsDefined()) {
    for (auto it = la["offsets"].begin(); it != la["offsets"].end(); ++it) {
      const int number = std::stoi(it->first.as<std::string>());
      out.offsets[number] = it->second.as<double>();
    }
  }
}

// ---------------------------------------------------------------------------------
// utils
// ---------------------------------------------------------------------------------

void load_video(VideoConfig & out, const YAML::Node & root)
{
  if (!root["Video"]) return;
  out.video_path = root["Video"]["video_path"].as<std::string>();
}

// ---------------------------------------------------------------------------------
// 元信息（迁移自 1.B.1 沉淀的 log_config_file_info）
// ---------------------------------------------------------------------------------

void fill_source_metadata(AppConfig & cfg, const std::string & yaml_path)
{
  try {
    const auto absolute_path = std::filesystem::absolute(yaml_path);
    cfg.source_path = absolute_path.string();
    cfg.source_file_size = static_cast<std::uintmax_t>(std::filesystem::file_size(absolute_path));
    cfg.source_last_write_raw =
      std::filesystem::last_write_time(absolute_path).time_since_epoch().count();
  } catch (const std::exception & e) {
    utils::logger()->warn("[AppConfig] source metadata unavailable: {}", e.what());
  }
}

// ---------------------------------------------------------------------------------
// 分层合并 (extends:) 与未知键检测
// ---------------------------------------------------------------------------------

YAML::Node deep_merge_nodes(const YAML::Node & base, const YAML::Node & overlay)
{
  if (!overlay.IsDefined() || overlay.IsNull()) {
    return YAML::Clone(base);
  }
  if (!base.IsDefined() || base.IsNull()) {
    return YAML::Clone(overlay);
  }
  if (!base.IsMap() || !overlay.IsMap()) {
    return YAML::Clone(overlay);
  }
  YAML::Node merged = YAML::Clone(base);
  for (auto it = overlay.begin(); it != overlay.end(); ++it) {
    if (!it->first.IsScalar()) {
      throw std::runtime_error("Non-scalar YAML map key encountered during deep merge");
    }
    const std::string key = it->first.as<std::string>();
    const YAML::Node & ov = it->second;
    // 子文件把某节全注释留空（Null）时保留父层既有配置，防止静默擦除父段或触发 Null 节点异常
    if (ov.IsNull()) {
      if (!merged[key]) {
        merged[key] = YAML::Clone(ov);
      }
      continue;
    }
    if (merged[key] && merged[key].IsMap() && ov.IsMap()) {
      merged[key] = deep_merge_nodes(merged[key], ov);
    } else {
      merged[key] = YAML::Clone(ov);
    }
  }
  return merged;
}

constexpr int kMaxExtendsDepth = 32;

// 两阶段拓扑收集：DFS 后序遍历收集唯一 (canon_path -> 剥离 extends 后的自有 Map)，
// 既通过 visiting 拦截循环继承，又通过 visited 对菱形祖先去重（严格按 [base, left, right, child]
// 合并一次，避免 right 携带的 base 重复覆写 left 的显式改动，同时消除 DAG 指数级重复读盘）。
void collect_yaml_layers_dfs(
  const std::filesystem::path & path,
  int depth,
  std::vector<std::filesystem::path> & visiting,
  std::unordered_set<std::string> & visited,
  std::vector<YAML::Node> & ordered_layers)
{
  if (depth > kMaxExtendsDepth) {
    throw std::runtime_error("Exceeded max 'extends' nesting depth at: " + path.string());
  }
  const std::filesystem::path canon = std::filesystem::weakly_canonical(path);
  const std::string canon_str = canon.string();
  for (const auto & active : visiting) {
    if (active == canon) {
      throw std::runtime_error("Circular 'extends' detected at: " + canon_str);
    }
  }
  if (visited.find(canon_str) != visited.end()) {
    return;
  }
  if (!std::filesystem::is_regular_file(canon)) {
    throw std::runtime_error("Config regular file not found: " + canon_str);
  }

  visiting.push_back(canon);
  YAML::Node current;
  try {
    current = YAML::LoadFile(canon_str);
  } catch (const std::exception & e) {
    visiting.pop_back();
    throw std::runtime_error("Failed to parse YAML '" + canon_str + "': " + e.what());
  }

  if (!current.IsDefined() || current.IsNull()) {
    visiting.pop_back();
    visited.insert(canon_str);
    ordered_layers.emplace_back(YAML::NodeType::Map);
    return;
  }
  if (!current.IsMap()) {
    visiting.pop_back();
    throw std::runtime_error("Top-level YAML root must be a map in: " + canon_str);
  }

  if (current["extends"] && !current["extends"].IsNull()) {
    std::vector<std::string> parents;
    if (current["extends"].IsScalar()) {
      parents.push_back(current["extends"].as<std::string>());
    } else if (current["extends"].IsSequence()) {
      for (const auto & item : current["extends"]) {
        if (!item.IsScalar()) {
          visiting.pop_back();
          throw std::runtime_error("Invalid non-scalar entry in 'extends' of: " + canon_str);
        }
        parents.push_back(item.as<std::string>());
      }
    } else {
      visiting.pop_back();
      throw std::runtime_error("'extends' must be a string path or list of paths in: " + canon_str);
    }

    const auto base_dir = canon.parent_path();
    for (const auto & parent_rel : parents) {
      if (parent_rel.empty()) {
        visiting.pop_back();
        throw std::runtime_error("Empty path entry in 'extends' of: " + canon_str);
      }
      std::filesystem::path parent_path(parent_rel);
      if (parent_path.is_relative()) {
        parent_path = base_dir / parent_path;
      }
      collect_yaml_layers_dfs(parent_path, depth + 1, visiting, visited, ordered_layers);
    }
  }

  YAML::Node own_clean = YAML::Clone(current);
  own_clean.remove("extends");
  visiting.pop_back();
  visited.insert(canon_str);
  ordered_layers.push_back(std::move(own_clean));
}

void check_map_keys(
  const YAML::Node & node,
  const std::string & prefix,
  const std::unordered_set<std::string> & allowed,
  std::vector<std::string> & unknown_out)
{
  if (!node || !node.IsMap()) return;
  for (auto it = node.begin(); it != node.end(); ++it) {
    if (!it->first.IsScalar()) continue;
    const std::string key = it->first.as<std::string>();
    if (allowed.find(key) == allowed.end()) {
      unknown_out.push_back(prefix.empty() ? key : (prefix + "." + key));
    }
  }
}

}  // namespace

YAML::Node load_merged_yaml(const std::string & yaml_path)
{
  if (yaml_path.empty()) {
    throw std::runtime_error("Empty config file path");
  }
  std::vector<std::filesystem::path> visiting;
  std::unordered_set<std::string> visited;
  std::vector<YAML::Node> ordered_layers;
  collect_yaml_layers_dfs(std::filesystem::path(yaml_path), 0, visiting, visited, ordered_layers);

  YAML::Node merged(YAML::NodeType::Map);
  for (const auto & layer : ordered_layers) {
    merged = deep_merge_nodes(merged, layer);
  }
  return merged;
}

std::vector<std::string> collect_unknown_keys(const YAML::Node & root)
{
  std::vector<std::string> unknown;
  if (!root || !root.IsMap()) return unknown;

  static const std::unordered_set<std::string> kTopKeys = {
    "extends",
    "camera",
    "yolo",
    "Traditional_Detector",
    "Classifier",
    "CalibParam",
    "Solver",
    "Tracker",
    "Planner",
    "Aimer",
    "Shooter",
    "Gimbal",
    "DM_IMU",
    "lower_Dart",
    "Base_Hit",
    "LightTracker",
    "LightAimer",
    "Video",
    // 历史冻结/外部兼容顶层键（auto_buff / Scan / usb_camera / guide）
    "buff_model",
    "fire_gap_time",
    "predict_time",
    "Scan",
    "pipeline_config",
    "detector_config",
    "guide",
    "usb_camera",
  };
  check_map_keys(root, "", kTopKeys, unknown);

  if (root["camera"] && root["camera"].IsMap()) {
    static const std::unordered_set<std::string> kCameraKeys = {"type", "lens", "parameters"};
    check_map_keys(root["camera"], "camera", kCameraKeys, unknown);
    if (root["camera"]["parameters"] && root["camera"]["parameters"].IsMap()) {
      static const std::unordered_set<std::string> kCameraParamKeys = {
        "exposure_ms", "gain", "fps", "target_width", "target_height",
        "image_topic", "hardware_roi", "gamma", "vid_pid", "debug",
      };
      check_map_keys(root["camera"]["parameters"], "camera.parameters", kCameraParamKeys, unknown);
    }
  }

  if (root["yolo"] && root["yolo"].IsMap()) {
    static const std::unordered_set<std::string> kYoloKeys = {
      "yolo_name", "yolov5_model_path", "yolo11_model_path", "device",
      "min_confidence", "score_threshold", "nms_threshold", "threshold",
      "use_traditional", "enemy_color",
    };
    check_map_keys(root["yolo"], "yolo", kYoloKeys, unknown);
  }

  if (root["Traditional_Detector"] && root["Traditional_Detector"].IsMap()) {
    static const std::unordered_set<std::string> kTradKeys = {
      "threshold", "max_angle_error", "min_lightbar_ratio", "max_lightbar_ratio",
      "min_lightbar_length", "min_armor_ratio", "max_armor_ratio",
      "max_side_ratio", "max_rectangular_error", "enable_pca_subpixel",
    };
    check_map_keys(root["Traditional_Detector"], "Traditional_Detector", kTradKeys, unknown);
  }

  if (root["Classifier"] && root["Classifier"].IsMap()) {
    static const std::unordered_set<std::string> kClsKeys = {"classify_model", "min_confidence"};
    check_map_keys(root["Classifier"], "Classifier", kClsKeys, unknown);
  }

  // 检查 CalibParam 镜头 profile 键，防止把安全锁 uncalibrated 拼错后静默失效
  if (
    root["CalibParam"] && root["CalibParam"].IsMap() &&
    root["CalibParam"]["INTRI"] && root["CalibParam"]["INTRI"].IsMap() &&
    root["CalibParam"]["INTRI"]["Camera"] && root["CalibParam"]["INTRI"]["Camera"].IsSequence() &&
    root["CalibParam"]["INTRI"]["Camera"].size() > 0) {
    const auto cam0 = root["CalibParam"]["INTRI"]["Camera"][0];
    if (
      cam0.IsMap() && cam0["value"] && cam0["value"].IsMap() &&
      cam0["value"]["ptr_wrapper"] && cam0["value"]["ptr_wrapper"].IsMap() &&
      cam0["value"]["ptr_wrapper"]["data"] && cam0["value"]["ptr_wrapper"]["data"].IsMap()) {
      const auto data = cam0["value"]["ptr_wrapper"]["data"];
      if (data["profiles"] && data["profiles"].IsMap()) {
        static const std::unordered_set<std::string> kProfileKeys = {
          "focal_length", "principal_point", "disto_param",
          "img_width", "img_height", "uncalibrated",
        };
        for (auto it = data["profiles"].begin(); it != data["profiles"].end(); ++it) {
          if (!it->first.IsScalar() || !it->second.IsMap()) continue;
          const std::string prof_name = it->first.as<std::string>();
          check_map_keys(it->second, "CalibParam.profiles." + prof_name, kProfileKeys, unknown);
        }
      }
    }
  }

  if (root["Solver"] && root["Solver"].IsMap()) {
    static const std::unordered_set<std::string> kSolverKeys = {"coord_converter"};
    check_map_keys(root["Solver"], "Solver", kSolverKeys, unknown);
    if (root["Solver"]["coord_converter"] && root["Solver"]["coord_converter"].IsMap()) {
      static const std::unordered_set<std::string> kCcKeys = {
        "rotation_matrix_camera_to_gimbal", "rotation_matrix_gimbal_to_imu", "t_camera_to_gimbal",
      };
      check_map_keys(root["Solver"]["coord_converter"], "Solver.coord_converter", kCcKeys, unknown);
    }
  }

  if (root["Tracker"] && root["Tracker"].IsMap()) {
    static const std::unordered_set<std::string> kTrackerKeys = {
      "enemy_color", "min_detect_count", "max_temp_lost_count",
      "outpost_max_temp_lost_count", "outpost_min_detect_count", "outpost_detect_fail_tolerance",
      "single_plate_threshold", "omega_threshold", "dual_model_enabled", "single_plate_debug",
      "model_switch_low_omega", "model_switch_high_omega",
      "model_switch_debounce_frames", "model_switch_cooldown_frames",
      "model_switch_debounce_time", "model_switch_cooldown_time",
      "inactive_resync_interval_frames", "inactive_max_stale_frames",
      "vehicle_model_min_confidence", "armor_model_min_confidence",
      "vehicle_nis_fail_rate_threshold", "armor_nis_fail_rate_threshold",
      "vehicle_nis_warn_rate", "switch_max_xy_jump", "switch_max_yaw_jump",
      "switch_max_z_jump", "switch_max_aim_jump",
      "switch_blend_frames", "switch_blend_time", "single_observation_time",
      "q_h", "max_var_h", "unobs_timeout", "geom_var_threshold", "radius_margin",
      "single_assoc_max_xy", "single_assoc_max_yaw",
      "use_uv_observation", "uv_pixel_std", "radius_min", "radius_max", "uv_jacobian_analytic",
    };
    check_map_keys(root["Tracker"], "Tracker", kTrackerKeys, unknown);
  }

  if (root["Planner"] && root["Planner"].IsMap()) {
    static const std::unordered_set<std::string> kPlannerKeys = {
      "yaw_offset", "pitch_offset", "fire_thresh", "decision_speed",
      "high_speed_delay_time", "low_speed_delay_time", "shoot_delay", "air_drag_k",
      "bullet_speed_min", "bullet_speed_max", "bullet_speed_default", "bullet_speed_lpf_alpha",
      "max_track_spin_omega", "max_yaw_vel", "max_pitch_vel", "vel_ff_ramp_time",
      "plate_switch_margin", "plate_switch_hold_time", "max_fire_aim_jump",
      "max_yaw_acc", "Q_yaw", "R_yaw", "max_pitch_acc", "Q_pitch", "R_pitch",
      // AimPlanner 与历史兼容键
      "armor_hysteresis", "omega_threshold", "window_angle",
      "fly_time_convergence_thresh", "max_fly_time_iterations",
    };
    check_map_keys(root["Planner"], "Planner", kPlannerKeys, unknown);
  }

  if (root["Aimer"] && root["Aimer"].IsMap()) {
    static const std::unordered_set<std::string> kAimerKeys = {
      "yaw_offset", "pitch_offset", "comming_angle", "leaving_angle",
      "high_speed_delay_time", "low_speed_delay_time", "decision_speed",
    };
    check_map_keys(root["Aimer"], "Aimer", kAimerKeys, unknown);
  }

  if (root["Shooter"] && root["Shooter"].IsMap()) {
    static const std::unordered_set<std::string> kShooterKeys = {
      "first_tolerance", "second_tolerance", "judge_distance", "auto_fire",
    };
    check_map_keys(root["Shooter"], "Shooter", kShooterKeys, unknown);
  }

  if (root["Gimbal"] && root["Gimbal"].IsMap()) {
    static const std::unordered_set<std::string> kGimbalKeys = {
      "com_port", "baud", "q_calib", "image_imu_offset",
      "protocol_mode", "rx_silence_reconnect_sec", "tx_heartbeat_hz",
    };
    check_map_keys(root["Gimbal"], "Gimbal", kGimbalKeys, unknown);
    if (root["Gimbal"]["q_calib"] && root["Gimbal"]["q_calib"].IsMap()) {
      static const std::unordered_set<std::string> kQKeys = {"w", "x", "y", "z"};
      check_map_keys(root["Gimbal"]["q_calib"], "Gimbal.q_calib", kQKeys, unknown);
    }
  }

  if (root["DM_IMU"] && root["DM_IMU"].IsMap()) {
    static const std::unordered_set<std::string> kDmKeys = {"imu_com_port", "baud", "publish_rate"};
    check_map_keys(root["DM_IMU"], "DM_IMU", kDmKeys, unknown);
  }

  if (root["lower_Dart"] && root["lower_Dart"].IsMap()) {
    static const std::unordered_set<std::string> kDartKeys = {"com_port"};
    check_map_keys(root["lower_Dart"], "lower_Dart", kDartKeys, unknown);
  }

  if (root["Base_Hit"] && root["Base_Hit"].IsMap()) {
    static const std::unordered_set<std::string> kBaseKeys = {
      "Openvino_XML", "device", "score_threshold", "nms_threshold",
    };
    check_map_keys(root["Base_Hit"], "Base_Hit", kBaseKeys, unknown);
  }

  if (root["LightTracker"] && root["LightTracker"].IsMap()) {
    static const std::unordered_set<std::string> kLtKeys = {
      "min_detect_count", "max_temp_lost_count",
    };
    check_map_keys(root["LightTracker"], "LightTracker", kLtKeys, unknown);
  }

  if (root["LightAimer"] && root["LightAimer"].IsMap()) {
    static const std::unordered_set<std::string> kLaKeys = {"begin_x", "base_offset", "offsets"};
    check_map_keys(root["LightAimer"], "LightAimer", kLaKeys, unknown);
  }

  if (root["Video"] && root["Video"].IsMap()) {
    static const std::unordered_set<std::string> kVideoKeys = {"video_path"};
    check_map_keys(root["Video"], "Video", kVideoKeys, unknown);
  }

  std::sort(unknown.begin(), unknown.end());
  return unknown;
}

// ---------------------------------------------------------------------------------
// AppConfig::load
// ---------------------------------------------------------------------------------

AppConfig AppConfig::load(const std::string & yaml_path)
{
  AppConfig cfg;

  YAML::Node root;
  try {
    root = load_merged_yaml(yaml_path);
  } catch (const std::exception & e) {
    utils::logger()->error("[AppConfig] Failed to load '{}': {}", yaml_path, e.what());
    std::exit(1);
  }

  fill_source_metadata(cfg, yaml_path);

  utils::logger()->info("[AppConfig] loading: {}", cfg.source_path);
  utils::logger()->info("[AppConfig] file_size            = {} bytes", cfg.source_file_size);
  utils::logger()->info("[AppConfig] last_write_time_raw  = {}", cfg.source_last_write_raw);

  for (const auto & key : collect_unknown_keys(root)) {
    utils::logger()->warn(
      "[AppConfig] Unknown config key '{}' in '{}' (typo or deprecated key?)",
      key, cfg.source_path);
  }

  load_camera(cfg.camera, root);
  load_detector(cfg.detector, root);
  load_solver(cfg.solver, root, cfg.camera.lens);
  load_tracker(cfg.tracker, root);
  load_planner(cfg.planner, root);
  load_aim_planner(cfg.aim_planner, root);
  load_aimer(cfg.aimer, root);
  load_shooter(cfg.shooter, root);
  load_gimbal(cfg.gimbal, root);
  load_dm_imu(cfg.dm_imu, root);
  load_sentry(cfg.sentry, root);
  load_dart(cfg.dart, root);
  load_base_hit(cfg.base_hit, root);
  load_light_tracker(cfg.light_tracker, root);
  load_light_aimer(cfg.light_aimer, root);
  load_video(cfg.video, root);

  validate(cfg, root);
  utils::logger()->info("[AppConfig] loaded successfully");
  return cfg;
}

}  // namespace app_config
