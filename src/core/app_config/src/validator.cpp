// ===================================================================================
// validator.cpp
//
// Sprint 1.C.4：AppConfig post-load 语义校验。
//
// 注意：本文件的 section presence 守卫必须与 app_config.cpp 中对应 load_xxx 的
// IsDefined 守卫保持同步。validator 只做 post-load 的 range / length / non-empty
// 校验，不做 enum、类型错位、路径存在、跨字段依赖或矩阵正交性校验。
// ===================================================================================
#include "app_config/validator.hpp"

#include <cstdlib>
#include <cmath>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "logger.hpp"

namespace app_config
{
namespace
{

class ConfigValidator
{
public:
  void check_size(const std::string & field, std::size_t actual, std::size_t expected)
  {
    if (actual != expected) {
      errors_.push_back(fmt::format("{} size={}, expected {}", field, actual, expected));
    }
  }

  void check_size_or_empty(const std::string & field, std::size_t actual, std::size_t expected)
  {
    if (actual != 0 && actual != expected) {
      errors_.push_back(fmt::format("{} size={}, expected {} or empty", field, actual, expected));
    }
  }

  template <typename T>
  void check_positive(const std::string & field, const T & value)
  {
    if constexpr (std::is_floating_point_v<T>) {
      if (!std::isfinite(value) || !(value > 0)) {
        errors_.push_back(fmt::format("{} = {} must be finite and positive", field, value));
      }
    } else {
      if (!(value > 0)) {
        errors_.push_back(fmt::format("{} = {} not positive", field, value));
      }
    }
  }

  template <typename T>
  void check_non_negative(const std::string & field, const T & value)
  {
    if (value < 0) {
      errors_.push_back(fmt::format("{} = {} negative", field, value));
    }
  }

  template <typename T>
  void check_greater_than(
    const std::string & field,
    const T & value,
    const std::string & reference_field,
    const T & reference_value)
  {
    if (!(value > reference_value)) {
      errors_.push_back(fmt::format(
        "{} = {} not greater than {} = {}",
        field,
        value,
        reference_field,
        reference_value));
    }
  }

  void check_finite_non_negative(const std::string & field, double value)
  {
    if (!std::isfinite(value) || value < 0.0) {
      errors_.push_back(fmt::format("{} = {} must be finite and non-negative", field, value));
    }
  }

  void check_range(const std::string & field, double value, double lo, double hi)
  {
    if (!(value >= lo && value <= hi)) {
      errors_.push_back(fmt::format("{} = {} not in [{}, {}]", field, value, lo, hi));
    }
  }

  void check_non_empty(const std::string & field, const std::string & value)
  {
    if (value.empty()) {
      errors_.push_back(fmt::format("{} is empty string", field));
    }
  }

  void add_error(std::string msg)
  {
    errors_.push_back(std::move(msg));
  }

  std::vector<std::string> take()
  {
    return std::move(errors_);
  }

private:
  std::vector<std::string> errors_;
};

void validate_camera_intri(ConfigValidator & v, const CameraIntriConfig & c, const CameraConfig & cam)
{
  v.check_size("solver.camera_intri.focal_length", c.focal_length.size(), 2);
  v.check_size("solver.camera_intri.principal_point", c.principal_point.size(), 2);
  v.check_size_or_empty("solver.camera_intri.disto_param", c.disto_param.size(), 5);

  const bool check_img_size = c.has_img_size || c.img_width != 0 || c.img_height != 0;
  if (check_img_size) {
    v.check_positive("solver.camera_intri.img_width", c.img_width);
    v.check_positive("solver.camera_intri.img_height", c.img_height);
    if (c.img_width > 0 && c.img_height > 0) {
      if (c.principal_point.size() == 2) {
        if (!(c.principal_point[0] > 0.0 && c.principal_point[0] < static_cast<double>(c.img_width))) {
          v.add_error(fmt::format(
            "solver.camera_intri.principal_point[0] = {} out of (0, {})",
            c.principal_point[0], c.img_width));
        }
        if (!(c.principal_point[1] > 0.0 && c.principal_point[1] < static_cast<double>(c.img_height))) {
          v.add_error(fmt::format(
            "solver.camera_intri.principal_point[1] = {} out of (0, {})",
            c.principal_point[1], c.img_height));
        }
      }
      if (cam.type == "hik" && cam.hik.target_width > 0 && cam.hik.target_height > 0) {
        if (c.img_width != cam.hik.target_width || c.img_height != cam.hik.target_height) {
          v.add_error(fmt::format(
            "camera resolution mismatch for lens '{}': camera_intri={}x{}, hik.target={}x{}",
            cam.lens, c.img_width, c.img_height, cam.hik.target_width, cam.hik.target_height));
        }
      }
    }
  }
}

void validate_camera_hik(ConfigValidator & v, const CameraHikConfig & h)
{
  if (
    h.balance_white_auto != "off" &&
    h.balance_white_auto != "once" &&
    h.balance_white_auto != "continuous") {
    v.add_error(fmt::format(
      "camera.hik.balance_white_auto: must be 'off', 'once', or 'continuous', got '{}'",
      h.balance_white_auto));
  }
  v.check_range("camera.hik.balance_ratio_red", static_cast<double>(h.balance_ratio_red), 0.0, 4095.0);
  v.check_range("camera.hik.balance_ratio_green", static_cast<double>(h.balance_ratio_green), 0.0, 4095.0);
  v.check_range("camera.hik.balance_ratio_blue", static_cast<double>(h.balance_ratio_blue), 0.0, 4095.0);
}

void validate_coord_converter(ConfigValidator & v, const CoordConverterConfig & c)
{
  v.check_size_or_empty(
    "solver.coord_converter.rotation_matrix_camera_to_gimbal",
    c.rotation_matrix_camera_to_gimbal.size(), 9);
  v.check_size_or_empty(
    "solver.coord_converter.rotation_matrix_gimbal_to_imu",
    c.rotation_matrix_gimbal_to_imu.size(), 9);
  v.check_size_or_empty(
    "solver.coord_converter.t_camera_to_gimbal",
    c.t_camera_to_gimbal.size(), 3);
}

void validate_planner(ConfigValidator & v, const PlannerConfig & p)
{
  v.check_size("planner.Q_yaw", p.Q_yaw.size(), 2);
  v.check_size("planner.R_yaw", p.R_yaw.size(), 1);
  v.check_size("planner.Q_pitch", p.Q_pitch.size(), 2);
  v.check_size("planner.R_pitch", p.R_pitch.size(), 1);
  v.check_positive("planner.max_yaw_acc", p.max_yaw_acc);
  v.check_positive("planner.max_pitch_acc", p.max_pitch_acc);
  v.check_finite_non_negative("planner.plate_switch_margin", p.plate_switch_margin);
  v.check_finite_non_negative("planner.plate_switch_hold_time", p.plate_switch_hold_time);
  v.check_range("planner.max_fire_aim_jump", p.max_fire_aim_jump, 1e-6, 3.141592653589793);
  v.check_range("planner.air_drag_k", p.air_drag_k, 0.0, 0.2);
  v.check_range("planner.shoot_delay", p.shoot_delay, 0.0, 0.49);
  v.check_range("planner.bullet_speed_min", p.bullet_speed_min, 1e-3, 100.0);
  v.check_range("planner.bullet_speed_max", p.bullet_speed_max, 1e-3, 100.0);
  v.check_greater_than(
    "planner.bullet_speed_max", p.bullet_speed_max,
    "planner.bullet_speed_min", p.bullet_speed_min);
  v.check_range(
    "planner.bullet_speed_default", p.bullet_speed_default,
    p.bullet_speed_min, p.bullet_speed_max);
  v.check_range("planner.bullet_speed_lpf_alpha", p.bullet_speed_lpf_alpha, 1e-6, 1.0);
  v.check_range("planner.max_track_spin_omega", p.max_track_spin_omega, 0.0, 50.0);
  v.check_range("planner.max_yaw_vel", p.max_yaw_vel, 1e-3, 50.0);
  v.check_range("planner.max_pitch_vel", p.max_pitch_vel, 1e-3, 50.0);
  v.check_range("planner.vel_ff_ramp_time", p.vel_ff_ramp_time, 0.0, 1.0);
}

void validate_shooter(ConfigValidator & v, const ShooterConfig & s)
{
  v.check_positive("shooter.first_tolerance", s.first_tolerance);
  v.check_positive("shooter.second_tolerance", s.second_tolerance);
  v.check_positive("shooter.judge_distance", s.judge_distance);
}

void validate_tracker(ConfigValidator & v, const TrackerConfig & t)
{
  v.check_positive("tracker.min_detect_count", t.min_detect_count);
  v.check_positive("tracker.max_temp_lost_count", t.max_temp_lost_count);
  v.check_positive("tracker.outpost_max_temp_lost_count", t.outpost_max_temp_lost_count);
  v.check_positive("tracker.outpost_min_detect_count", t.outpost_min_detect_count);
  v.check_positive("tracker.outpost_detect_fail_tolerance", t.outpost_detect_fail_tolerance);
  v.check_positive("tracker.single_plate_threshold", t.single_plate_threshold);
  v.check_positive("tracker.omega_threshold", t.omega_threshold);
  v.check_positive("tracker.model_switch_low_omega", t.model_switch_low_omega);
  v.check_greater_than(
    "tracker.model_switch_high_omega",
    t.model_switch_high_omega,
    "tracker.model_switch_low_omega",
    t.model_switch_low_omega);
  v.check_positive("tracker.model_switch_debounce_frames", t.model_switch_debounce_frames);
  v.check_non_negative("tracker.model_switch_cooldown_frames", t.model_switch_cooldown_frames);
  v.check_positive("tracker.inactive_resync_interval_frames", t.inactive_resync_interval_frames);
  v.check_positive("tracker.inactive_max_stale_frames", t.inactive_max_stale_frames);
  v.check_range(
    "tracker.vehicle_model_min_confidence", t.vehicle_model_min_confidence, 0.0, 1.0);
  v.check_range("tracker.armor_model_min_confidence", t.armor_model_min_confidence, 0.0, 1.0);
  v.check_range(
    "tracker.vehicle_nis_fail_rate_threshold",
    t.vehicle_nis_fail_rate_threshold,
    0.0,
    1.0);
  v.check_range(
    "tracker.armor_nis_fail_rate_threshold",
    t.armor_nis_fail_rate_threshold,
    0.0,
    1.0);
  v.check_positive("tracker.switch_max_xy_jump", t.switch_max_xy_jump);
  v.check_positive("tracker.switch_max_yaw_jump", t.switch_max_yaw_jump);
  v.check_non_negative("tracker.switch_blend_frames", t.switch_blend_frames);
  v.check_finite_non_negative("tracker.single_observation_time", t.single_observation_time);
  v.check_finite_non_negative("tracker.model_switch_debounce_time", t.model_switch_debounce_time);
  v.check_finite_non_negative("tracker.model_switch_cooldown_time", t.model_switch_cooldown_time);
  v.check_finite_non_negative("tracker.switch_blend_time", t.switch_blend_time);
  v.check_range("tracker.switch_max_z_jump", t.switch_max_z_jump, 1e-6, 1.0);
  v.check_range("tracker.switch_max_aim_jump", t.switch_max_aim_jump, 1e-6, 3.141592653589793);
  v.check_positive("tracker.q_h", t.q_h);
  v.check_positive("tracker.max_var_h", t.max_var_h);
  v.check_positive("tracker.unobs_timeout", t.unobs_timeout);
  v.check_positive("tracker.geom_var_threshold", t.geom_var_threshold);
  // 降级区间 (0.05+margin, 0.5-margin) 必须非空
  v.check_range("tracker.radius_margin", t.radius_margin, 1e-6, 0.2);
  v.check_range("tracker.vehicle_nis_warn_rate", t.vehicle_nis_warn_rate, 1e-6, 1.0);
  v.check_greater_than(
    "tracker.vehicle_nis_fail_rate_threshold",
    t.vehicle_nis_fail_rate_threshold,
    "tracker.vehicle_nis_warn_rate",
    t.vehicle_nis_warn_rate);
  v.check_positive("tracker.single_assoc_max_xy", t.single_assoc_max_xy);
  v.check_positive("tracker.single_assoc_max_yaw", t.single_assoc_max_yaw);
  v.check_positive("tracker.uv_pixel_std", t.uv_pixel_std);
  v.check_positive("tracker.radius_min", t.radius_min);
  v.check_positive("tracker.radius_max", t.radius_max);
  v.check_greater_than("tracker.radius_max", t.radius_max, "tracker.radius_min", t.radius_min);
  v.check_positive("tracker.max_same_id_center_dist_m", t.max_same_id_center_dist_m);
  v.check_positive("tracker.max_init_distance_m", t.max_init_distance_m);
  if (!std::isfinite(t.init_z_min_m)) {
    v.add_error(fmt::format("tracker.init_z_min_m = {} not finite", t.init_z_min_m));
  }
  if (!std::isfinite(t.init_z_max_m)) {
    v.add_error(fmt::format("tracker.init_z_max_m = {} not finite", t.init_z_max_m));
  }
  v.check_greater_than("tracker.init_z_max_m", t.init_z_max_m, "tracker.init_z_min_m", t.init_z_min_m);
  v.check_finite_non_negative("tracker.max_temp_lost_time", t.max_temp_lost_time);
  if (t.auto_enemy_color_from_referee) {
    v.add_error(
      "tracker.auto_enemy_color_from_referee: referee team color telemetry is not wired yet (must be false)");
  }
}

void validate_classifier(ConfigValidator & v, const ClassifierConfig & c)
{
  v.check_range("classifier.min_confidence", c.min_confidence, 0.0, 1.0);
}

void validate_detector_yolov5(ConfigValidator & v, const DetectorYOLOv5Config & d)
{
  v.check_range("detector.yolov5.min_confidence", d.min_confidence, 0.0, 1.0);
}

void validate_dm_imu(ConfigValidator & v, const DmImuConfig & d)
{
  v.check_non_empty("dm_imu.imu_com_port", d.imu_com_port);
  v.check_positive("dm_imu.baud", d.baud);
  v.check_positive("dm_imu.publish_rate", d.publish_rate);
}

void validate_gimbal(ConfigValidator & v, const GimbalConfig & g)
{
  v.check_non_empty("gimbal.com_port", g.com_port);
  v.check_positive("gimbal.baud", g.baud);
  // 图像<->IMU 偏移是物理时延差，量级 ms；±100ms 之外几乎必是误配。
  v.check_range("gimbal.image_imu_offset", g.image_imu_offset, -0.1, 0.1);
  if (g.protocol_mode != "legacy" && g.protocol_mode != "crc16") {
    v.add_error(
      "gimbal.protocol_mode: must be 'legacy' or 'crc16', got '" + g.protocol_mode + "'");
  }
  v.check_range("gimbal.rx_silence_reconnect_sec", g.rx_silence_reconnect_sec, 0.0, 60.0);
  v.check_range("gimbal.tx_heartbeat_hz", g.tx_heartbeat_hz, 0.0, 200.0);
}

void validate_dart(ConfigValidator & v, const DartConfig & d)
{
  v.check_non_empty("dart.com_port", d.com_port);
}

void validate_light_tracker(ConfigValidator & v, const LightTrackerConfig & t)
{
  v.check_positive("light_tracker.min_detect_count", t.min_detect_count);
  v.check_positive("light_tracker.max_temp_lost_count", t.max_temp_lost_count);
}

void validate_base_hit(ConfigValidator & v, const BaseHitConfig & b)
{
  v.check_range("base_hit.score_threshold", b.openvino.score_threshold, 0.0, 1.0);
  v.check_range("base_hit.nms_threshold", b.openvino.nms_threshold, 0.0, 1.0);
}

}  // namespace

std::vector<std::string> validate_collect_errors(const AppConfig & cfg, const YAML::Node & root)
{
  ConfigValidator v;

  validate_camera_intri(v, cfg.solver.camera_intri, cfg.camera);
  if (root["camera"] && cfg.camera.type == "hik") {
    validate_camera_hik(v, cfg.camera.hik);
  }

  if (root["Solver"] && root["Solver"]["coord_converter"]) {
    validate_coord_converter(v, cfg.solver.coord_converter);
  }
  if (root["Planner"]) {
    validate_planner(v, cfg.planner);
  }
  if (root["Shooter"]) {
    validate_shooter(v, cfg.shooter);
  }
  if (root["Tracker"]) {
    validate_tracker(v, cfg.tracker);
  }
  if (root["yolo"] && cfg.detector.yolo_name == "yolov5" && root["Classifier"]) {
    validate_classifier(v, cfg.detector.classifier);
  }
  if (root["yolo"]) {
    if (cfg.detector.yolo_name != "yolov5") {
      v.add_error(fmt::format(
        "detector.yolo_name: unsupported '{}' (only 'yolov5' is supported)",
        cfg.detector.yolo_name));
    } else {
      validate_detector_yolov5(v, cfg.detector.yolov5);
    }
    if (root["Tracker"] && root["yolo"]["enemy_color"]) {
      const auto yolo_color = root["yolo"]["enemy_color"].as<std::string>();
      if (yolo_color != cfg.tracker.enemy_color) {
        v.add_error(fmt::format(
          "yolo.enemy_color ('{}') conflicts with tracker.enemy_color ('{}'); "
          "Tracker.enemy_color is the single source of truth (keep them identical or omit yolo.enemy_color)",
          yolo_color, cfg.tracker.enemy_color));
      }
    }
  }
  if (root["DM_IMU"]) {
    validate_dm_imu(v, cfg.dm_imu);
  }
  if (root["Gimbal"]) {
    validate_gimbal(v, cfg.gimbal);
  }
  if (root["lower_Dart"]) {
    validate_dart(v, cfg.dart);
  }
  if (root["LightTracker"]) {
    validate_light_tracker(v, cfg.light_tracker);
  }
  if (root["Base_Hit"]) {
    validate_base_hit(v, cfg.base_hit);
  }

  return v.take();
}

void validate(const AppConfig & cfg, const YAML::Node & root)
{
  const auto errors = validate_collect_errors(cfg, root);
  if (errors.empty()) {
    return;
  }

  for (const auto & e : errors) {
    utils::logger()->error("[Validator] {}", e);
  }
  utils::logger()->error("[Validator] {} rule(s) failed; aborting", errors.size());
  std::exit(1);
}

}  // namespace app_config
