// ===================================================================================
// test_phase1_validator.cpp
//
// Sprint 1.C.4 回归：声明式 post-load validator 覆盖 vector 长度、数值范围和
// 非空字符串三类语义错误。测试只调用 validate_collect_errors，避免触发 validate 的
// exit(1) 路径。
// ===================================================================================
#include <filesystem>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "app_config/app_config.hpp"
#include "app_config/validator.hpp"

namespace
{

const std::vector<std::string> kConfigFiles{
  "standard3.yaml",
  "standard4.yaml",
  "sentry.yaml",
  "hero.yaml",
  "uav.yaml",
  "dart.yaml",
  "config.yaml",
};

struct LoadedConfig
{
  std::string file;
  app_config::AppConfig cfg;
  YAML::Node root;
};

std::filesystem::path find_repo_root()
{
  auto dir = std::filesystem::current_path();
  while (true) {
    if (std::filesystem::exists(dir / "src/config/standard3.yaml") &&
        std::filesystem::exists(dir / "src/core/app_config")) {
      return dir;
    }
    if (!dir.has_parent_path() || dir.parent_path() == dir) {
      return {};
    }
    dir = dir.parent_path();
  }
}

int fail(const std::string & msg)
{
  std::cerr << "[FAIL] " << msg << '\n';
  return 1;
}

std::string join_errors(const std::vector<std::string> & errors)
{
  std::ostringstream oss;
  for (const auto & e : errors) {
    oss << "\n  - " << e;
  }
  return oss.str();
}

bool contains_error(const std::vector<std::string> & errors, const std::string & needle)
{
  for (const auto & e : errors) {
    if (e.find(needle) != std::string::npos) {
      return true;
    }
  }
  return false;
}

int assert_empty(const std::vector<std::string> & errors, const std::string & name)
{
  if (!errors.empty()) {
    return fail(name + ": expected no validator errors, got" + join_errors(errors));
  }
  return 0;
}

int assert_contains(
  const std::vector<std::string> & errors,
  const std::string & field,
  const std::string & name)
{
  if (!contains_error(errors, field)) {
    return fail(name + ": expected error containing '" + field + "', got" + join_errors(errors));
  }
  return 0;
}

int assert_not_contains(
  const std::vector<std::string> & errors,
  const std::string & field,
  const std::string & name)
{
  if (contains_error(errors, field)) {
    return fail(name + ": unexpected error containing '" + field + "', got" + join_errors(errors));
  }
  return 0;
}

LoadedConfig load_config(const std::filesystem::path & repo_root, const std::string & file)
{
  const auto yaml_path = repo_root / "src/config" / file;
  LoadedConfig loaded;
  loaded.file = file;
  loaded.cfg = app_config::AppConfig::load(yaml_path.string());
  loaded.root = app_config::load_merged_yaml(yaml_path.string());
  return loaded;
}

app_config::AppConfig minimal_valid_cfg()
{
  app_config::AppConfig cfg;
  cfg.solver.camera_intri.focal_length = {1000.0, 1000.0};
  cfg.solver.camera_intri.principal_point = {640.0, 512.0};
  cfg.solver.camera_intri.disto_param = {0.0, 0.0, 0.0, 0.0, 0.0};
  return cfg;
}

template <typename Mutator>
int expect_rejects(
  const LoadedConfig & loaded,
  const std::string & field,
  Mutator mutate)
{
  auto cfg = loaded.cfg;
  mutate(cfg);
  const auto errors = app_config::validate_collect_errors(cfg, loaded.root);
  return assert_contains(errors, field, loaded.file + " invalid " + field);
}

template <typename Mutator>
int expect_synthetic_rejects(
  const app_config::AppConfig & base_cfg,
  const YAML::Node & root,
  const std::string & field,
  Mutator mutate)
{
  auto cfg = base_cfg;
  mutate(cfg);
  const auto errors = app_config::validate_collect_errors(cfg, root);
  return assert_contains(errors, field, "synthetic invalid " + field);
}

int assert_all_configs_pass(const std::filesystem::path & repo_root)
{
  for (const auto & file : kConfigFiles) {
    const auto loaded = load_config(repo_root, file);
    const auto errors = app_config::validate_collect_errors(loaded.cfg, loaded.root);
    if (const int ret = assert_empty(errors, file)) {
      return ret;
    }
  }
  return 0;
}

int assert_common_rule_rejections(const LoadedConfig & standard3)
{
  if (const int ret = assert_empty(
        app_config::validate_collect_errors(standard3.cfg, standard3.root),
        "standard3 positive baseline")) {
    return ret;
  }

  if (const int ret = expect_rejects(standard3, "solver.camera_intri.focal_length", [](auto & cfg) {
        cfg.solver.camera_intri.focal_length = {1.0};
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "solver.camera_intri.principal_point", [](auto & cfg) {
        cfg.solver.camera_intri.principal_point = {1.0};
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "solver.camera_intri.disto_param", [](auto & cfg) {
        cfg.solver.camera_intri.disto_param = {1.0, 2.0, 3.0};
      })) {
    return ret;
  }
  {
    auto cfg = standard3.cfg;
    cfg.solver.camera_intri.disto_param.clear();
    if (const int ret = assert_empty(
          app_config::validate_collect_errors(cfg, standard3.root),
          "solver.camera_intri.disto_param empty positive")) {
      return ret;
    }
  }

  if (const int ret = expect_rejects(
        standard3, "solver.coord_converter.rotation_matrix_camera_to_gimbal", [](auto & cfg) {
          cfg.solver.coord_converter.rotation_matrix_camera_to_gimbal = {1.0};
        })) {
    return ret;
  }
  if (const int ret = expect_rejects(
        standard3, "solver.coord_converter.rotation_matrix_gimbal_to_imu", [](auto & cfg) {
          cfg.solver.coord_converter.rotation_matrix_gimbal_to_imu = {1.0};
        })) {
    return ret;
  }
  if (const int ret = expect_rejects(
        standard3, "solver.coord_converter.t_camera_to_gimbal", [](auto & cfg) {
          cfg.solver.coord_converter.t_camera_to_gimbal = {1.0, 2.0};
        })) {
    return ret;
  }
  {
    auto cfg = standard3.cfg;
    cfg.solver.coord_converter.rotation_matrix_camera_to_gimbal.clear();
    cfg.solver.coord_converter.rotation_matrix_gimbal_to_imu.clear();
    cfg.solver.coord_converter.t_camera_to_gimbal.clear();
    if (const int ret = assert_empty(
          app_config::validate_collect_errors(cfg, standard3.root),
          "solver.coord_converter empty positives")) {
      return ret;
    }
  }

  if (const int ret = expect_rejects(standard3, "planner.Q_yaw", [](auto & cfg) {
        cfg.planner.Q_yaw = {1.0};
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "planner.R_yaw", [](auto & cfg) {
        cfg.planner.R_yaw = {1.0, 2.0};
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "planner.Q_pitch", [](auto & cfg) {
        cfg.planner.Q_pitch = {1.0};
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "planner.R_pitch", [](auto & cfg) {
        cfg.planner.R_pitch = {1.0, 2.0};
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "planner.max_yaw_acc", [](auto & cfg) {
        cfg.planner.max_yaw_acc = 0.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "planner.max_pitch_acc", [](auto & cfg) {
        cfg.planner.max_pitch_acc = -1.0;
      })) {
    return ret;
  }

  if (const int ret = expect_rejects(standard3, "shooter.first_tolerance", [](auto & cfg) {
        cfg.shooter.first_tolerance = 0.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "shooter.second_tolerance", [](auto & cfg) {
        cfg.shooter.second_tolerance = -1.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "shooter.judge_distance", [](auto & cfg) {
        cfg.shooter.judge_distance = 0.0;
      })) {
    return ret;
  }

  if (const int ret = expect_rejects(standard3, "tracker.min_detect_count", [](auto & cfg) {
        cfg.tracker.min_detect_count = 0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.max_temp_lost_count", [](auto & cfg) {
        cfg.tracker.max_temp_lost_count = 0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.outpost_max_temp_lost_count", [](auto & cfg) {
        cfg.tracker.outpost_max_temp_lost_count = 0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.outpost_min_detect_count", [](auto & cfg) {
        cfg.tracker.outpost_min_detect_count = 0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.outpost_detect_fail_tolerance", [](auto & cfg) {
        cfg.tracker.outpost_detect_fail_tolerance = 0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.single_plate_threshold", [](auto & cfg) {
        cfg.tracker.single_plate_threshold = 0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.omega_threshold", [](auto & cfg) {
        cfg.tracker.omega_threshold = 0.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.model_switch_low_omega", [](auto & cfg) {
        cfg.tracker.model_switch_low_omega = 0.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.model_switch_high_omega", [](auto & cfg) {
        cfg.tracker.model_switch_high_omega = cfg.tracker.model_switch_low_omega;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(
        standard3, "tracker.model_switch_debounce_frames", [](auto & cfg) {
          cfg.tracker.model_switch_debounce_frames = 0;
        })) {
    return ret;
  }
  if (const int ret = expect_rejects(
        standard3, "tracker.model_switch_cooldown_frames", [](auto & cfg) {
          cfg.tracker.model_switch_cooldown_frames = -1;
        })) {
    return ret;
  }
  if (const int ret = expect_rejects(
        standard3, "tracker.inactive_resync_interval_frames", [](auto & cfg) {
          cfg.tracker.inactive_resync_interval_frames = 0;
        })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.inactive_max_stale_frames", [](auto & cfg) {
        cfg.tracker.inactive_max_stale_frames = 0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(
        standard3, "tracker.vehicle_model_min_confidence", [](auto & cfg) {
          cfg.tracker.vehicle_model_min_confidence = -0.1;
        })) {
    return ret;
  }
  if (const int ret = expect_rejects(
        standard3, "tracker.armor_model_min_confidence", [](auto & cfg) {
          cfg.tracker.armor_model_min_confidence = 1.1;
        })) {
    return ret;
  }
  if (const int ret = expect_rejects(
        standard3, "tracker.vehicle_nis_fail_rate_threshold", [](auto & cfg) {
          cfg.tracker.vehicle_nis_fail_rate_threshold = 1.1;
        })) {
    return ret;
  }
  if (const int ret = expect_rejects(
        standard3, "tracker.armor_nis_fail_rate_threshold", [](auto & cfg) {
          cfg.tracker.armor_nis_fail_rate_threshold = -0.1;
        })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.switch_max_xy_jump", [](auto & cfg) {
        cfg.tracker.switch_max_xy_jump = 0.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.switch_max_yaw_jump", [](auto & cfg) {
        cfg.tracker.switch_max_yaw_jump = 0.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.switch_blend_frames", [](auto & cfg) {
        cfg.tracker.switch_blend_frames = -1;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.q_h", [](auto & cfg) {
        cfg.tracker.q_h = 0.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.max_var_h", [](auto & cfg) {
        cfg.tracker.max_var_h = 0.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.unobs_timeout", [](auto & cfg) {
        cfg.tracker.unobs_timeout = 0.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.geom_var_threshold", [](auto & cfg) {
        cfg.tracker.geom_var_threshold = -1.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.radius_margin", [](auto & cfg) {
        cfg.tracker.radius_margin = 0.3;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.vehicle_nis_warn_rate", [](auto & cfg) {
        cfg.tracker.vehicle_nis_warn_rate = 0.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.vehicle_nis_fail_rate_threshold", [](auto & cfg) {
        cfg.tracker.vehicle_nis_warn_rate = cfg.tracker.vehicle_nis_fail_rate_threshold;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.single_assoc_max_xy", [](auto & cfg) {
        cfg.tracker.single_assoc_max_xy = 0.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.single_assoc_max_yaw", [](auto & cfg) {
        cfg.tracker.single_assoc_max_yaw = 0.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(
        standard3, "tracker.max_same_id_center_dist_m", [](auto & cfg) {
          cfg.tracker.max_same_id_center_dist_m = 0.0;
        })) {
    return ret;
  }
  if (const int ret = expect_rejects(
        standard3, "tracker.max_same_id_center_dist_m", [](auto & cfg) {
          cfg.tracker.max_same_id_center_dist_m = std::numeric_limits<double>::infinity();
        })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.max_init_distance_m", [](auto & cfg) {
        cfg.tracker.max_init_distance_m = -1.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.max_init_distance_m", [](auto & cfg) {
        cfg.tracker.max_init_distance_m = std::numeric_limits<double>::infinity();
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.init_z_min_m", [](auto & cfg) {
        cfg.tracker.init_z_min_m = std::numeric_limits<double>::quiet_NaN();
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.init_z_max_m", [](auto & cfg) {
        cfg.tracker.init_z_max_m = std::numeric_limits<double>::quiet_NaN();
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.init_z_max_m", [](auto & cfg) {
        cfg.tracker.init_z_max_m = cfg.tracker.init_z_min_m;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.max_temp_lost_time", [](auto & cfg) {
        cfg.tracker.max_temp_lost_time = -0.01;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "tracker.max_temp_lost_time", [](auto & cfg) {
        cfg.tracker.max_temp_lost_time = std::numeric_limits<double>::infinity();
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(
        standard3, "tracker.auto_enemy_color_from_referee", [](auto & cfg) {
          cfg.tracker.auto_enemy_color_from_referee = true;
        })) {
    return ret;
  }

  if (const int ret = expect_rejects(standard3, "classifier.min_confidence", [](auto & cfg) {
        cfg.detector.classifier.min_confidence = 2.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "detector.yolov5.min_confidence", [](auto & cfg) {
        cfg.detector.yolov5.min_confidence = -0.1;
      })) {
    return ret;
  }

  if (const int ret = expect_rejects(standard3, "dm_imu.imu_com_port", [](auto & cfg) {
        cfg.dm_imu.imu_com_port.clear();
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "dm_imu.baud", [](auto & cfg) {
        cfg.dm_imu.baud = 0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "dm_imu.publish_rate", [](auto & cfg) {
        cfg.dm_imu.publish_rate = -1;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "gimbal.com_port", [](auto & cfg) {
        cfg.gimbal.com_port.clear();
      })) {
    return ret;
  }

  if (const int ret = expect_rejects(standard3, "base_hit.score_threshold", [](auto & cfg) {
        cfg.base_hit.openvino.score_threshold = -0.1f;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "base_hit.nms_threshold", [](auto & cfg) {
        cfg.base_hit.openvino.nms_threshold = 1.1f;
      })) {
    return ret;
  }

  return 0;
}

int assert_dart_and_light_rules(const LoadedConfig & dart, const LoadedConfig & standard3)
{
  const auto dart_errors = app_config::validate_collect_errors(dart.cfg, dart.root);
  if (const int ret = assert_empty(dart_errors, "dart positive baseline")) {
    return ret;
  }
  for (const auto & absent_field : {
      std::string{"planner."},
      std::string{"tracker."},
      std::string{"shooter."},
      std::string{"dm_imu."},
      std::string{"detector.yolo"},
      std::string{"classifier."},
      std::string{"gimbal."},
    }) {
    if (const int ret = assert_not_contains(
          dart_errors, absent_field,
          "dart-like missing sections must not be reported")) {
      return ret;
    }
  }

  const auto standard3_errors = app_config::validate_collect_errors(standard3.cfg, standard3.root);
  if (const int ret = assert_not_contains(
        standard3_errors, "dart.com_port",
        "standard3 must not validate absent Dart fields")) {
    return ret;
  }

  if (const int ret = expect_rejects(dart, "dart.com_port", [](auto & cfg) {
        cfg.dart.com_port.clear();
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(dart, "light_tracker.min_detect_count", [](auto & cfg) {
        cfg.light_tracker.min_detect_count = 0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(dart, "light_tracker.max_temp_lost_count", [](auto & cfg) {
        cfg.light_tracker.max_temp_lost_count = -1;
      })) {
    return ret;
  }
  return 0;
}

int assert_synthetic_yolo_rules()
{
  {
    auto cfg = minimal_valid_cfg();
    cfg.detector.yolo_name = "yolov5";
    cfg.detector.yolov5.min_confidence = 0.5;
    const auto root = YAML::Load(R"yaml(
yolo:
  yolo_name: "yolov5"
)yaml");
    if (const int ret = assert_empty(
          app_config::validate_collect_errors(cfg, root),
          "synthetic yolov5 positive baseline")) {
      return ret;
    }
    if (const int ret = expect_synthetic_rejects(cfg, root, "detector.yolov5.min_confidence", [](auto & bad) {
          bad.detector.yolov5.min_confidence = 2.0;
        })) {
      return ret;
    }
  }

  {
    auto cfg = minimal_valid_cfg();
    cfg.detector.yolov5.min_confidence = 0.5;
    const auto root = YAML::Load(R"yaml(
yolo:
  yolo_name: "yolo11"
)yaml");
    if (const int ret = expect_synthetic_rejects(cfg, root, "detector.yolo_name", [](auto & bad) {
          bad.detector.yolo_name = "yolo11";
        })) {
      return ret;
    }
    if (const int ret = expect_synthetic_rejects(cfg, root, "detector.yolo_name", [](auto & bad) {
          bad.detector.yolo_name = "yolov5_typo";
        })) {
      return ret;
    }
  }

  {
    auto cfg = minimal_valid_cfg();
    cfg.detector.yolo_name = "yolov5";
    cfg.detector.yolov5.min_confidence = 0.5;
    cfg.detector.classifier.min_confidence = 0.5;
    const auto root = YAML::Load(R"yaml(
yolo:
  yolo_name: "yolov5"
Classifier: {}
)yaml");
    if (const int ret = assert_empty(
          app_config::validate_collect_errors(cfg, root),
          "synthetic classifier positive baseline")) {
      return ret;
    }
    if (const int ret = expect_synthetic_rejects(cfg, root, "classifier.min_confidence", [](auto & bad) {
          bad.detector.classifier.min_confidence = -0.1;
        })) {
      return ret;
    }
  }

  return 0;
}

int assert_camera_resolution_rules(const LoadedConfig & standard3)
{
  if (const int ret = expect_rejects(standard3, "camera resolution mismatch", [](auto & cfg) {
        cfg.camera.hik.target_width = 1440;
        cfg.camera.hik.target_height = 1080;
      })) {
    return ret;
  }

  if (const int ret = expect_rejects(standard3, "solver.camera_intri.img_width", [](auto & cfg) {
        cfg.solver.camera_intri.has_img_size = true;
        cfg.solver.camera_intri.img_width = 0;
        cfg.solver.camera_intri.img_height = 0;
      })) {
    return ret;
  }

  if (const int ret = expect_rejects(
        standard3, "solver.camera_intri.principal_point[0]", [](auto & cfg) {
          cfg.solver.camera_intri.principal_point[0] = 1400.0;
        })) {
    return ret;
  }

  // sim / mindvision 不应因 hik.target_width == 0 触发误杀
  {
    auto cfg = standard3.cfg;
    cfg.camera.type = "sim";
    cfg.camera.hik.target_width = 0;
    cfg.camera.hik.target_height = 0;
    if (const int ret = assert_empty(
          app_config::validate_collect_errors(cfg, standard3.root),
          "sim camera skips hik target resolution match")) {
      return ret;
    }
  }

  // profile 级覆盖 1440x1080 + 匹配 hik 目标分辨率应通过
  {
    auto cfg = standard3.cfg;
    cfg.camera.lens = "cs016_6mm";
    cfg.camera.hik.target_width = 1440;
    cfg.camera.hik.target_height = 1080;
    cfg.solver.camera_intri.has_img_size = true;
    cfg.solver.camera_intri.img_width = 1440;
    cfg.solver.camera_intri.img_height = 1080;
    cfg.solver.camera_intri.principal_point = {720.0, 540.0};
    if (const int ret = assert_empty(
          app_config::validate_collect_errors(cfg, standard3.root),
          "profile-level 1440x1080 resolution matches hik target")) {
      return ret;
    }
  }

  // HikCamera 白平衡枚举与比值范围校验
  for (const char * mode : {"off", "once", "continuous"}) {
    auto cfg = standard3.cfg;
    cfg.camera.hik.balance_white_auto = mode;
    cfg.camera.hik.balance_ratio_red = 0;
    cfg.camera.hik.balance_ratio_green = 1024;
    cfg.camera.hik.balance_ratio_blue = 4095;
    cfg.camera.hik.allow_aspect_distortion = false;
    if (const int ret = assert_empty(
          app_config::validate_collect_errors(cfg, standard3.root),
          std::string("hik valid balance_white_auto=") + mode)) {
      return ret;
    }
  }
  if (const int ret = expect_rejects(standard3, "camera.hik.balance_white_auto", [](auto & cfg) {
        cfg.camera.hik.balance_white_auto = "auto";
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "camera.hik.balance_ratio_red", [](auto & cfg) {
        cfg.camera.hik.balance_ratio_red = -1;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "camera.hik.balance_ratio_red", [](auto & cfg) {
        cfg.camera.hik.balance_ratio_red = 4096;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "camera.hik.balance_ratio_green", [](auto & cfg) {
        cfg.camera.hik.balance_ratio_green = -5;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "camera.hik.balance_ratio_blue", [](auto & cfg) {
        cfg.camera.hik.balance_ratio_blue = 5000;
      })) {
    return ret;
  }

  return 0;
}

int assert_enemy_color_consistency_rules(const LoadedConfig & standard3)
{
  if (const int ret = expect_rejects(standard3, "yolo.enemy_color", [](auto & cfg) {
        cfg.tracker.enemy_color = (cfg.tracker.enemy_color == "red") ? "blue" : "red";
      })) {
    return ret;
  }

  // 仅保留 Tracker.enemy_color（省略可选的 yolo.enemy_color）应允许通过
  {
    YAML::Node root_without_yolo_color = YAML::Clone(standard3.root);
    root_without_yolo_color["yolo"].remove("enemy_color");
    auto cfg = standard3.cfg;
    cfg.tracker.enemy_color = "red";
    if (const int ret = assert_empty(
          app_config::validate_collect_errors(cfg, root_without_yolo_color),
          "omit yolo.enemy_color single-source positive")) {
      return ret;
    }
  }

  return 0;
}

}  // namespace

int main()
{
  const auto repo_root = find_repo_root();
  if (repo_root.empty()) {
    return fail("cannot locate repo root");
  }

  const auto standard3 = load_config(repo_root, "standard3.yaml");
  const auto dart = load_config(repo_root, "dart.yaml");

  if (const int ret = assert_all_configs_pass(repo_root)) {
    return ret;
  }
  if (const int ret = assert_common_rule_rejections(standard3)) {
    return ret;
  }
  if (const int ret = assert_dart_and_light_rules(dart, standard3)) {
    return ret;
  }
  if (const int ret = assert_synthetic_yolo_rules()) {
    return ret;
  }
  if (const int ret = assert_camera_resolution_rules(standard3)) {
    return ret;
  }
  if (const int ret = assert_enemy_color_consistency_rules(standard3)) {
    return ret;
  }

  // Planner 分兵种弹速合法窗与变化触发低通校验（含 NaN / +Inf / 越界拦截）
  if (const int ret = expect_rejects(standard3, "planner.bullet_speed_min", [](auto & cfg) {
        cfg.planner.bullet_speed_min = 0.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "planner.bullet_speed_max", [](auto & cfg) {
        cfg.planner.bullet_speed_max = std::numeric_limits<double>::infinity();
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "planner.bullet_speed_max", [](auto & cfg) {
        cfg.planner.bullet_speed_min = 20.0;
        cfg.planner.bullet_speed_max = 18.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "planner.bullet_speed_default", [](auto & cfg) {
        cfg.planner.bullet_speed_min = 10.0;
        cfg.planner.bullet_speed_max = 18.0;
        cfg.planner.bullet_speed_default = 22.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "planner.bullet_speed_lpf_alpha", [](auto & cfg) {
        cfg.planner.bullet_speed_lpf_alpha = 0.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "planner.bullet_speed_lpf_alpha", [](auto & cfg) {
        cfg.planner.bullet_speed_lpf_alpha = 1.5;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "planner.max_track_spin_omega", [](auto & cfg) {
        cfg.planner.max_track_spin_omega = -0.1;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "planner.max_track_spin_omega", [](auto & cfg) {
        cfg.planner.max_track_spin_omega = 50.1;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "planner.max_track_spin_omega", [](auto & cfg) {
        cfg.planner.max_track_spin_omega = std::numeric_limits<double>::quiet_NaN();
      })) {
    return ret;
  }
  {
    auto cfg = standard3.cfg;
    cfg.planner.max_track_spin_omega = 5.5;
    if (const int ret = assert_empty(
          app_config::validate_collect_errors(cfg, standard3.root),
          "planner.max_track_spin_omega valid override positive")) {
      return ret;
    }
  }
  if (const int ret = expect_rejects(standard3, "planner.max_yaw_vel", [](auto & cfg) {
        cfg.planner.max_yaw_vel = 0.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "planner.max_yaw_vel", [](auto & cfg) {
        cfg.planner.max_yaw_vel = 50.5;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "planner.max_pitch_vel", [](auto & cfg) {
        cfg.planner.max_pitch_vel = -1.0;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "planner.vel_ff_ramp_time", [](auto & cfg) {
        cfg.planner.vel_ff_ramp_time = -0.01;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "planner.vel_ff_ramp_time", [](auto & cfg) {
        cfg.planner.vel_ff_ramp_time = 1.5;
      })) {
    return ret;
  }
  if (const int ret = expect_rejects(standard3, "planner.vel_ff_ramp_time", [](auto & cfg) {
        cfg.planner.vel_ff_ramp_time = std::numeric_limits<double>::quiet_NaN();
      })) {
    return ret;
  }

  std::cout << "[PASS] validator rules and section presence checks passed\n";
  return 0;
}
