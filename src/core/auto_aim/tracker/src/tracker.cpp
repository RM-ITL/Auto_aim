#include "tracker.hpp"
#include <numeric>
#include <tuple>
#include "math_tools.hpp"
#include "logger.hpp"
#include <rclcpp/rclcpp.hpp>  // 添加ROS日志支持

namespace tracker
{
Tracker::Tracker(const app_config::TrackerConfig & config, solver::Solver & solver)
: solver_{solver},
  detect_count_(0),
  temp_lost_count_(0),
  detect_fail_count_(0),
  config_(config),
  state_{"lost"},
  pre_state_{"lost"},
  last_timestamp_(std::chrono::steady_clock::now())
{
  // 字段从 SubConfig 注入，行为与原 yaml["Tracker"] 读取字节级一致。
  const std::string & enemy_color_str = config.enemy_color;
  enemy_color_ = (enemy_color_str == "red") ?
                 armor_auto_aim::Color::red :
                 armor_auto_aim::Color::blue;

  min_detect_count_ = config.min_detect_count;
  max_temp_lost_count_ = config.max_temp_lost_count;
  outpost_max_temp_lost_count_ = config.outpost_max_temp_lost_count;
  normal_temp_lost_count_ = max_temp_lost_count_;

  outpost_min_detect_count_ = config.outpost_min_detect_count;
  outpost_detect_fail_tolerance_ = config.outpost_detect_fail_tolerance;

  single_plate_threshold_ = config.single_plate_threshold;
  omega_threshold_ = config.omega_threshold;
  single_plate_debug_ = config.single_plate_debug;

  use_uv_observation_ = config.use_uv_observation;
  uv_pixel_std_ = config.uv_pixel_std;
  radius_min_ = config.radius_min;
  radius_max_ = config.radius_max;
  uv_jacobian_analytic_ = config.uv_jacobian_analytic;

  utils::logger()->info("[Tracker] enemy_color                 = {}", enemy_color_str);
  utils::logger()->info("[Tracker] min_detect_count            = {}", min_detect_count_);
  utils::logger()->info("[Tracker] max_temp_lost_count         = {}", max_temp_lost_count_);
  utils::logger()->info("[Tracker] outpost_max_temp_lost_count = {}", outpost_max_temp_lost_count_);
  utils::logger()->info("[Tracker] outpost_min_detect_count    = {}", outpost_min_detect_count_);
  utils::logger()->info("[Tracker] outpost_detect_fail_tolerance = {}", outpost_detect_fail_tolerance_);
  utils::logger()->info("[Tracker] single_plate_threshold      = {}", single_plate_threshold_);
  utils::logger()->info("[Tracker] omega_threshold             = {:.3f}", omega_threshold_);
  utils::logger()->info("[Tracker] single_plate_debug          = {}", single_plate_debug_);
  utils::logger()->info("[Tracker] use_uv_observation          = {}", use_uv_observation_);
  utils::logger()->info("[Tracker] uv_pixel_std                = {:.3f}", uv_pixel_std_);
  utils::logger()->info("[Tracker] radius_min / radius_max     = {:.3f} / {:.3f}", radius_min_, radius_max_);
  utils::logger()->info(
    "[Tracker] dual_model_enabled          = {}, switch_omega=[{:.3f}, {:.3f}], debounce={}, cooldown={}",
    config.dual_model_enabled, config.model_switch_low_omega, config.model_switch_high_omega,
    config.model_switch_debounce_frames, config.model_switch_cooldown_frames);
  utils::logger()->info(
    "[Tracker] single switch               = unobs_timeout={:.2f}s, radius_margin={:.3f}m, "
    "geom_var_threshold={:.3f}, vehicle_nis_warn_rate={:.2f}",
    config.unobs_timeout, config.radius_margin, config.geom_var_threshold, config.vehicle_nis_warn_rate);
  utils::logger()->info(
    "[Tracker] h noise / single assoc      = q_h={:.3f}, max_var_h={:.4f}, assoc_xy={:.3f}m, assoc_yaw={:.3f}rad",
    config.q_h, config.max_var_h, config.single_assoc_max_xy, config.single_assoc_max_yaw);

  utils::logger()->info(
    "[Tracker] seconds overrides (0=frames): single={:.3f}, debounce={:.3f}, cooldown={:.3f}, blend={:.3f}; continuity z={:.3f}m aim={:.3f}rad",
    config.single_observation_time, config.model_switch_debounce_time,
    config.model_switch_cooldown_time, config.switch_blend_time,
    config.switch_max_z_jump, config.switch_max_aim_jump);
  RCLCPP_INFO(rclcpp::get_logger("Tracker"),
              "跟踪器初始化完成 - 敌方颜色: %s",
              enemy_color_str.c_str());
  if (single_plate_debug_) {
    RCLCPP_WARN(
      rclcpp::get_logger("Tracker"),
      "single_plate_debug 已启用：强制普通目标使用单装甲板模型，并跳过发散与 NIS 重置，仅用于调试");
  }
}

void Tracker::apply_target_config(predict::Target & target) const
{
  target.single_plate_threshold = single_plate_threshold_;
  target.omega_threshold = omega_threshold_;
  // Debug override must remain authoritative inside update(), not only after tracking.
  target.dual_model_enabled = config_.dual_model_enabled && !single_plate_debug_;
  target.model_switch_low_omega = config_.model_switch_low_omega;
  target.model_switch_high_omega = config_.model_switch_high_omega;
  target.model_switch_debounce_frames = config_.model_switch_debounce_frames;
  target.model_switch_cooldown_frames = config_.model_switch_cooldown_frames;
  target.inactive_resync_interval_frames = config_.inactive_resync_interval_frames;
  target.inactive_max_stale_frames = config_.inactive_max_stale_frames;
  target.vehicle_model_min_confidence = config_.vehicle_model_min_confidence;
  target.armor_model_min_confidence = config_.armor_model_min_confidence;
  target.vehicle_nis_fail_rate_threshold = config_.vehicle_nis_fail_rate_threshold;
  target.armor_nis_fail_rate_threshold = config_.armor_nis_fail_rate_threshold;
  target.switch_max_xy_jump = config_.switch_max_xy_jump;
  target.switch_max_yaw_jump = config_.switch_max_yaw_jump;
  target.switch_blend_frames = config_.switch_blend_frames;
  target.single_observation_time = config_.single_observation_time;
  target.model_switch_debounce_time = config_.model_switch_debounce_time;
  target.model_switch_cooldown_time = config_.model_switch_cooldown_time;
  target.switch_blend_time = config_.switch_blend_time;
  target.switch_max_z_jump = config_.switch_max_z_jump;
  target.switch_max_aim_jump = config_.switch_max_aim_jump;
  target.q_h = config_.q_h;
  target.max_var_h = config_.max_var_h;
  target.unobs_timeout = config_.unobs_timeout;
  target.geom_var_threshold = config_.geom_var_threshold;
  target.radius_margin = config_.radius_margin;
  target.vehicle_nis_warn_rate = config_.vehicle_nis_warn_rate;
  target.single_assoc_max_xy = config_.single_assoc_max_xy;
  target.single_assoc_max_yaw = config_.single_assoc_max_yaw;
}

std::string Tracker::state() const { return state_; }

void Tracker::inject_uv_context()
{
  // 只对普通 Target 注入（OutpostTarget 保持原 YPDA 单板路径）。solver_ 生命周期覆盖 target_。
  if (auto * normal = std::get_if<predict::Target>(&target_)) {
    normal->set_uv_context(
      &solver_, use_uv_observation_, uv_pixel_std_, radius_min_, radius_max_,
      uv_jacobian_analytic_);
  }
}

std::list<TargetVariant> Tracker::track(
  std::list<Armors> & armors,
  std::chrono::steady_clock::time_point t,
  bool use_enemy_color,
  const Eigen::Vector3d & self_vel)
{
  auto dt = utils::delta_time(t, last_timestamp_);
  last_timestamp_ = t;

  // 检测是否长时间无数据（可能相机离线）
  if (state_ != "lost" && dt > 0.1) {
    RCLCPP_WARN(rclcpp::get_logger("Tracker"),
                "时间间隔过长 (%.3fs)，重置为lost状态", dt);
    state_ = "lost";
    mislabel_fallback_count_ = 0;
  }

  // 根据配置过滤敌方装甲板
  if (use_enemy_color) {
    armors.remove_if([this](Armors & a) {
      return a.color != enemy_color_;
    });
  }

  // 按距离图像中心排序（优先使用与分辨率解耦的归一化 center_norm，整批一致回退保证严格弱序）
  const bool all_have_valid_center_norm = std::all_of(
    armors.begin(), armors.end(), [](const Armors & a) {
      return std::isfinite(a.center_norm.x) && std::isfinite(a.center_norm.y) &&
             (a.center_norm.x > 0.0f || a.center_norm.y > 0.0f);
    });
  if (all_have_valid_center_norm) {
    const cv::Point2f norm_center(0.5f, 0.5f);
    armors.sort([&norm_center](const Armors & a, const Armors & b) {
      return cv::norm(a.center_norm - norm_center) < cv::norm(b.center_norm - norm_center);
    });
  } else {
    const cv::Point2f fallback_center(720.0f, 540.0f);
    armors.sort([&fallback_center](const Armors & a, const Armors & b) {
      return cv::norm(a.center - fallback_center) < cv::norm(b.center - fallback_center);
    });
  }

  // 按优先级排序
  armors.sort([](Armors & a, Armors & b) {
    return a.rank < b.rank;
  });

  bool found = false;

  if (state_ == "lost") {
    mislabel_fallback_count_ = 0;
    found = set_target(armors, t);
  } else {
    found = update_target(armors, t, self_vel);
  }

  state_machine(found);

  // 发散检测
  const bool skip_model_consistency_checks = single_plate_debug_ && !is_tracking_outpost_;

  if ((state_ == "tracking" || state_ == "temp_lost") && !skip_model_consistency_checks) {
    bool diverged = std::visit([](auto & target) { return target.diverged(); }, target_);
    if (diverged) {
      RCLCPP_WARN(rclcpp::get_logger("Tracker"),
                  "目标状态发散（当前状态: %s），重置为lost",
                  state_.c_str());
      state_ = "lost";
      detect_count_ = 0;
      temp_lost_count_ = 0;
      return {};
    }
  }

  // 收敛效果检测
  if (state_ == "tracking" && !skip_model_consistency_checks) {
    bool converged = std::visit([](auto & target) { return target.convergened(); }, target_);
    if (converged) {
      // NIS 失败率检测：普通目标看当前激活模型（单板模式下不再被非激活整车 EKF 拖累）；
      // 前哨站保持原「最近 window_size 次更新失败率 ≥ 40%」语义。
      double rate = 0.0;
      double threshold = 0.4;
      const char * model = "Outpost11D";
      if (const auto * normal = std::get_if<predict::Target>(&target_)) {
        rate = normal->active_nis_failure_rate();
        const bool single = normal->active_model() == predict::TrackingModelType::SingleArmor;
        threshold = single ? config_.armor_nis_fail_rate_threshold : config_.vehicle_nis_fail_rate_threshold;
        model = single ? "SingleArmor" : "Vehicle11D";
      } else {
        const auto & ekf = std::visit([](auto & target) -> const motion_model::ExtendedKalmanFilter & {
          return target.ekf();
        }, target_);
        const int failures = std::accumulate(
          ekf.recent_nis_failures.begin(), ekf.recent_nis_failures.end(), 0);
        rate = ekf.window_size > 0 ? static_cast<double>(failures) / ekf.window_size : 1.0;
      }

      if (rate >= threshold) {
        RCLCPP_WARN(rclcpp::get_logger("Tracker"),
                    "NIS失败率过高 (model=%s, rate=%.3f, threshold=%.3f), 重置为lost",
                    model, rate, threshold);
        state_ = "lost";
        detect_count_ = 0;
        temp_lost_count_ = 0;
        return {};
      }
    }
  }

  if (state_ == "lost") {
    return {};
  }

  if (single_plate_debug_) {
    if (auto * target = std::get_if<predict::Target>(&target_)) {
      target->force_single_armor_model_debug();
    }
  }

  std::list<TargetVariant> targets = {target_};
  return targets;
}

void Tracker::state_machine(bool found)
{
  pre_state_ = state_;  // 保存前一状态用于调试
  
  if (state_ == "lost") {
    if (found) {
      state_ = "detecting";
      detect_count_ = 1;
      detect_fail_count_ = 0;  // 重置失败计数
      RCLCPP_INFO(rclcpp::get_logger("Tracker"), "状态转换: lost -> detecting");
    }
  }
  else if (state_ == "detecting") {
    if (found) {
      detect_count_++;
      detect_fail_count_ = 0;  // 成功时重置失败计数

      // 前哨站使用独立的最小检测次数
      int required_count = is_tracking_outpost_ ? outpost_min_detect_count_ : min_detect_count_;
      if (detect_count_ >= required_count) {
        state_ = "tracking";
        RCLCPP_INFO(rclcpp::get_logger("Tracker"),
                    "状态转换: detecting -> tracking (检测次数: %d, 前哨站: %s)",
                    detect_count_, is_tracking_outpost_ ? "是" : "否");
      }
    } else {
      // 前哨站特判：允许一定次数的检测失败
      if (is_tracking_outpost_) {
        detect_fail_count_++;
        if (detect_fail_count_ > outpost_detect_fail_tolerance_) {
          detect_count_ = 0;
          detect_fail_count_ = 0;
          state_ = "lost";
          RCLCPP_INFO(rclcpp::get_logger("Tracker"),
                      "状态转换: detecting -> lost (前哨站失败次数超限: %d)",
                      outpost_detect_fail_tolerance_);
        }
        // 否则保持detecting状态，继续等待
      } else {
        // 普通目标：一帧失败就重置
        detect_count_ = 0;
        state_ = "lost";
        RCLCPP_INFO(rclcpp::get_logger("Tracker"), "状态转换: detecting -> lost");
      }
    }
  }
  else if (state_ == "tracking") {
    if (!found) {
      temp_lost_count_ = 1;
      state_ = "temp_lost";
      RCLCPP_DEBUG(rclcpp::get_logger("Tracker"), "状态转换: tracking -> temp_lost");
    }
  }
  else if (state_ == "switching") {
    if (found) {
      state_ = "detecting";
      detect_count_ = 1;
    } else {
      temp_lost_count_++;
      if (temp_lost_count_ > 200) {
        state_ = "lost";
        RCLCPP_INFO(rclcpp::get_logger("Tracker"), "状态转换: switching -> lost");
      }
    }
  }
  else if (state_ == "temp_lost") {
    if (found) {
      state_ = "tracking";
      temp_lost_count_ = 0;
      RCLCPP_DEBUG(rclcpp::get_logger("Tracker"), "状态转换: temp_lost -> tracking");
    } else {
      temp_lost_count_++;

      // 根据目标类型设置不同的丢失容忍度
      if (is_tracking_outpost_) {
        max_temp_lost_count_ = outpost_max_temp_lost_count_;
      } else {
        max_temp_lost_count_ = normal_temp_lost_count_;
      }

      if (temp_lost_count_ > max_temp_lost_count_) {
        state_ = "lost";
        RCLCPP_INFO(rclcpp::get_logger("Tracker"),
                    "状态转换: temp_lost -> lost (丢失计数: %d/%d)",
                    temp_lost_count_, max_temp_lost_count_);
      }
    }
  }
}

bool Tracker::set_target(std::list<Armors> & armors,
                         std::chrono::steady_clock::time_point t)
{
  if (armors.empty()) {
    return false;
  }

  auto & armor = armors.front();

  double timestamp = std::chrono::duration<double>(t.time_since_epoch()).count();
  solver::Armor_pose armor_pose = solver_.processArmor(armor, timestamp);

  utils::logger()->debug(
    "【Target构造】接收装甲板数据:\n"
    "  装甲板ID: {}, 类型: {}\n"
    "  相机坐标: [{:.3f}, {:.3f}, {:.3f}]\n"
    "  云台坐标: [{:.3f}, {:.3f}, {:.3f}]\n"
    "  世界坐标: [{:.3f}, {:.3f}, {:.3f}]\n"
    "  世界球坐标: [yaw={:.3f}rad, pitch={:.3f}rad, distance={:.3f}m]\n"
    "  云台姿态: [yaw={:.3f}, pitch={:.3f}, roll={:.3f}]rad\n"
    "  世界姿态: [yaw={:.3f}, pitch={:.3f}, roll={:.3f}]rad",
    static_cast<int>(armor_pose.id),
    static_cast<int>(armor_pose.type),
    armor_pose.camera_position[0], armor_pose.camera_position[1], armor_pose.camera_position[2],
    armor_pose.gimbal_position[0], armor_pose.gimbal_position[1], armor_pose.gimbal_position[2],
    armor_pose.world_position[0], armor_pose.world_position[1], armor_pose.world_position[2],
    armor_pose.world_spherical.yaw, armor_pose.world_spherical.pitch, armor_pose.world_spherical.distance,
    armor_pose.gimbal_orientation.yaw, armor_pose.gimbal_orientation.pitch, armor_pose.gimbal_orientation.roll,
    armor_pose.world_orientation.yaw, armor_pose.world_orientation.pitch, armor_pose.world_orientation.roll
  );

  if (!solver_.getLastPnPResult().success) {
    RCLCPP_WARN(rclcpp::get_logger("Tracker"),
                "PnP解算失败，无法初始化目标");
    return false;
  }

  // 平衡步兵特殊处理
  bool is_balance = (armor_pose.type == armor_auto_aim::ArmorType::big) &&
                   (armor_pose.id == armor_auto_aim::ArmorName::three ||
                    armor_pose.id == armor_auto_aim::ArmorName::four ||
                    armor_pose.id == armor_auto_aim::ArmorName::five);

  if (is_balance) {
    Eigen::VectorXd P0_dig(11);
    P0_dig << 1, 64, 1, 64, 1, 64, 0.4, 100, 1, 2, 2;
    target_ = predict::Target(armor_pose, t, 0.2, 2, P0_dig);
    is_tracking_outpost_ = false;
    RCLCPP_INFO(rclcpp::get_logger("Tracker"),
                "初始化平衡步兵目标 (ID: %d)", static_cast<int>(armor_pose.id));
  }
  else if (armor_pose.id == armor_auto_aim::ArmorName::outpost) {
    // 前哨站：使用 OutpostTarget
    Eigen::VectorXd P0_dig(11);
    // cx vx cy vy cz vz θ ω r h1 h2
    P0_dig << 1, 64, 1, 64, 1, 81, 0.4, 100, 1e-4, 0.1, 0.1;
    target_ = predict::OutpostTarget(armor_pose, t, 0.2765, P0_dig);
    is_tracking_outpost_ = true;
    RCLCPP_INFO(rclcpp::get_logger("Tracker"), "初始化前哨站目标 (OutpostTarget)");
  }
  else if (armor_pose.id == armor_auto_aim::ArmorName::base) {
    Eigen::VectorXd P0_dig(11);
    P0_dig << 1, 64, 1, 64, 1, 64, 0.4, 100, 1e-4, 0, 0;
    target_ = predict::Target(armor_pose, t, 0.3205, 3, P0_dig);
    is_tracking_outpost_ = false;
    RCLCPP_INFO(rclcpp::get_logger("Tracker"), "初始化基地目标");
  }
  else {
    Eigen::VectorXd P0_dig(11);
    P0_dig << 1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1;
    target_ = predict::Target(armor_pose, t, 0.24, 4, P0_dig);
    is_tracking_outpost_ = false;
    RCLCPP_INFO(rclcpp::get_logger("Tracker"),
                "初始化标准步兵目标 (ID: %d)", static_cast<int>(armor_pose.id));
  }

  // 给 Target 类型设置单板模式参数（OutpostTarget 不受影响）
  if (auto * t = std::get_if<predict::Target>(&target_)) {
    apply_target_config(*t);
  }
  inject_uv_context();  // 构造后即注入，供后续 update 与（Phase 4）π 消歧使用
  // §9-E 初始化 π 歧义消解：仅 uv 模式，用可见板数最大化选朝向，减少初始 yaw 选反。
  if (use_uv_observation_) {
    if (auto * normal = std::get_if<predict::Target>(&target_)) {
      normal->disambiguate_pi();
    }
  }

  return true;
}

bool Tracker::update_target(std::list<Armors> & armors,
                           std::chrono::steady_clock::time_point t,
                           const Eigen::Vector3d & self_vel)
{
  // 先进行预测（普通 Target 与 OutpostTarget 统一注入自车帧间速度，使 EKF 速度状态与自车机动解耦）
  std::visit([t, &self_vel](auto & target) { target.predict(t, self_vel); }, target_);

  // 获取目标名称和类型
  auto target_name = std::visit([](auto & target) { return target.name; }, target_);
  auto target_type = std::visit([](auto & target) { return target.armor_type; }, target_);

  // 收集所有匹配当前目标 name+type 的装甲板
  std::vector<Armors *> matched;
  for (auto & armor : armors) {
    if (armor.name != static_cast<int>(target_name)) continue;
    if (armor.type != target_type) continue;
    matched.push_back(&armor);
  }

  if (matched.empty()) {
    // 严格 3D 空间+朝向+可见性门控的短时数字误判容错：
    // 仅在普通车辆已进入 tracking/temp_lost 后，连续最多容忍 2 帧精确 name+type 失配；
    // 候选筛查走 solveArmorPoseReadOnly 不污染 Solver 最近状态，通过全部门控后直接 commit 避免重复 PnP/Yaw 优化。
    auto * normal = std::get_if<predict::Target>(&target_);
    constexpr int kMaxConsecutiveMislabelFallback = 2;
    if (
      normal && !is_tracking_outpost_ && target_name != armor_auto_aim::ArmorName::base &&
      (state_ == "tracking" || state_ == "temp_lost") &&
      mislabel_fallback_count_ < kMaxConsecutiveMislabelFallback && !armors.empty()) {
      constexpr double kMaxMislabelAssocDistM = 0.18;
      constexpr double kMaxMislabelYawDiffRad = 0.70;
      const auto pred_plates = normal->armor_xyza_list();
      const double timestamp = std::chrono::duration<double>(t.time_since_epoch()).count();
      const int n_plates = static_cast<int>(pred_plates.size());
      std::vector<bool> has_best_per_slot(n_plates, false);
      std::vector<solver::Armor_pose> best_pose_per_slot(n_plates);
      std::vector<solver::PnPResult> best_pnp_per_slot(n_plates);
      std::vector<double> best_dist_per_slot(n_plates, kMaxMislabelAssocDistM + 1.0);

      for (auto & armor : armors) {
        if (armor.type != target_type) continue;
        if (armor.name == armor_auto_aim::ArmorName::not_armor ||
            armor.name == armor_auto_aim::ArmorName::outpost ||
            armor.name == armor_auto_aim::ArmorName::base) {
          continue;
        }
        // 候选解算时使用已锁定目标的真实编号，防止英雄大装甲误判为大 3/4/5 时被 Solver 跳过 YawOptimizer
        armor_auto_aim::Armor candidate = armor;
        candidate.name = target_name;
        solver::PnPResult pnp_res;
        const solver::Armor_pose pose = solver_.solveArmorPoseReadOnly(candidate, timestamp, pnp_res);
        if (!pnp_res.success || !pose.world_position.allFinite()) continue;

        int best_slot = -1;
        double best_dist = kMaxMislabelAssocDistM + 1.0;
        for (int i = 0; i < n_plates; ++i) {
          if (normal->single_plate_mode && i != normal->last_id) continue;
          if (!pred_plates[i].allFinite()) continue;
          // 仅允许匹配面向相机的可见预测板（排除背向板）
          const double d_xy = std::hypot(pred_plates[i][0], pred_plates[i][1]);
          if (d_xy <= 1e-6) continue;
          const double cos_inc =
            (pred_plates[i][0] * std::cos(pred_plates[i][3]) +
             pred_plates[i][1] * std::sin(pred_plates[i][3])) / d_xy;
          if (cos_inc <= 0.0) continue;
          const double yaw_diff =
            std::abs(utils::limit_rad(pose.world_orientation.yaw - pred_plates[i][3]));
          if (yaw_diff > kMaxMislabelYawDiffRad) continue;
          const Eigen::Vector3d p(pred_plates[i][0], pred_plates[i][1], pred_plates[i][2]);
          const double d = (pose.world_position - p).norm();
          if (d <= kMaxMislabelAssocDistM && d < best_dist) {
            best_dist = d;
            best_slot = i;
          }
        }
        if (best_slot >= 0 && best_dist < best_dist_per_slot[best_slot]) {
          best_dist_per_slot[best_slot] = best_dist;
          best_pose_per_slot[best_slot] = pose;
          best_pnp_per_slot[best_slot] = pnp_res;
          has_best_per_slot[best_slot] = true;
        }
      }

      std::vector<solver::Armor_pose> fallback_poses;
      for (int i = 0; i < n_plates; ++i) {
        if (!has_best_per_slot[i]) continue;
        solver::Armor_pose pose = best_pose_per_slot[i];
        pose.id = target_name;
        solver_.commitArmorPose(pose, best_pnp_per_slot[i]);
        fallback_poses.push_back(std::move(pose));
      }
      if (!fallback_poses.empty()) {
        ++mislabel_fallback_count_;
        inject_uv_context();
        normal->update(fallback_poses);
        return true;
      }
    }
    if (normal) {
      normal->update(std::vector<solver::Armor_pose>{});
    }
    return false;
  }

  double timestamp = std::chrono::duration<double>(t.time_since_epoch()).count();

  // 普通 Target：每帧用上全部可见装甲板序贯更新（对每块 PnP，成功的收集后一次性喂进 EKF）。
  // OutpostTarget：保持单块（其自带马氏距离匹配路径）。
  if (auto * normal = std::get_if<predict::Target>(&target_)) {
    std::vector<solver::Armor_pose> poses;
    poses.reserve(matched.size());
    for (auto * armor : matched) {
      solver::Armor_pose pose = solver_.processArmor(*armor, timestamp);
      if (solver_.getLastPnPResult().success) {
        poses.push_back(pose);
      }
    }
    if (poses.empty()) {
      normal->update(std::vector<solver::Armor_pose>{});
      return false;
    }
    mislabel_fallback_count_ = 0;
    inject_uv_context();  // 每帧注入 uv 观测上下文（重投影能力 + 参数）
    normal->update(poses);
    return true;
  }

  // OutpostTarget：沿用原「最左一块」单板路径。
  Armors * best_armor = nullptr;
  double min_center_x = 1e10;
  for (auto * armor : matched) {
    if (!best_armor || armor->center.x < min_center_x) {
      best_armor = armor;
      min_center_x = armor->center.x;
    }
  }

  solver::Armor_pose armor_pose = solver_.processArmor(*best_armor, timestamp);
  if (!solver_.getLastPnPResult().success) {
    return false;
  }

  mislabel_fallback_count_ = 0;
  if (auto * outpost = std::get_if<predict::OutpostTarget>(&target_)) {
    const int updates_before = outpost->ekf().update_count();
    outpost->update(armor_pose);
    // 门控拒收帧不计作有效更新，避免 detecting/temp_lost 状态机误转换
    return outpost->ekf().update_count() > updates_before;
  }
  std::visit([&armor_pose](auto & target) { target.update(armor_pose); }, target_);

  return true;
}

}  // namespace tracker
