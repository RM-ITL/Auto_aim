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
  config_(config),
  last_timestamp_(std::chrono::steady_clock::now())
{
  // 字段从 SubConfig 注入，行为与原 yaml["Tracker"] 读取字节级一致。
  const std::string & enemy_color_str = config.enemy_color;
  const auto init_color = (enemy_color_str == "red") ?
                          armor_auto_aim::Color::red :
                          armor_auto_aim::Color::blue;
  enemy_color_.store(init_color, std::memory_order_relaxed);
  last_applied_enemy_color_ = init_color;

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
  utils::logger()->info(
    "[Tracker] spatial/time guards         = max_same_id_dist={:.2f}m init_dist<={:.2f}m init_z=[{:.2f},{:.2f}]m max_temp_lost_time={:.3f}s auto_color={}",
    config.max_same_id_center_dist_m, config.max_init_distance_m,
    config.init_z_min_m, config.init_z_max_m, config.max_temp_lost_time,
    config.auto_enemy_color_from_referee);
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

std::string Tracker::state() const { return cur_.state; }

void Tracker::set_enemy_color(armor_auto_aim::Color color)
{
  if (color != armor_auto_aim::Color::red && color != armor_auto_aim::Color::blue) {
    RCLCPP_WARN(
      rclcpp::get_logger("Tracker"),
      "忽略非法敌方颜色设置请求 (color=%d)，仅接受 red/blue",
      static_cast<int>(color));
    return;
  }
  enemy_color_.store(color, std::memory_order_release);
}

void Tracker::reset()
{
  cur_.reset_to_lost();
  standby_.reset_to_lost();
}

void Tracker::inject_uv_context(TrackSlot & slot)
{
  // 只对普通 Target 注入（OutpostTarget 保持原 YPDA 单板路径）。solver_ 生命周期覆盖槽位。
  if (auto * normal = std::get_if<predict::Target>(&slot.target)) {
    normal->set_uv_context(
      &solver_, use_uv_observation_, uv_pixel_std_, radius_min_, radius_max_,
      uv_jacobian_analytic_);
  }
}

bool Tracker::check_slot_health(TrackSlot & slot, const char * slot_tag) const
{
  const bool skip_model_consistency_checks = single_plate_debug_ && !slot.is_tracking_outpost;
  if (skip_model_consistency_checks) {
    return true;
  }

  // 发散检测
  if (slot.state == "tracking" || slot.state == "temp_lost") {
    const bool diverged =
      std::visit([](const auto & target) { return target.diverged(); }, slot.target);
    if (diverged) {
      RCLCPP_WARN(
        rclcpp::get_logger("Tracker"),
        "[%s] 目标状态发散（当前状态: %s），重置为lost",
        slot_tag, slot.state.c_str());
      return false;
    }
  }

  // 收敛后 NIS 失败率检测
  if (slot.state == "tracking") {
    const bool converged =
      std::visit([](auto & target) { return target.convergened(); }, slot.target);
    if (converged) {
      // 普通目标看当前激活模型（单板模式下不再被非激活整车 EKF 拖累）；
      // 前哨站保持原「最近 window_size 次更新失败率 ≥ 40%」语义。
      double rate = 0.0;
      double threshold = 0.4;
      const char * model = "Outpost11D";
      if (const auto * normal = std::get_if<predict::Target>(&slot.target)) {
        rate = normal->active_nis_failure_rate();
        const bool single = normal->active_model() == predict::TrackingModelType::SingleArmor;
        threshold = single ? config_.armor_nis_fail_rate_threshold
                           : config_.vehicle_nis_fail_rate_threshold;
        model = single ? "SingleArmor" : "Vehicle11D";
      } else {
        const auto & ekf =
          std::visit([](const auto & target) -> const motion_model::ExtendedKalmanFilter & {
            return target.ekf();
          }, slot.target);
        const int failures = std::accumulate(
          ekf.recent_nis_failures.begin(), ekf.recent_nis_failures.end(), 0);
        rate = ekf.window_size > 0 ? static_cast<double>(failures) / ekf.window_size : 1.0;
      }

      if (rate >= threshold) {
        RCLCPP_WARN(
          rclcpp::get_logger("Tracker"),
          "[%s] NIS失败率过高 (model=%s, rate=%.3f, threshold=%.3f), 重置为lost",
          slot_tag, model, rate, threshold);
        return false;
      }
    }
  }

  return true;
}

std::list<TargetVariant> Tracker::track(
  std::list<Armors> & armors,
  std::chrono::steady_clock::time_point t,
  bool use_enemy_color,
  const Eigen::Vector3d & self_vel,
  std::optional<armor_auto_aim::Color> active_color_override)
{
  auto dt = utils::delta_time(t, last_timestamp_);
  last_timestamp_ = t;

  // 入口单次采样动态敌方颜色：若调用方传入同帧合法 red/blue 快照则直接复用，消除 detect()/track() 跨线程变色撕裂；
  // 否则读取原子状态。若相对上次生效颜色发生变化，立即强清主备双槽旧目标并打 WARN。
  const bool has_valid_override =
    active_color_override.has_value() &&
    (*active_color_override == armor_auto_aim::Color::red ||
     *active_color_override == armor_auto_aim::Color::blue);
  const auto active_color =
    has_valid_override ? *active_color_override
                       : enemy_color_.load(std::memory_order_acquire);
  if (active_color != last_applied_enemy_color_) {
    RCLCPP_WARN(
      rclcpp::get_logger("Tracker"),
      "检测到敌方颜色切换 (%s -> %s)，立即清空主备双槽旧目标",
      last_applied_enemy_color_ == armor_auto_aim::Color::red ? "red" : "blue",
      active_color == armor_auto_aim::Color::red ? "red" : "blue");
    cur_.reset_to_lost();
    standby_.reset_to_lost();
    last_applied_enemy_color_ = active_color;
  }

  // 检测是否长时间无数据（可能相机离线）
  if ((cur_.state != "lost" || standby_.state != "lost") && dt > 0.1) {
    RCLCPP_WARN(rclcpp::get_logger("Tracker"),
                "时间间隔过长 (%.3fs)，重置主备双槽为lost状态", dt);
    cur_.reset_to_lost();
    standby_.reset_to_lost();
  }

  // 根据配置过滤敌方装甲板
  if (use_enemy_color) {
    armors.remove_if([active_color](Armors & a) {
      return a.color != active_color;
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

  // 1) 先推进主槽 cur_
  const bool cur_was_lost = (cur_.state == "lost");
  const bool cur_was_outpost = cur_.is_tracking_outpost;
  const auto cur_name_before =
    cur_was_lost
      ? armor_auto_aim::ArmorName::not_armor
      : std::visit([](const auto & target) { return target.name; }, cur_.target);

  bool found = false;
  if (cur_was_lost) {
    standby_.reset_to_lost();
    cur_.mislabel_fallback_count = 0;
    found = set_target(cur_, armors, t, /*read_only=*/false);
  } else {
    found = update_target(cur_, armors, t, self_vel, /*allow_mislabel_fallback=*/true, /*read_only=*/false);
  }

  state_machine(cur_, found, "cur", t);

  if (!check_slot_health(cur_, "cur")) {
    cur_.reset_to_lost();
  }

  // 2) 双缓冲平滑换目标（借鉴 awakening cur/pre 槽位）：
  //    - 主槽稳定 tracking 或正在 detecting：清空备槽，零额外算力开销；
  //    - 主槽处于 temp_lost（且非前哨站守株待兔期）：用只读 PnP 在备槽预热新目标（零污染 Solver 最近位姿），
  //      待备槽连续观测收敛到 tracking 且健康后无缝热切换，消除 max_temp_lost_count + min_detect_count 换靶死区；
  //    - 若主槽本帧刚由 temp_lost 超时/发散转为 lost 且备槽已有预热目标：立即推进并继承预热备槽，免去从零冷启动。
  if (cur_.state == "tracking" || cur_.state == "detecting") {
    if (standby_.state != "lost") {
      standby_.reset_to_lost();
    }
  } else if (cur_.state == "temp_lost") {
    if (cur_.is_tracking_outpost) {
      // 前哨站两板间存在固有 0.5–0.8 s 背面空窗，禁止路过小车在超时前抢占前哨站。
      if (standby_.state != "lost") {
        standby_.reset_to_lost();
      }
    } else {
      // 对称防篡位：非前哨站主槽处于短暂 temp_lost 时，禁止 standby 备槽用误分类的 outpost 预热并热接管车辆目标
      // （战场物理上车辆绝不会在 125 ms 遮挡内变成前哨站；若真切打前哨站，待主槽 lost 后正常建轨）。
      std::optional<SolvedRecord> standby_solved;
      bool standby_found = false;
      if (standby_.state == "lost") {
        standby_found = set_target(
          standby_, armors, t, /*read_only=*/true, /*exclude_slot=*/&cur_, &standby_solved,
          /*disallow_outpost=*/true);
      } else {
        standby_found = update_target(
          standby_, armors, t, self_vel, /*allow_mislabel_fallback=*/false,
          /*read_only=*/true, &standby_solved);
      }
      state_machine(standby_, standby_found, "standby", t);
      if (!check_slot_health(standby_, "standby")) {
        standby_.reset_to_lost();
      }
      if (standby_.state == "tracking" && !standby_.is_tracking_outpost) {
        const auto new_name =
          std::visit([](const auto & target) { return target.name; }, standby_.target);
        const int cur_temp_lost_now = cur_.temp_lost_count;
        const int warmed_frames = standby_.detect_count;
        cur_ = std::move(standby_);
        standby_.reset_to_lost();
        if (standby_solved.has_value()) {
          solver_.commitArmorPose(standby_solved->first, standby_solved->second);
        }
        RCLCPP_INFO(
          rclcpp::get_logger("Tracker"),
          "双缓冲平滑换目标: %s -> %s (主槽 temp_lost=%d, 备槽预热=%d 帧)",
          armor_auto_aim::armor_name_to_string(cur_name_before).c_str(),
          armor_auto_aim::armor_name_to_string(new_name).c_str(),
          cur_temp_lost_now, warmed_frames);
      }
    }
  } else if (cur_.state == "lost" && !cur_was_lost && !cur_was_outpost && standby_.state != "lost") {
    // 主槽本帧刚超时/发散转为 lost，推进已有预热备槽并直接接管，保留已累积的滤波与 detect_count。
    std::optional<SolvedRecord> standby_solved;
    const bool standby_found = update_target(
      standby_, armors, t, self_vel, /*allow_mislabel_fallback=*/false,
      /*read_only=*/true, &standby_solved);
    state_machine(standby_, standby_found, "standby", t);
    if (!check_slot_health(standby_, "standby")) {
      standby_.reset_to_lost();
    }
    if (!standby_.is_tracking_outpost &&
        (standby_.state == "tracking" || (standby_.state == "detecting" && standby_found))) {
      const auto new_name =
        std::visit([](const auto & target) { return target.name; }, standby_.target);
      const std::string promoted_state = standby_.state;
      const int warmed_frames = standby_.detect_count;
      cur_ = std::move(standby_);
      standby_.reset_to_lost();
      if (standby_solved.has_value()) {
        solver_.commitArmorPose(standby_solved->first, standby_solved->second);
      }
      RCLCPP_INFO(
        rclcpp::get_logger("Tracker"),
        "主槽退出后双缓冲热接管: %s -> %s (状态=%s, 备槽预热=%d 帧)",
        armor_auto_aim::armor_name_to_string(cur_name_before).c_str(),
        armor_auto_aim::armor_name_to_string(new_name).c_str(),
        promoted_state.c_str(), warmed_frames);
    } else {
      standby_.reset_to_lost();
    }
  } else if (cur_.state == "lost") {
    standby_.reset_to_lost();
  }

  if (cur_.state == "lost") {
    return {};
  }

  if (single_plate_debug_) {
    if (auto * target = std::get_if<predict::Target>(&cur_.target)) {
      target->force_single_armor_model_debug();
    }
  }

  std::list<TargetVariant> targets = {cur_.target};
  return targets;
}

void Tracker::state_machine(
  TrackSlot & slot, bool found, const char * slot_tag,
  std::chrono::steady_clock::time_point t)
{
  slot.pre_state = slot.state;  // 保存前一状态用于调试

  if (slot.state == "lost") {
    if (found) {
      slot.state = "detecting";
      slot.detect_count = 1;
      slot.detect_fail_count = 0;  // 重置失败计数
      RCLCPP_INFO(rclcpp::get_logger("Tracker"), "[%s] 状态转换: lost -> detecting", slot_tag);
    }
  }
  else if (slot.state == "detecting") {
    if (found) {
      slot.detect_count++;
      slot.detect_fail_count = 0;  // 成功时重置失败计数

      // 前哨站使用独立的最小检测次数
      const int required_count =
        slot.is_tracking_outpost ? outpost_min_detect_count_ : min_detect_count_;
      if (slot.detect_count >= required_count) {
        slot.state = "tracking";
        RCLCPP_INFO(
          rclcpp::get_logger("Tracker"),
          "[%s] 状态转换: detecting -> tracking (检测次数: %d, 前哨站: %s)",
          slot_tag, slot.detect_count, slot.is_tracking_outpost ? "是" : "否");
      }
    } else {
      // 前哨站特判：允许一定次数的检测失败
      if (slot.is_tracking_outpost) {
        slot.detect_fail_count++;
        if (slot.detect_fail_count > outpost_detect_fail_tolerance_) {
          slot.detect_count = 0;
          slot.detect_fail_count = 0;
          slot.state = "lost";
          RCLCPP_INFO(
            rclcpp::get_logger("Tracker"),
            "[%s] 状态转换: detecting -> lost (前哨站失败次数超限: %d)",
            slot_tag, outpost_detect_fail_tolerance_);
        }
        // 否则保持detecting状态，继续等待
      } else {
        // 普通目标：一帧失败就重置
        slot.detect_count = 0;
        slot.state = "lost";
        RCLCPP_INFO(rclcpp::get_logger("Tracker"), "[%s] 状态转换: detecting -> lost", slot_tag);
      }
    }
  }
  else if (slot.state == "tracking") {
    if (!found) {
      slot.temp_lost_count = 1;
      slot.temp_lost_start_time = t;
      slot.state = "temp_lost";
      RCLCPP_DEBUG(rclcpp::get_logger("Tracker"), "[%s] 状态转换: tracking -> temp_lost", slot_tag);
    }
  }
  else if (slot.state == "temp_lost") {
    if (found) {
      slot.state = "tracking";
      slot.temp_lost_count = 0;
      slot.temp_lost_start_time.reset();
      RCLCPP_DEBUG(rclcpp::get_logger("Tracker"), "[%s] 状态转换: temp_lost -> tracking", slot_tag);
    } else {
      slot.temp_lost_count++;

      // 非前哨站目标在 max_temp_lost_time > 0 时按图像单调时间戳判超时（解耦帧率波动）；
      // max_temp_lost_time == 0 或前哨站保持原有帧计数语义。
      if (!slot.is_tracking_outpost && config_.max_temp_lost_time > 0.0) {
        if (!slot.temp_lost_start_time.has_value()) {
          slot.temp_lost_start_time = t;
        }
        const double elapsed_lost = utils::delta_time(t, *slot.temp_lost_start_time);
        if (!std::isfinite(elapsed_lost) || elapsed_lost < 0.0) {
          slot.state = "lost";
          slot.temp_lost_start_time.reset();
          RCLCPP_WARN(
            rclcpp::get_logger("Tracker"),
            "[%s] 状态转换: temp_lost -> lost (检测到时钟回拨/非法耗时: %.3fs，按 fail-closed 清零)",
            slot_tag, elapsed_lost);
        } else if (elapsed_lost >= config_.max_temp_lost_time) {
          slot.state = "lost";
          slot.temp_lost_start_time.reset();
          RCLCPP_INFO(
            rclcpp::get_logger("Tracker"),
            "[%s] 状态转换: temp_lost -> lost (丢失时长: %.3fs/%.3fs, 帧数=%d)",
            slot_tag, elapsed_lost, config_.max_temp_lost_time, slot.temp_lost_count);
        }
      } else {
        // 根据目标类型设置不同的丢失容忍度（使用局部变量避免双槽互相覆盖）
        const int max_lost =
          slot.is_tracking_outpost ? outpost_max_temp_lost_count_ : normal_temp_lost_count_;

        if (slot.temp_lost_count > max_lost) {
          slot.state = "lost";
          slot.temp_lost_start_time.reset();
          RCLCPP_INFO(
            rclcpp::get_logger("Tracker"),
            "[%s] 状态转换: temp_lost -> lost (丢失计数: %d/%d)",
            slot_tag, slot.temp_lost_count, max_lost);
        }
      }
    }
  }
}

bool Tracker::set_target(
  TrackSlot & slot,
  std::list<Armors> & armors,
  std::chrono::steady_clock::time_point t,
  bool read_only,
  const TrackSlot * exclude_slot,
  std::optional<SolvedRecord> * out_last_solved,
  bool disallow_outpost)
{
  if (armors.empty()) {
    return false;
  }

  const bool has_exclude = (exclude_slot != nullptr && exclude_slot->state != "lost");
  const auto exclude_name =
    has_exclude
      ? std::visit([](const auto & target) { return target.name; }, exclude_slot->target)
      : armor_auto_aim::ArmorName::not_armor;
  const auto exclude_type =
    has_exclude
      ? std::visit([](const auto & target) { return target.armor_type; }, exclude_slot->target)
      : armor_auto_aim::ArmorType::small;
  bool has_exclude_center = false;
  Eigen::Vector3d exclude_center = Eigen::Vector3d::Zero();
  if (has_exclude) {
    const Eigen::VectorXd ex =
      std::visit([](const auto & target) { return target.ekf_x(); }, exclude_slot->target);
    if (ex.size() >= 6 && ex.allFinite()) {
      exclude_center = Eigen::Vector3d(ex[0], ex[2], ex[4]);
      has_exclude_center = true;
    }
  }

  // 建轨候选排序中对贴近画幅边缘 < 15 px 的半残板降权（保持既有优先级与居中顺序，仅将贴边板后置）
  const int img_w = solver_.getImageWidth();
  const int img_h = solver_.getImageHeight();
  auto is_near_border = [img_w, img_h](const Armors & armor) -> bool {
    if (img_w <= 0 || img_h <= 0 || armor.points.size() < 4) return false;
    constexpr float kBorderMarginPx = 15.0f;
    const float max_x = static_cast<float>(img_w) - kBorderMarginPx;
    const float max_y = static_cast<float>(img_h) - kBorderMarginPx;
    for (int i = 0; i < 4; ++i) {
      if (
        armor.points[i].x < kBorderMarginPx || armor.points[i].x > max_x ||
        armor.points[i].y < kBorderMarginPx || armor.points[i].y > max_y)
      {
        return true;
      }
    }
    return false;
  };

  std::vector<Armors *> ordered_candidates;
  ordered_candidates.reserve(armors.size());
  for (auto & armor : armors) {
    if (!is_near_border(armor)) ordered_candidates.push_back(&armor);
  }
  for (auto & armor : armors) {
    if (is_near_border(armor)) ordered_candidates.push_back(&armor);
  }

  auto passes_init_bounds = [this](const solver::Armor_pose & p) -> bool {
    if (!p.world_position.allFinite()) return false;
    const double dist_m = p.world_position.norm();
    const double z_m = p.world_position.z();
    return std::isfinite(dist_m) && dist_m <= config_.max_init_distance_m &&
           std::isfinite(z_m) && z_m >= config_.init_z_min_m && z_m <= config_.init_z_max_m;
  };

  const double timestamp = std::chrono::duration<double>(t.time_since_epoch()).count();
  solver::Armor_pose armor_pose{};
  solver::PnPResult pnp_res{};
  const Armors * chosen_armor = nullptr;
  bool solved = false;

  for (auto * armor : ordered_candidates) {
    if (disallow_outpost && armor->name == armor_auto_aim::ArmorName::outpost) {
      continue;
    }
    solver::PnPResult cand_pnp{};
    solver::Armor_pose cand_pose = solver_.solveArmorPoseReadOnly(*armor, timestamp, cand_pnp);
    if (!cand_pnp.success) {
      if (!read_only) {
        RCLCPP_WARN(rclcpp::get_logger("Tracker"),
                    "PnP解算失败，尝试下一候选装甲板");
      }
      continue;
    }
    if (!passes_init_bounds(cand_pose)) {
      continue;
    }
    // 空间排除：仅当候选同 name+type 且距 exclude_slot 预测车心 <= max_same_id_center_dist_m 时跳过
    if (has_exclude && armor->name == exclude_name && armor->type == exclude_type) {
      if (
        !has_exclude_center ||
        (cand_pose.world_position - exclude_center).norm() <= config_.max_same_id_center_dist_m)
      {
        continue;
      }
    }
    armor_pose = std::move(cand_pose);
    pnp_res = cand_pnp;
    chosen_armor = armor;
    solved = true;
    break;
  }

  if (!solved) {
    if (!read_only) {
      RCLCPP_WARN(rclcpp::get_logger("Tracker"),
                  "PnP解算失败或候选未通过物理包围门控，无法初始化目标");
    }
    return false;
  }

  if (!read_only) {
    solver_.commitArmorPose(armor_pose, pnp_res);
  }
  if (out_last_solved != nullptr) {
    *out_last_solved = SolvedRecord{armor_pose, pnp_res};
  }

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

  // 平衡步兵特殊处理
  const bool is_balance = (armor_pose.type == armor_auto_aim::ArmorType::big) &&
                          (armor_pose.id == armor_auto_aim::ArmorName::three ||
                           armor_pose.id == armor_auto_aim::ArmorName::four ||
                           armor_pose.id == armor_auto_aim::ArmorName::five);

  if (is_balance) {
    Eigen::VectorXd P0_dig(11);
    P0_dig << 1, 64, 1, 64, 1, 64, 0.4, 100, 1, 2, 2;
    slot.target = predict::Target(armor_pose, t, 0.2, 2, P0_dig);
    slot.is_tracking_outpost = false;
    RCLCPP_INFO(rclcpp::get_logger("Tracker"),
                "初始化平衡步兵目标 (ID: %d, standby=%s)",
                static_cast<int>(armor_pose.id), read_only ? "是" : "否");
  }
  else if (armor_pose.id == armor_auto_aim::ArmorName::outpost) {
    // 前哨站：使用 OutpostTarget
    Eigen::VectorXd P0_dig(11);
    // cx vx cy vy cz vz θ ω r h1 h2
    P0_dig << 1, 64, 1, 64, 1, 81, 0.4, 100, 1e-4, 0.1, 0.1;
    slot.target = predict::OutpostTarget(armor_pose, t, 0.2765, P0_dig);
    slot.is_tracking_outpost = true;
    RCLCPP_INFO(rclcpp::get_logger("Tracker"),
                "初始化前哨站目标 (OutpostTarget, standby=%s)", read_only ? "是" : "否");
  }
  else if (armor_pose.id == armor_auto_aim::ArmorName::base) {
    Eigen::VectorXd P0_dig(11);
    P0_dig << 1, 64, 1, 64, 1, 64, 0.4, 100, 1e-4, 0, 0;
    slot.target = predict::Target(armor_pose, t, 0.3205, 3, P0_dig);
    slot.is_tracking_outpost = false;
    RCLCPP_INFO(rclcpp::get_logger("Tracker"),
                "初始化基地目标 (standby=%s)", read_only ? "是" : "否");
  }
  else {
    Eigen::VectorXd P0_dig(11);
    P0_dig << 1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1;
    slot.target = predict::Target(armor_pose, t, 0.24, 4, P0_dig);
    slot.is_tracking_outpost = false;
    RCLCPP_INFO(rclcpp::get_logger("Tracker"),
                "初始化标准步兵目标 (ID: %d, standby=%s)",
                static_cast<int>(armor_pose.id), read_only ? "是" : "否");
  }

  // 给 Target 类型设置单板模式参数（OutpostTarget 不受影响）
  if (auto * target = std::get_if<predict::Target>(&slot.target)) {
    apply_target_config(*target);
  }
  inject_uv_context(slot);  // 构造后即注入，供后续 update 与（Phase 4）π 消歧使用
  // §9-E 初始化 π 歧义消解：仅 uv 模式，用可见板数最大化选朝向，减少初始 yaw 选反。
  if (use_uv_observation_) {
    if (auto * normal = std::get_if<predict::Target>(&slot.target)) {
      normal->disambiguate_pi();
    }
  }

  // 首次建轨同帧双板解析初始化：对同 name+type 其余候选板走只读解算尝试正交双板建轨（零污染 Solver，失败无损退回单板初值）
  if (auto * normal = std::get_if<predict::Target>(&slot.target)) {
    if (!slot.is_tracking_outpost && chosen_armor != nullptr) {
      for (auto * other : ordered_candidates) {
        if (other == chosen_armor) continue;
        if (other->name != armor_pose.id || other->type != armor_pose.type) continue;
        solver::PnPResult dual_pnp{};
        const solver::Armor_pose dual_pose = solver_.solveArmorPoseReadOnly(*other, timestamp, dual_pnp);
        if (!dual_pnp.success || !passes_init_bounds(dual_pose)) continue;
        if (normal->try_init_from_dual_obs(armor_pose, dual_pose)) {
          break;
        }
      }
    }
  }

  return true;
}

bool Tracker::update_target(
  TrackSlot & slot,
  std::list<Armors> & armors,
  std::chrono::steady_clock::time_point t,
  const Eigen::Vector3d & self_vel,
  bool allow_mislabel_fallback,
  bool read_only,
  std::optional<SolvedRecord> * out_last_solved)
{
  // 先进行预测（普通 Target 与 OutpostTarget 统一注入自车帧间速度，使 EKF 速度状态与自车机动解耦）
  std::visit([t, &self_vel](auto & target) { target.predict(t, self_vel); }, slot.target);

  // 获取目标名称和类型
  auto target_name = std::visit([](auto & target) { return target.name; }, slot.target);
  auto target_type = std::visit([](auto & target) { return target.armor_type; }, slot.target);

  // 收集所有匹配当前目标 name+type 的装甲板
  std::vector<Armors *> matched;
  for (auto & armor : armors) {
    if (armor.name != static_cast<int>(target_name)) continue;
    if (armor.type != target_type) continue;
    matched.push_back(&armor);
  }

  if (matched.empty()) {
    // 严格 3D 空间+朝向+可见性门控的短时数字误判容错：
    // 仅在主槽普通车辆已进入 tracking/temp_lost 后，连续最多容忍 2 帧精确 name+type 失配；
    // 候选筛查走 solveArmorPoseReadOnly 不污染 Solver 最近状态，通过全部门控后直接 commit 避免重复 PnP/Yaw 优化。
    auto * normal = std::get_if<predict::Target>(&slot.target);
    constexpr int kMaxConsecutiveMislabelFallback = 2;
    if (
      allow_mislabel_fallback && normal && !slot.is_tracking_outpost &&
      target_name != armor_auto_aim::ArmorName::base &&
      (slot.state == "tracking" || slot.state == "temp_lost") &&
      slot.mislabel_fallback_count < kMaxConsecutiveMislabelFallback && !armors.empty()) {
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
      std::optional<SolvedRecord> last_fallback_candidate;
      for (int i = 0; i < n_plates; ++i) {
        if (!has_best_per_slot[i]) continue;
        solver::Armor_pose pose = best_pose_per_slot[i];
        pose.id = target_name;
        last_fallback_candidate = SolvedRecord{pose, best_pnp_per_slot[i]};
        fallback_poses.push_back(std::move(pose));
      }
      if (!fallback_poses.empty()) {
        inject_uv_context(slot);
        normal->update(fallback_poses);
        const bool accepted = normal->diag().valid_slot_count > 0;
        if (accepted) {
          if (last_fallback_candidate.has_value()) {
            if (!read_only) {
              solver_.commitArmorPose(
                last_fallback_candidate->first, last_fallback_candidate->second);
            }
            if (out_last_solved != nullptr) {
              *out_last_solved = *last_fallback_candidate;
            }
          }
          ++slot.mislabel_fallback_count;
        }
        return accepted;
      }
    }
    if (normal) {
      normal->update(std::vector<solver::Armor_pose>{});
    }
    return false;
  }

  const double timestamp = std::chrono::duration<double>(t.time_since_epoch()).count();

  // 普通 Target：先走只读解算过滤远距同号他车，再仅对通过 EKF 门控的本车板提交 Solver（零污染）。
  // OutpostTarget：保持单块（其自带马氏距离匹配路径）。
  if (auto * normal = std::get_if<predict::Target>(&slot.target)) {
    const Eigen::VectorXd x_pred = normal->ekf_x();
    const bool has_c_pred = (x_pred.size() >= 6 && x_pred.allFinite());
    const Eigen::Vector3d c_pred =
      has_c_pred ? Eigen::Vector3d(x_pred[0], x_pred[2], x_pred[4]) : Eigen::Vector3d::Zero();
    double effective_max_dist = config_.max_same_id_center_dist_m;
    if (slot.state == "temp_lost" && slot.temp_lost_start_time.has_value()) {
      const double raw_dt = utils::delta_time(t, *slot.temp_lost_start_time);
      const double temp_lost_dt = (std::isfinite(raw_dt) && raw_dt >= 0.0) ? raw_dt : 0.0;
      effective_max_dist = std::min(
        config_.max_same_id_center_dist_m + 2.5 * temp_lost_dt,
        config_.max_same_id_center_dist_m + 1.5);
    }

    std::vector<solver::Armor_pose> poses;
    poses.reserve(matched.size());
    std::optional<SolvedRecord> last_candidate;
    for (auto * armor : matched) {
      solver::PnPResult pnp_res{};
      solver::Armor_pose pose = solver_.solveArmorPoseReadOnly(*armor, timestamp, pnp_res);
      if (!pnp_res.success || !pose.world_position.allFinite()) {
        continue;
      }
      if (has_c_pred && (pose.world_position - c_pred).norm() > effective_max_dist) {
        continue;
      }
      last_candidate = SolvedRecord{pose, pnp_res};
      poses.push_back(std::move(pose));
    }
    if (poses.empty()) {
      normal->update(std::vector<solver::Armor_pose>{});
      return false;
    }
    inject_uv_context(slot);  // 每帧注入 uv 观测上下文（重投影能力 + 参数）
    normal->update(poses);
    // 门控全拒帧不计作有效更新，防止 temp_lost 归队/跳变后无限卡死在僵尸 tracking 状态，且绝不污染 Solver 最近位姿
    const bool accepted = normal->diag().valid_slot_count > 0;
    if (accepted) {
      if (last_candidate.has_value()) {
        if (!read_only) {
          solver_.commitArmorPose(last_candidate->first, last_candidate->second);
        }
        if (out_last_solved != nullptr) {
          *out_last_solved = *last_candidate;
        }
      }
      slot.mislabel_fallback_count = 0;
    }
    return accepted;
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

  solver::Armor_pose armor_pose{};
  solver::PnPResult pnp_res{};
  if (read_only) {
    armor_pose = solver_.solveArmorPoseReadOnly(*best_armor, timestamp, pnp_res);
  } else {
    armor_pose = solver_.processArmor(*best_armor, timestamp);
    pnp_res = solver_.getLastPnPResult();
  }
  if (!pnp_res.success) {
    return false;
  }
  if (out_last_solved != nullptr) {
    *out_last_solved = SolvedRecord{armor_pose, pnp_res};
  }

  slot.mislabel_fallback_count = 0;
  if (auto * outpost = std::get_if<predict::OutpostTarget>(&slot.target)) {
    const int updates_before = outpost->ekf().update_count();
    outpost->update(armor_pose);
    // 门控拒收帧不计作有效更新，避免 detecting/temp_lost 状态机误转换
    return outpost->ekf().update_count() > updates_before;
  }
  std::visit([&armor_pose](auto & target) { target.update(armor_pose); }, slot.target);

  return true;
}

}  // namespace tracker
