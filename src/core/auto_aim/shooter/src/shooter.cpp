#include "shooter.hpp"

#include "logger.hpp"
#include "math_tools.hpp"

namespace shooter
{
Shooter::Shooter(const app_config::ShooterConfig & config)
{
  // 字段从 SubConfig 注入。tolerance 为 deg，模块 / 57.3 转 rad。
  first_tolerance_ = config.first_tolerance / 57.3;
  second_tolerance_ = config.second_tolerance / 57.3;
  judge_distance_ = config.judge_distance;
  auto_fire_ = config.auto_fire;
  full_shape_mode_ = config.full_shape_mode;

  utils::logger()->info("[Shooter] first_tolerance  = {:.3f} deg ({:.6f} rad)", first_tolerance_ * 57.3, first_tolerance_);
  utils::logger()->info("[Shooter] second_tolerance = {:.3f} deg ({:.6f} rad)", second_tolerance_ * 57.3, second_tolerance_);
  utils::logger()->info("[Shooter] judge_distance   = {:.3f}", judge_distance_);
  utils::logger()->info("[Shooter] auto_fire        = {}", auto_fire_);
  utils::logger()->info("[Shooter] full_shape_mode  = {}", full_shape_mode_);
}

void Shooter::reset_full_shape_state()
{
  fs_same_dir_inhibited_ = false;
  has_fs_track_ = false;
}

bool Shooter::should_inhibit_full_shape_fire(const TargetVariant & target)
{
  // 经多场景仿真与实车录包标定固化的内部门限（不暴露至 YAML）：
  // 视线横向速度分量判据 + 施密特滞回，仅在明确处于「四板旋转且正面切向速度与底盘横向平移同向」时禁火。
  constexpr double kMinCenterDistM = 0.1;
  constexpr double kTrackResetGapSec = 0.35;
  constexpr double kEnterOmegaRadS = 1.5;
  constexpr double kExitOmegaRadS = 1.0;
  constexpr double kEnterSameDirSpeedMps = 0.30;
  constexpr double kExitSameDirSpeedMps = 0.15;

  return std::visit(
    [&](const auto & t) -> bool {
      using T = std::decay_t<decltype(t)>;
      if constexpr (!std::is_same_v<T, predict::Target>) {
        reset_full_shape_state();
        return false;
      } else {
        if (t.single_plate_mode || t.active_model() != predict::TrackingModelType::Vehicle11D) {
          reset_full_shape_state();
          return false;
        }
        const auto ekf_x = t.ekf_x();
        if (ekf_x.size() < 11 || t.armor_xyza_list().size() != 4) {
          reset_full_shape_state();
          return false;
        }
        const double xc = ekf_x[0];
        const double vx = ekf_x[1];
        const double yc = ekf_x[2];
        const double vy = ekf_x[3];
        const double omega = ekf_x[7];
        if (
          !std::isfinite(xc) || !std::isfinite(vx) ||
          !std::isfinite(yc) || !std::isfinite(vy) || !std::isfinite(omega)) {
          reset_full_shape_state();
          return false;
        }
        const double dist_xy = std::hypot(xc, yc);
        if (!std::isfinite(dist_xy) || dist_xy <= kMinCenterDistM) {
          reset_full_shape_state();
          return false;
        }

        if (t.has_track_timestamp()) {
          const auto eval_t = std::max(t.observed_at(), t.predicted_at());
          const bool track_changed =
            !has_fs_track_ ||
            fs_track_id_ != t.tracking_started_at() ||
            fs_track_name_ != t.name ||
            std::abs(utils::delta_time(eval_t, fs_last_eval_t_)) > kTrackResetGapSec;
          if (track_changed) {
            fs_same_dir_inhibited_ = false;
          }
          has_fs_track_ = true;
          fs_track_id_ = t.tracking_started_at();
          fs_track_name_ = t.name;
          fs_last_eval_t_ = eval_t;
        } else {
          // 无建轨时间戳的合成对象按单帧无状态评估，避免独立单测间状态串扰
          reset_full_shape_state();
        }

        // 右手世界系（+X 前，+Y 左，+Z 上），静止击打车位于原点：
        // 视线左向单位法向量 e_perp = (-yc/d, xc/d)；
        // 车心横向平动速度 v_perp = v_c · e_perp = (-vx*yc + vy*xc)/d；
        // 正面装甲板旋转切向速度沿 e_perp 分量为 -r*omega，与 v_perp 同号即同向（合成速度叠加）。
        const double v_perp = (-vx * yc + vy * xc) / dist_xy;
        const double abs_omega = std::abs(omega);
        const double v_same = (omega > 0.0) ? (-v_perp) : (omega < 0.0 ? v_perp : 0.0);

        if (!fs_same_dir_inhibited_) {
          if (abs_omega >= kEnterOmegaRadS && v_same >= kEnterSameDirSpeedMps) {
            fs_same_dir_inhibited_ = true;
          }
        } else {
          if (abs_omega <= kExitOmegaRadS || v_same <= kExitSameDirSpeedMps) {
            fs_same_dir_inhibited_ = false;
          }
        }
        return fs_same_dir_inhibited_;
      }
    },
    target);
}

bool Shooter::checkfire(
  double cmd_yaw, double cmd_pitch,
  const io::GimbalState & gs,
  const TargetVariant & target,
  double aim_plate_dist,
  double aim_plate_cos_inc)
{
  if (!auto_fire_) {
    return false;
  }
  if (
    !std::isfinite(cmd_yaw) || !std::isfinite(cmd_pitch) ||
    !std::isfinite(gs.yaw) || !std::isfinite(gs.pitch) ||
    !std::isfinite(aim_plate_dist) || !std::isfinite(aim_plate_cos_inc)) {
    return false;
  }
  auto ekf_x = std::visit([](const auto & t) { return t.ekf_x(); }, target);
  if (ekf_x.size() < 3 || !std::isfinite(ekf_x[0]) || !std::isfinite(ekf_x[2])) {
    return false;
  }
  const double center_distance = std::hypot(ekf_x[0], ekf_x[2]);
  if (!std::isfinite(center_distance) || center_distance <= 1e-6) {
    return false;
  }

  // Full Shape Mode（完整形态模式）：关闭时零侵入直通；开启时每帧刷新施密特滞回状态，
  // 并在明确检测到「四板旋转 + 同向横向平移」时抑制开火。
  if (full_shape_mode_ && should_inhibit_full_shape_fire(target)) {
    return false;
  }

  // 参考 rmcs_auto_aim_v2 ShootEvaluator：按装甲板物理半宽与面向余弦计算自适应弦宽容差，
  // 并受 YAML first/second_tolerance 上限约束（远距在 6.0 m 处冻结等效角宽避免死锁）。
  constexpr double kSmallHalfWidth = 0.0675;  // 135 mm / 2
  constexpr double kBigHalfWidth = 0.115;     // 230 mm / 2
  constexpr double kArmorHalfHeight = 0.0625; // 125 mm / 2
  constexpr double kChordSafetyScale = 0.85;
  constexpr double kMinDistance = 0.5;
  constexpr double kMaxDistance = 6.0;
  constexpr double kMinAngleTol = 0.008;      // ~0.46 deg

  const auto armor_type = std::visit([](const auto & t) { return t.armor_type; }, target);
  const double half_w =
    (armor_type == armor_auto_aim::ArmorType::big ? kBigHalfWidth : kSmallHalfWidth) *
    kChordSafetyScale;
  const double half_h = kArmorHalfHeight * kChordSafetyScale;

  // 优先采用 Planner 预测到达时刻被选装甲板的真实几何（与选板滞回/single_plate_mode/t_arrival 单一真源）；
  // 若未提供（aim_plate_dist <= 0），回退到当前目标可见板（single_plate_mode 严格仅读观测板 last_id）。
  double cos_inc = 1.0;
  double plate_dist = center_distance;
  if (aim_plate_dist > 1e-6) {
    plate_dist = aim_plate_dist;
    cos_inc = aim_plate_cos_inc;
  } else {
    std::visit(
      [&](const auto & t) {
        using T = std::decay_t<decltype(t)>;
        const auto plates = t.armor_xyza_list();
        double best_d = 1e10;
        for (int i = 0; i < static_cast<int>(plates.size()); ++i) {
          if constexpr (std::is_same_v<T, predict::Target>) {
            if (t.single_plate_mode && i != t.last_id) continue;
          }
          const auto & p = plates[i];
          if (!p.allFinite()) continue;
          const double d_xy = std::hypot(p[0], p[1]);
          if (!std::isfinite(d_xy) || d_xy <= 1e-6) continue;
          const double c = (p[0] * std::cos(p[3]) + p[1] * std::sin(p[3])) / d_xy;
          if (c > 0.0 && d_xy < best_d) {
            best_d = d_xy;
            plate_dist = d_xy;
            cos_inc = c;
          }
        }
      },
      target);
  }

  if (!std::isfinite(plate_dist) || plate_dist <= 1e-6) {
    return false;
  }
  const double angle_tolerance = plate_dist > judge_distance_ ? second_tolerance_ : first_tolerance_;
  if (!std::isfinite(angle_tolerance) || angle_tolerance <= 0.0) {
    return false;
  }

  const double eff_dist = std::clamp(plate_dist, kMinDistance, kMaxDistance);
  // 俯仰有效投影计入装甲板 ±15° 物理倾角（普通装甲朝上 +15°、前哨站朝下 -15°；gs.pitch 向下为正，
  // 视线仰角 los_pitch_up = -gs.pitch，外法向 (-cosα,0,sinα)·(-cos el,0,-sin el) = cos(α + los_pitch_up) = cos(α - gs.pitch)）
  const auto target_name = std::visit([](const auto & t) { return t.name; }, target);
  const double armor_tilt_up =
    (target_name == armor_auto_aim::ArmorName::outpost) ? (-15.0 * M_PI / 180.0) : (15.0 * M_PI / 180.0);
  const double los_pitch_up = -static_cast<double>(gs.pitch);
  const double pitch_cos_proj = std::clamp(std::cos(armor_tilt_up + los_pitch_up), 0.5, 1.0);
  const double yaw_phys = std::atan2(half_w * std::clamp(cos_inc, 0.35, 1.0), eff_dist);
  const double pitch_phys = std::atan2(half_h * pitch_cos_proj, eff_dist);
  if (!std::isfinite(yaw_phys) || !std::isfinite(pitch_phys)) {
    return false;
  }

  const double yaw_tol = std::min(angle_tolerance, std::max(yaw_phys, kMinAngleTol));
  const double pitch_tol = std::min(angle_tolerance, std::max(pitch_phys, kMinAngleTol));
  if (!std::isfinite(yaw_tol) || yaw_tol <= 0.0 || !std::isfinite(pitch_tol) || pitch_tol <= 0.0) {
    return false;
  }

  double yaw_offset = utils::limit_rad(cmd_yaw - gs.yaw);
  double pitch_offset = cmd_pitch - gs.pitch;
  double normalized_error =
    utils::square(yaw_offset / yaw_tol) + utils::square(pitch_offset / pitch_tol);
  return std::isfinite(normalized_error) && normalized_error < 1.0;
}

}  // namespace shooter
