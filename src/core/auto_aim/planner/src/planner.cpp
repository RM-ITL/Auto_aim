#include "planner.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "math_tools.hpp"
#include "logger.hpp"
#include "trajectory.hpp"

using namespace std::chrono_literals;

namespace plan
{
namespace
{
bool mpc_workspace_finite(const TinySolver * solver)
{
  if (!solver || !solver->work) return false;
  const auto * w = solver->work;
  return w->x.allFinite() && w->u.allFinite() &&
         w->vnew.allFinite() && w->znew.allFinite() &&
         w->g.allFinite() && w->y.allFinite();
}

void reset_mpc_workspace(TinySolver * solver)
{
  if (!solver || !solver->work) return;
  auto * w = solver->work;
  w->x.setZero();
  w->u.setZero();
  w->q.setZero();
  w->r.setZero();
  w->p.setZero();
  w->d.setZero();
  w->v.setZero();
  w->vnew.setZero();
  w->z.setZero();
  w->znew.setZero();
  w->g.setZero();
  w->y.setZero();
  w->vc.setZero();
  w->vcnew.setZero();
  w->zc.setZero();
  w->zcnew.setZero();
  w->gc.setZero();
  w->yc.setZero();
  w->vl.setZero();
  w->vlnew.setZero();
  w->zl.setZero();
  w->zlnew.setZero();
  w->gl.setZero();
  w->yl.setZero();
  w->iter = 0;
}
}  // namespace

Planner::Planner(const app_config::PlannerConfig & config)
{
  // 字段从 SubConfig 注入（消除原 ctor + setup_yaw_solver + setup_pitch_solver 三次 utils::load）。
  yaw_offset_ = config.yaw_offset / 57.3;
  pitch_offset_ = config.pitch_offset / 57.3;
  fire_thresh_ = config.fire_thresh;
  decision_speed_ = config.decision_speed;
  high_speed_delay_time_ = config.high_speed_delay_time;
  low_speed_delay_time_ = config.low_speed_delay_time;
  shoot_delay_ = config.shoot_delay;
  air_drag_k_ = config.air_drag_k;
  bullet_speed_min_ = config.bullet_speed_min;
  bullet_speed_max_ = config.bullet_speed_max;
  bullet_speed_default_ = config.bullet_speed_default;
  bullet_speed_lpf_alpha_ = config.bullet_speed_lpf_alpha;
  filtered_bullet_speed_ = bullet_speed_default_;
  plate_switch_margin_ = config.plate_switch_margin;
  plate_switch_hold_time_ = config.plate_switch_hold_time;
  max_fire_aim_jump_ = config.max_fire_aim_jump;
  max_yaw_acc_ = config.max_yaw_acc;
  utils::logger()->info("[Planner] plate selection margin={:.3f}m hold={:.3f}s fire_jump={:.3f}rad",
    plate_switch_margin_, plate_switch_hold_time_, max_fire_aim_jump_);

  utils::logger()->info("[Planner] yaw_offset            = {:.3f} deg ({:.6f} rad)", yaw_offset_ * 57.3, yaw_offset_);
  utils::logger()->info("[Planner] pitch_offset          = {:.3f} deg ({:.6f} rad)", pitch_offset_ * 57.3, pitch_offset_);
  utils::logger()->info("[Planner] fire_thresh           = {:.6f}", fire_thresh_);
  utils::logger()->info("[Planner] decision_speed        = {:.3f}", decision_speed_);
  utils::logger()->info("[Planner] high_speed_delay_time = {:.6f}", high_speed_delay_time_);
  utils::logger()->info("[Planner] low_speed_delay_time  = {:.6f}", low_speed_delay_time_);
  utils::logger()->info("[Planner] shoot_delay           = {:.6f} s", shoot_delay_);
  utils::logger()->info("[Planner] air_drag_k            = {:.6f} 1/m", air_drag_k_);
  utils::logger()->info(
    "[Planner] bullet_speed          = [{:.1f}, {:.1f}] default={:.1f} m/s lpf_alpha={:.2f}",
    bullet_speed_min_, bullet_speed_max_, bullet_speed_default_, bullet_speed_lpf_alpha_);

  setup_yaw_solver(config);
  setup_pitch_solver(config);
}

double Planner::filter_bullet_speed(double raw_speed)
{
  const bool valid =
    std::isfinite(raw_speed) && raw_speed >= bullet_speed_min_ && raw_speed <= bullet_speed_max_;
  if (!valid) {
    return has_filtered_bullet_speed_ ? filtered_bullet_speed_ : bullet_speed_default_;
  }
  if (!has_filtered_bullet_speed_) {
    filtered_bullet_speed_ = raw_speed;
    last_raw_bullet_speed_ = raw_speed;
    has_filtered_bullet_speed_ = true;
  } else if (std::abs(raw_speed - last_raw_bullet_speed_) > 1e-4) {
    // 变化触发一阶低通（借鉴 QD）：避免 100Hz 串口重复发送同一发弹速把滤波器冲平，同时抑制单发测速毛刺
    filtered_bullet_speed_ += bullet_speed_lpf_alpha_ * (raw_speed - filtered_bullet_speed_);
    last_raw_bullet_speed_ = raw_speed;
  }
  return filtered_bullet_speed_;
}

void Planner::fill_check_angles(Plan & plan, double yaw0, double lead_time) const
{
  if (!std::isfinite(lead_time) || std::abs(lead_time) < 1e-6) {
    plan.check_yaw = plan.yaw;
    plan.check_pitch = plan.pitch;
    return;
  }
  const double idx_f = static_cast<double>(HALF_HORIZON) - lead_time / DT;
  if (idx_f >= 0.0 && idx_f <= static_cast<double>(HORIZON - 1)) {
    const int i0 = static_cast<int>(std::floor(idx_f));
    const int i1 = std::min(HORIZON - 1, i0 + 1);
    const double frac = idx_f - static_cast<double>(i0);
    const double yaw_i0 = yaw_solver_->work->x(0, i0);
    const double yaw_step = utils::limit_rad(yaw_solver_->work->x(0, i1) - yaw_i0);
    const double rel_yaw = yaw_i0 + frac * yaw_step;
    const double pitch =
      pitch_solver_->work->x(0, i0) +
      frac * (pitch_solver_->work->x(0, i1) - pitch_solver_->work->x(0, i0));
    plan.check_yaw = static_cast<float>(utils::limit_rad(rel_yaw + yaw0));
    plan.check_pitch = static_cast<float>(pitch);
  } else {
    plan.check_yaw = static_cast<float>(
      utils::limit_rad(
        static_cast<double>(plan.yaw) - static_cast<double>(plan.yaw_vel) * lead_time));
    plan.check_pitch = static_cast<float>(
      static_cast<double>(plan.pitch) - static_cast<double>(plan.pitch_vel) * lead_time);
  }
}

// 子弹飞行时间补偿（含可选自车世界系速度 self_vel：弹丸出膛继承 v_self，
// d_eff(t_f) = r(t_0) + (v_enemy - v_self)*t_f + delta_plate(theta_0 + omega*t_f)）
Plan Planner::plan(predict::Target target, double bullet_speed, const Eigen::Vector3d & self_vel)
{
  const Eigen::Vector3d safe_self_vel =
    self_vel.allFinite() ? self_vel : Eigen::Vector3d::Zero();
  // 0. 分兵种合法区间校验 + 变化触发一阶低通滤波
  bullet_speed = filter_bullet_speed(bullet_speed);

  // 1. Predict fly_time（最多 10 轮不动点迭代闭合飞行时间、目标位移与自车出膛速度叠加，收敛阈 0.1 ms 早停）
  constexpr double kMinPlanDistance = 1e-3;
  constexpr double kMaxFlyTime = 2.0;
  double fly_time = 0.0;
  for (int iter = 0; iter < 10; ++iter) {
    predict::Target pred = target;
    if (fly_time > 0.0) pred.predict(fly_time, safe_self_vel);
    Eigen::Vector3d xyz = Eigen::Vector3d::Zero();
    double min_dist = 1e10;
    const auto plates = pred.armor_xyza_list();
    for (int i = 0; i < static_cast<int>(plates.size()); ++i) {
      if (pred.single_plate_mode && i != pred.last_id) continue;
      if (!plates[i].allFinite()) continue;
      const double distance = plates[i].head<2>().norm();
      if (distance < min_dist) { min_dist = distance; xyz = plates[i].head<3>(); }
    }
    if (!std::isfinite(min_dist) || min_dist <= kMinPlanDistance || min_dist >= 1e10 || !xyz.allFinite()) {
      reset_selection();
      return {false};
    }
    auto bullet_traj = utils::Trajectory(bullet_speed, min_dist, xyz.z(), air_drag_k_);
    if (
      bullet_traj.unsolvable || !std::isfinite(bullet_traj.fly_time) ||
      !std::isfinite(bullet_traj.pitch) || bullet_traj.fly_time < 0.0 ||
      bullet_traj.fly_time > kMaxFlyTime) {
      reset_selection();
      return {false};
    }
    const double next_fly_time = bullet_traj.fly_time;
    const bool converged = std::abs(next_fly_time - fly_time) < 1e-4;
    fly_time = next_fly_time;
    if (converged) break;
  }
  target.predict(fly_time, safe_self_vel);

  const double max_future_delay = static_cast<double>(HORIZON - HALF_HORIZON - 1) * DT;
  const double safe_shoot_delay =
    std::isfinite(shoot_delay_) ? std::clamp(shoot_delay_, 0.0, max_future_delay) : 0.0;

  // 2. Get trajectory
  double yaw0;
  int plan_aim_id = -1;
  double aim_plate_dist = 0.0;
  double aim_plate_cos_inc = 1.0;
  bool exit_plate_visible = true;
  Trajectory traj;
  try {
    select_plate(target);  // Assess visibility & spin regime at the predicted projectile arrival time.
    yaw0 = aim(target, bullet_speed)(0);
    plan_aim_id = aim_sel_id_;
    aim_plate_dist = debug_xyza.head<2>().norm();
    aim_plate_cos_inc = plate_cos_incidence(debug_xyza);
    // 必须在 get_trajectory(target, ...) 推进 target 时间状态之前，基于 t_arrival 评估出膛/命中时刻可见性：
    // - 超临界 CenterDegraded 模式：云台稳停中心前缘，直接检验实际撞击时刻 (t_arrival + safe_shoot_delay)
    //   是否存在允许的正面装甲板正扫过中心弹道射线 (armor_on_ray)，同时把过线板的真实距离/入射余弦透传给 checkfire；
    // - 常规/锯齿波追板模式：检验被选板在 t_arrival + safe_shoot_delay 时仍处于有效正向可见面。
    if (spin_aim_mode_ == SpinAimMode::CenterDegraded) {
      predict::Target impact_target = target;
      if (safe_shoot_delay > 1e-4) {
        impact_target.predict(safe_shoot_delay, safe_self_vel);
      }
      int ray_id = -1;
      double ray_dist = aim_plate_dist;
      double ray_cos = aim_plate_cos_inc;
      exit_plate_visible = check_armor_on_ray(
        impact_target, center_locked_pair_, ray_id, ray_dist, ray_cos);
      if (exit_plate_visible && ray_id >= 0) {
        plan_aim_id = ray_id;
        aim_plate_dist = ray_dist;
        aim_plate_cos_inc = ray_cos;
      }
    } else if (safe_shoot_delay > 1e-4) {
      predict::Target exit_target = target;
      exit_target.predict(safe_shoot_delay, safe_self_vel);
      const auto exit_plates = exit_target.armor_xyza_list();
      const bool spinning_multi =
        !target.single_plate_mode && std::isfinite(target.ekf_x()[7]) &&
        std::abs(target.ekf_x()[7]) >= 1.0;
      const double min_exit_cos = spinning_multi ? 0.50 : 0.35;
      if (
        plan_aim_id >= 0 && plan_aim_id < static_cast<int>(exit_plates.size()) &&
        exit_plates[plan_aim_id].allFinite()) {
        exit_plate_visible = plate_cos_incidence(exit_plates[plan_aim_id]) >= min_exit_cos;
      } else {
        exit_plate_visible = false;
      }
    }
    traj = get_trajectory(target, yaw0, bullet_speed, safe_self_vel);
  } catch (const std::exception & e) {
    utils::logger()->warn("Unsolvable target {:.2f}", bullet_speed);
    reset_selection();
    return {false};
  }

  if (!traj.allFinite()) {
    utils::logger()->warn("[Planner] Trajectory non-finite on Target, fail-closed");
    reset_selection();
    return {false};
  }

  // 3. Solve yaw
  Eigen::VectorXd x0(2);
  x0 << traj(0, 0), traj(1, 0);
  tiny_set_x0(yaw_solver_, x0);

  yaw_solver_->work->Xref = traj.block(0, 0, 2, HORIZON);
  tiny_solve(yaw_solver_);

  // 4. Solve pitch
  x0 << traj(2, 0), traj(3, 0);
  tiny_set_x0(pitch_solver_, x0);

  pitch_solver_->work->Xref = traj.block(2, 0, 2, HORIZON);
  tiny_solve(pitch_solver_);

  auto shoot_offset_ = 2;
  const int delay_offset = std::clamp(
    static_cast<int>(std::llround(safe_shoot_delay / DT)),
    0, HORIZON - HALF_HORIZON - 1);
  if (!mpc_workspace_finite(yaw_solver_) || !mpc_workspace_finite(pitch_solver_)) {
    utils::logger()->warn("[Planner] TinyMPC output non-finite on Target, resetting workspace & fail-closed");
    reset_mpc_workspace(yaw_solver_);
    reset_mpc_workspace(pitch_solver_);
    reset_selection();
    return {false};
  }

  Plan plan;
  plan.control = true;
  plan.aim_plate_index = plan_aim_id;
  plan.aim_plate_dist = static_cast<float>(aim_plate_dist);
  plan.aim_plate_cos_inc = static_cast<float>(aim_plate_cos_inc);

  plan.target_yaw = utils::limit_rad(traj(0, HALF_HORIZON) + yaw0);
  plan.target_pitch = traj(2, HALF_HORIZON);

  plan.yaw = utils::limit_rad(yaw_solver_->work->x(0, HALF_HORIZON) + yaw0);
  plan.yaw_vel = yaw_solver_->work->x(1, HALF_HORIZON);
  plan.yaw_acc = yaw_solver_->work->u(0, HALF_HORIZON);

  plan.pitch = pitch_solver_->work->x(0, HALF_HORIZON);
  plan.pitch_vel = pitch_solver_->work->x(1, HALF_HORIZON);
  plan.pitch_acc = pitch_solver_->work->u(0, HALF_HORIZON);
  fill_check_angles(plan, yaw0, active_lead_time_);

  const bool near_on_traj =
    std::hypot(
      traj(0, HALF_HORIZON + shoot_offset_) - yaw_solver_->work->x(0, HALF_HORIZON + shoot_offset_),
      traj(2, HALF_HORIZON + shoot_offset_) -
        pitch_solver_->work->x(0, HALF_HORIZON + shoot_offset_)) < fire_thresh_;
  // 双时刻判火：当 safe_shoot_delay > 0 时，额外校验未来出膛时刻 (t_now + safe_shoot_delay) 的轨迹贴合度，
  // 以及被选板在出膛并飞行到达时仍处于有效正向可见面（防止现在对准但拨弹延迟后已转入侧刃切板脱靶）。
  bool exit_on_traj = true;
  if (safe_shoot_delay > 1e-4) {
    exit_on_traj =
      std::hypot(
        traj(0, HALF_HORIZON + delay_offset) - yaw_solver_->work->x(0, HALF_HORIZON + delay_offset),
        traj(2, HALF_HORIZON + delay_offset) -
          pitch_solver_->work->x(0, HALF_HORIZON + delay_offset)) < fire_thresh_;
  }
  plan.fire = near_on_traj && exit_on_traj && exit_plate_visible;
  const bool command_jump = command_valid_ &&
    (std::abs(utils::limit_rad(plan.yaw - last_command_yaw_)) > max_fire_aim_jump_ ||
     std::abs(plan.pitch - last_command_pitch_) > max_fire_aim_jump_);
  const bool settling = utils::delta_time(target.observed_at(), selected_since_) < selection_settling_time_;
  plan.fire = plan.fire && !target.transitioning() && !settling && !command_jump;
  last_command_yaw_ = plan.yaw;
  last_command_pitch_ = plan.pitch;
  command_valid_ = plan.control;
  return plan;
}

// 系统延迟时间的补偿（委托给 TargetVariant 统一实现，共享 lead_time 护栏与 compute_lead_ 逻辑）
Plan Planner::plan(std::optional<predict::Target> target, double bullet_speed)
{
  if (!target.has_value()) { reset_selection(); return {false}; }
  std::optional<TargetVariant> variant = std::move(*target);
  return plan(
    std::move(variant), bullet_speed, std::chrono::steady_clock::now(), Eigen::Vector3d::Zero());
}

void Planner::setup_yaw_solver(const app_config::PlannerConfig & config)
{
  const auto max_yaw_acc = config.max_yaw_acc;
  const auto & Q_yaw = config.Q_yaw;
  const auto & R_yaw = config.R_yaw;

  utils::logger()->info("[Planner] max_yaw_acc = {:.6f}", max_yaw_acc);
  utils::logger()->info("[Planner] Q_yaw.size  = {}", Q_yaw.size());
  for (std::size_t i = 0; i < Q_yaw.size(); ++i) {
    utils::logger()->info("[Planner] Q_yaw[{}]   = {:.8f}", i, Q_yaw[i]);
  }
  utils::logger()->info("[Planner] R_yaw.size  = {}", R_yaw.size());
  for (std::size_t i = 0; i < R_yaw.size(); ++i) {
    utils::logger()->info("[Planner] R_yaw[{}]   = {:.8f}", i, R_yaw[i]);
  }

  Eigen::MatrixXd A{{1, DT}, {0, 1}};
  Eigen::MatrixXd B{{0}, {DT}};
  Eigen::VectorXd f{{0, 0}};
  Eigen::Matrix<double, 2, 1> Q(Q_yaw.data());
  Eigen::Matrix<double, 1, 1> R(R_yaw.data());
  tiny_setup(&yaw_solver_, A, B, f, Q.asDiagonal(), R.asDiagonal(), 1.0, 2, 1, HORIZON, 0);

  Eigen::MatrixXd x_min = Eigen::MatrixXd::Constant(2, HORIZON, -1e17);
  Eigen::MatrixXd x_max = Eigen::MatrixXd::Constant(2, HORIZON, 1e17);
  Eigen::MatrixXd u_min = Eigen::MatrixXd::Constant(1, HORIZON - 1, -max_yaw_acc);
  Eigen::MatrixXd u_max = Eigen::MatrixXd::Constant(1, HORIZON - 1, max_yaw_acc);
  tiny_set_bound_constraints(yaw_solver_, x_min, x_max, u_min, u_max);

  yaw_solver_->settings->max_iter = 10;
}

void Planner::setup_pitch_solver(const app_config::PlannerConfig & config)
{
  const auto max_pitch_acc = config.max_pitch_acc;
  const auto & Q_pitch = config.Q_pitch;
  const auto & R_pitch = config.R_pitch;

  utils::logger()->info("[Planner] max_pitch_acc = {:.6f}", max_pitch_acc);
  utils::logger()->info("[Planner] Q_pitch.size  = {}", Q_pitch.size());
  for (std::size_t i = 0; i < Q_pitch.size(); ++i) {
    utils::logger()->info("[Planner] Q_pitch[{}]   = {:.8f}", i, Q_pitch[i]);
  }
  utils::logger()->info("[Planner] R_pitch.size  = {}", R_pitch.size());
  for (std::size_t i = 0; i < R_pitch.size(); ++i) {
    utils::logger()->info("[Planner] R_pitch[{}]   = {:.8f}", i, R_pitch[i]);
  }

  Eigen::MatrixXd A{{1, DT}, {0, 1}};
  Eigen::MatrixXd B{{0}, {DT}};
  Eigen::VectorXd f{{0, 0}};
  Eigen::Matrix<double, 2, 1> Q(Q_pitch.data());
  Eigen::Matrix<double, 1, 1> R(R_pitch.data());
  tiny_setup(&pitch_solver_, A, B, f, Q.asDiagonal(), R.asDiagonal(), 1.0, 2, 1, HORIZON, 0);

  Eigen::MatrixXd x_min = Eigen::MatrixXd::Constant(2, HORIZON, -1e17);
  Eigen::MatrixXd x_max = Eigen::MatrixXd::Constant(2, HORIZON, 1e17);
  Eigen::MatrixXd u_min = Eigen::MatrixXd::Constant(1, HORIZON - 1, -max_pitch_acc);
  Eigen::MatrixXd u_max = Eigen::MatrixXd::Constant(1, HORIZON - 1, max_pitch_acc);
  tiny_set_bound_constraints(pitch_solver_, x_min, x_max, u_min, u_max);

  pitch_solver_->settings->max_iter = 10;
}

void Planner::reset_selection()
{
  selected_plate_ = pending_plate_ = -1;
  have_selection_ = command_valid_ = false;
  selection_settling_time_ = plate_switch_hold_time_;
  spin_aim_mode_ = SpinAimMode::NormalPlate;
  center_degraded_hyst_ = false;
  center_locked_pair_ = -1;
}

double Planner::plate_cos_incidence(const Eigen::Vector4d & p) const
{
  if (!p.allFinite()) return -1.0;
  const double dist = p.head<2>().norm();
  if (dist <= 1e-6) return -1.0;
  // The model's outward normal is -[cos(yaw), sin(yaw)], ray from plate to origin is -p.head<2>() / dist.
  return (p[0] * std::cos(p[3]) + p[1] * std::sin(p[3])) / dist;
}

bool Planner::plate_visible(const Eigen::Vector4d & p) const
{
  return plate_cos_incidence(p) > 0.0;
}

double Planner::compute_spin_half_window(const predict::Target & target, bool & out_degraded) const
{
  constexpr double kMaxTrackHalfWindow = 55.0 * M_PI / 180.0;
  // TinyMPC 追锯齿波在缩短局部追踪弧幅后，实际追板物理极限约为全步距锯齿波临界角速度
  // omega_crit = phi_half * sqrt(max_yaw_acc / stroke) 的 ~1.68×；
  // 超过该阈值后追板出现大面积 MPC 跟踪失锁/哑火，自动切入超临界中心前缘守株待兔模式。
  constexpr double kEnterDegradedRatio = 1.68;
  constexpr double kExitDegradedRatio = 1.45;

  out_degraded = false;
  const auto & x = target.ekf_x();
  const auto plates = target.armor_xyza_list();
  if (
    target.single_plate_mode || target.transitioning() || plates.size() < 2 ||
    x.size() < 11 || !x.allFinite() || !std::isfinite(max_yaw_acc_) || max_yaw_acc_ <= 1e-3) {
    return kMaxTrackHalfWindow;
  }

  const double abs_omega = std::abs(x[7]);
  if (!std::isfinite(abs_omega) || abs_omega < 1.0) {
    return kMaxTrackHalfWindow;
  }

  const double distance = std::hypot(x[0], x[2]);
  if (!std::isfinite(distance) || distance <= 1e-3) {
    return kMaxTrackHalfWindow;
  }

  double r_sum = 0.0;
  int r_cnt = 0;
  for (const auto & p : plates) {
    if (!p.allFinite()) continue;
    const double ri = std::hypot(p[0] - x[0], p[1] - x[2]);
    if (std::isfinite(ri) && ri > 1e-3) {
      r_sum += ri;
      ++r_cnt;
    }
  }
  if (r_cnt == 0) return kMaxTrackHalfWindow;
  const double radius = r_sum / static_cast<double>(r_cnt);
  if (radius <= 1e-3 || radius >= distance * 0.95) {
    return kMaxTrackHalfWindow;
  }

  // 相邻装甲板角步距的一半（4 板 45°、3 板/2 板 60°）
  const double phi_half = (plates.size() == 4) ? (M_PI / 4.0) : (M_PI / 3.0);
  const double L_sq =
    distance * distance + radius * radius - 2.0 * distance * radius * std::cos(phi_half);
  const double L = std::sqrt(std::max(L_sq, 1e-9));
  const double sin_A = std::clamp(radius * std::sin(phi_half) / L, 0.0, 1.0);
  const double stroke = 2.0 * std::asin(sin_A);
  if (!std::isfinite(stroke) || stroke <= 1e-6) {
    return kMaxTrackHalfWindow;
  }

  // 全步距锯齿波 Bang-bang 临界角速度：
  // 令 stable_window = stroke - 2 * (stroke * omega / (2 * phi_half)) * sqrt(stroke / a) = 0
  // 解得 omega_crit = phi_half * sqrt(max_yaw_acc_ / stroke)。
  const double omega_crit = phi_half * std::sqrt(max_yaw_acc_ / stroke);
  const double omega_ratio = (omega_crit > 1e-6) ? (abs_omega / omega_crit) : 0.0;

  // 施密特滞回判定是否进入/维持超临界中心退化模式（仅 |omega| >= 2.0 rad/s 允许维持）
  if (center_degraded_hyst_) {
    out_degraded = (abs_omega >= 2.0) && (omega_ratio >= kExitDegradedRatio);
  } else {
    out_degraded = (abs_omega >= 2.0) && (omega_ratio >= kEnterDegradedRatio);
  }

  const double cycle_time = (2.0 * phi_half) / abs_omega;
  const double v_track = stroke / cycle_time;
  const double stable_window = std::max(0.0, stroke - 2.0 * v_track * std::sqrt(stroke / max_yaw_acc_));
  if (stable_window <= 0.0) return 0.0;
  const double phi = 0.5 * stable_window;
  const double sin_sum = (distance / radius) * std::sin(phi);
  const double half_window =
    (sin_sum >= 1.0) ? phi_half : std::clamp(std::asin(sin_sum) - phi, 0.0, phi_half);
  return std::min(kMaxTrackHalfWindow, half_window);
}

int Planner::pick_center_pair(const predict::Target & target) const
{
  const auto & x = target.ekf_x();
  const auto plates = target.armor_xyza_list();
  if (plates.size() != 4 || x.size() < 11 || !x.allFinite()) {
    return -1;
  }
  // 4 板车两对板高差超过 3 cm 时，超高速下云台 pitch 带宽无法精准追踪 8-10 Hz 高低方波，
  // 锁定同高度的一对装甲板（{0,2} 或 {1,3}）使 Yaw/Pitch 双轴完全静稳、命中正中。
  constexpr double kSignificantHeightDiffM = 0.03;
  if (std::abs(x[10]) <= kSignificantHeightDiffM) {
    return -1;
  }
  const double r0 = x[8];
  const double r1 = x[8] + x[9];
  if (std::abs(r1 - r0) > 0.015) {
    return (r1 > r0) ? 1 : 0;  // 优先半径更大（离相机更近）的一对板
  }
  if (selected_plate_ >= 0 && selected_plate_ < 4) {
    return selected_plate_ % 2;  // 半径相近时沿用当前板所在对，消除切入瞬间 pitch 跳变
  }
  return 0;
}

Eigen::Vector4d Planner::compute_center_aim_xyza(
  const predict::Target & target, int locked_pair, int & out_ref_id) const
{
  const auto & x = target.ekf_x();
  const auto plates = target.armor_xyza_list();
  if (x.size() < 11 || !x.allFinite() || plates.empty()) {
    throw std::runtime_error("Invalid target state for center degraded aim!");
  }
  const double cx = x[0];
  const double cy = x[2];
  const double center_dist = std::hypot(cx, cy);
  if (!std::isfinite(center_dist) || center_dist <= 1e-3) {
    throw std::runtime_error("Degenerate center distance!");
  }

  double r_sum = 0.0;
  double z_sum = 0.0;
  int cnt = 0;
  int best_id = -1;
  double best_cos = -2.0;

  for (int i = 0; i < static_cast<int>(plates.size()); ++i) {
    if (plates.size() == 4 && (locked_pair == 0 || locked_pair == 1) && (i % 2 != locked_pair)) {
      continue;
    }
    const auto & p = plates[i];
    if (!p.allFinite()) continue;
    const double ri = std::hypot(p[0] - cx, p[1] - cy);
    if (std::isfinite(ri) && ri > 1e-3) {
      r_sum += ri;
      z_sum += p[2];
      ++cnt;
    }
    const double c = plate_cos_incidence(p);
    if (c > best_cos) {
      best_cos = c;
      best_id = i;
    }
  }

  const double r_aim = (cnt > 0) ? (r_sum / static_cast<double>(cnt)) : std::clamp(x[8], 0.0, center_dist * 0.5);
  const double z_aim = (cnt > 0) ? (z_sum / static_cast<double>(cnt)) : x[4];
  const double eff_r = std::min(r_aim, center_dist * 0.85);
  const double ux = -cx / center_dist;
  const double uy = -cy / center_dist;
  out_ref_id = (best_id >= 0) ? best_id : 0;
  // 虚拟前缘点：沿中心视线朝相机拉近 r_aim 并对齐来板高度 z_aim，yaw 正对相机 (cos_inc = 1)
  return Eigen::Vector4d(
    cx + eff_r * ux,
    cy + eff_r * uy,
    z_aim,
    std::atan2(cy, cx));
}

bool Planner::check_armor_on_ray(
  const predict::Target & target, int locked_pair, int & out_hit_id,
  double & out_hit_dist, double & out_hit_cos) const
{
  const auto & x = target.ekf_x();
  const auto plates = target.armor_xyza_list();
  if (x.size() < 11 || !x.allFinite() || plates.empty()) {
    return false;
  }
  const double cx = x[0];
  const double cy = x[2];
  const double center_dist = std::hypot(cx, cy);
  if (!std::isfinite(center_dist) || center_dist <= 1e-3) {
    return false;
  }

  // 与 Shooter::checkfire 同源的物理半宽 + 0.72 安全系数，确保高速过线命中靶心避免边缘擦弹
  constexpr double kSmallHalfWidth = 0.0675;
  constexpr double kBigHalfWidth = 0.115;
  constexpr double kRaySafetyScale = 0.72;
  constexpr double kMinRayCosInc = 0.50;
  const double half_w =
    (target.armor_type == armor_auto_aim::ArmorType::big ? kBigHalfWidth : kSmallHalfWidth) *
    kRaySafetyScale;

  int best_hit_id = -1;
  double best_offset = 1e10;
  double best_dist = 0.0;
  double best_cos = 0.0;

  for (int i = 0; i < static_cast<int>(plates.size()); ++i) {
    if (plates.size() == 4 && (locked_pair == 0 || locked_pair == 1) && (i % 2 != locked_pair)) {
      continue;
    }
    const auto & p = plates[i];
    if (!p.allFinite()) continue;
    const double cos_inc = plate_cos_incidence(p);
    if (cos_inc < kMinRayCosInc) continue;
    // 排除位于中心背面一侧的装甲板（板到中心距离须靠近相机侧）
    const double dot_front = (p[0] - cx) * (-cx) + (p[1] - cy) * (-cy);
    if (dot_front <= 0.0) continue;

    // 装甲板中心到过目标中心射线的 XY 垂直偏移距离
    const double perp_offset = std::abs(p[0] * cy - p[1] * cx) / center_dist;
    const double allowed_offset = half_w * cos_inc;
    if (perp_offset <= allowed_offset && perp_offset < best_offset) {
      best_offset = perp_offset;
      best_hit_id = i;
      best_dist = p.head<2>().norm();
      best_cos = cos_inc;
    }
  }

  if (best_hit_id >= 0) {
    out_hit_id = best_hit_id;
    out_hit_dist = best_dist;
    out_hit_cos = best_cos;
    return true;
  }
  return false;
}

void Planner::select_plate(const predict::Target & target)
{
  const auto plates = target.armor_xyza_list();
  const auto stamp = target.observed_at();
  const auto d = target.diag();
  const bool new_track = !have_selection_ || selection_track_ != target.tracking_started_at() ||
    stamp < selection_observation_ || utils::delta_time(stamp, selection_observation_) > 0.1;
  if (!new_track && stamp == selection_observation_ && selection_model_ == target.active_model() &&
      selection_switch_count_ == d.model_switch_count) return;
  const bool model_changed = !new_track &&
    (selection_model_ != target.active_model() || selection_switch_count_ != d.model_switch_count);
  if (new_track) reset_selection();
  int best = -1;
  double best_distance = 1e10;
  int best_facing = -1;
  double best_cos = -1.0;
  for (std::size_t i = 0; i < plates.size(); ++i) {
    const double c = plate_cos_incidence(plates[i]);
    if (c <= 0.0) continue;
    const double distance = plates[i].head<2>().norm();
    if (distance < best_distance) { best_distance = distance; best = static_cast<int>(i); }
    if (c > best_cos) { best_cos = c; best_facing = static_cast<int>(i); }
  }
  if (best < 0) best = target.last_id;
  if (best < 0 || best >= static_cast<int>(plates.size()))
    throw std::runtime_error("No valid plate for planning");

  // 转速自适应切板滞回与超临界中心退化判定：
  // - 静态/低速保留完整 plate_switch_hold_time_ 防临界抖动；
  // - 旋转多板目标基于 max_yaw_acc_ 实时计算锯齿波物理窗口，超临界时切入 CenterDegraded；
  // - 未超临界时随 |omega| 平滑收窄滞回，并在旧板转入 >60° 侧刃时直接切向最正对的新板。
  const double abs_omega = std::abs(target.ekf_x()[7]);
  const bool spinning = std::isfinite(abs_omega) && abs_omega >= 1.0;
  const double omega_scale = std::isfinite(abs_omega) && abs_omega > 1e-3 ? abs_omega : 1e-3;
  const double smooth_hold = std::min(plate_switch_hold_time_, std::max(0.015, 0.10 / omega_scale));
  const double alpha = std::isfinite(abs_omega) ? std::clamp((abs_omega - 0.5) / 1.0, 0.0, 1.0) : 0.0;
  const double eff_hold = plate_switch_hold_time_ * (1.0 - alpha) + smooth_hold * alpha;
  const double eff_margin =
    plate_switch_margin_ * (1.0 - alpha) + std::min(plate_switch_margin_, 0.01) * alpha;

  // 冷启动期（含实车第 0 帧 !spinning 与前 3 次观测更新 update_count ∈ {1,2,3}，尚未达到
  // Target::convergened() 门槛）锁定实测板，防止斜角起跟首帧选向虚构侧板或未收敛假角速度
  // 触发向未观测侧板硬切（±15°–25° 鞭打，BL-14）；
  // update_count == 0 且 spinning == true 的合成旋转单元测试夹具不受影响。
  const bool cold_starting =
    (target.update_count() > 0 && target.update_count() <= 3) ||
    (target.update_count() == 0 && !spinning);
  const bool force_observed =
    target.single_plate_mode || model_changed || target.transitioning() || cold_starting;
  const SpinAimMode prev_mode = spin_aim_mode_;
  bool degraded = false;
  if (!force_observed && spinning && plates.size() >= 2) {
    (void)compute_spin_half_window(target, degraded);
  }
  center_degraded_hyst_ = degraded;

  int next = selected_plate_;
  if (force_observed) {
    spin_aim_mode_ = SpinAimMode::NormalPlate;
    center_locked_pair_ = -1;
    next = (target.last_id >= 0 && target.last_id < static_cast<int>(plates.size()))
             ? target.last_id
             : best;
  } else if (degraded) {
    spin_aim_mode_ = SpinAimMode::CenterDegraded;
    if (prev_mode != SpinAimMode::CenterDegraded || new_track || model_changed) {
      center_locked_pair_ = pick_center_pair(target);
    } else if (
      plates.size() == 4 && target.ekf_x().size() >= 11 && std::isfinite(target.ekf_x()[10])) {
      if (std::abs(target.ekf_x()[10]) <= 0.02) {
        center_locked_pair_ = -1;
      } else if (center_locked_pair_ < 0 && std::abs(target.ekf_x()[10]) > 0.03) {
        center_locked_pair_ = pick_center_pair(target);
      }
    }
    next = (best_facing >= 0) ? best_facing : best;
  } else {
    spin_aim_mode_ = SpinAimMode::NormalPlate;
    center_locked_pair_ = -1;
    if (
      new_track || prev_mode == SpinAimMode::CenterDegraded ||
      selected_plate_ < 0 || selected_plate_ >= static_cast<int>(plates.size()) ||
      !plate_visible(plates[selected_plate_])) {
      next = (spinning && best_facing >= 0) ? best_facing : best;
    } else if (
      spinning && best_facing >= 0 && best_facing != selected_plate_ &&
      plate_cos_incidence(plates[selected_plate_]) < 0.5 &&
      best_cos > plate_cos_incidence(plates[selected_plate_]) + 0.05) {
      // 旋转中旧板入射角已超过 60°（有效水平宽度萎缩 >50%），立即切往最正对的新板。
      next = best_facing;
    } else if (
      best != selected_plate_ &&
      plates[best].head<2>().norm() + eff_margin < plates[selected_plate_].head<2>().norm()) {
      if (pending_plate_ != best) { pending_plate_ = best; pending_since_ = stamp; }
      if (utils::delta_time(stamp, pending_since_) >= eff_hold &&
          utils::delta_time(stamp, selected_since_) >= eff_hold) next = best;
    } else {
      pending_plate_ = -1;
    }
  }

  const bool mode_changed = (spin_aim_mode_ != prev_mode);
  if (spin_aim_mode_ == SpinAimMode::CenterDegraded) {
    selected_plate_ = next;
    pending_plate_ = -1;
    // 中心退化稳态下不随每块过线板刷新 selected_since_，避免误触发 settling 禁火空窗。
    if (mode_changed || model_changed || new_track) {
      selected_since_ = stamp;
      selection_settling_time_ = (model_changed || new_track) ? plate_switch_hold_time_ : eff_hold;
    }
  } else if (next != selected_plate_ || mode_changed || model_changed || new_track) {
    selected_plate_ = next;
    selected_since_ = stamp;
    pending_plate_ = -1;
    // 模型切换/新起跟保持完整 settling 禁火保护；高速小陀螺正常切板仅保持 eff_hold，
    // 云台是否物理到位由 Shooter::checkfire 的物理弦宽容差把关。
    selection_settling_time_ = (model_changed || new_track) ? plate_switch_hold_time_ : eff_hold;
  }
  if (force_observed) pending_plate_ = -1;
  have_selection_ = true;
  selection_track_ = target.tracking_started_at();
  selection_observation_ = stamp;
  selection_model_ = target.active_model();
  selection_switch_count_ = d.model_switch_count;
}

Eigen::Matrix<double, 2, 1> Planner::aim_point_xyz(
  const Eigen::Vector3d & xyz, double bullet_speed) const
{
  if (!xyz.allFinite()) throw std::runtime_error("Non-finite aim point!");
  const double horiz_dist = xyz.head<2>().norm();
  if (!std::isfinite(horiz_dist) || horiz_dist <= 1e-3) {
    throw std::runtime_error("Degenerate target distance!");
  }
  const double azim = std::atan2(xyz.y(), xyz.x());
  auto bullet_traj = utils::Trajectory(bullet_speed, horiz_dist, xyz.z(), air_drag_k_);
  if (bullet_traj.unsolvable || !std::isfinite(bullet_traj.pitch) || !std::isfinite(bullet_traj.fly_time)) {
    throw std::runtime_error("Unsolvable bullet trajectory!");
  }
  return {utils::limit_rad(azim + yaw_offset_), -bullet_traj.pitch - pitch_offset_};
}

Eigen::Matrix<double, 2, 1> Planner::aim(const predict::Target & target, double bullet_speed)
{
  if (spin_aim_mode_ == SpinAimMode::CenterDegraded) {
    int ref_id = 0;
    const auto xyza = compute_center_aim_xyza(target, center_locked_pair_, ref_id);
    aim_sel_id_ = ref_id;
    debug_xyza = xyza;
    return aim_point_xyz(xyza.head<3>(), bullet_speed);
  }

  const auto xyza = target.armor_xyza_list().at(selected_plate_);
  if (!xyza.allFinite()) throw std::runtime_error("Non-finite armor pose!");
  aim_sel_id_ = selected_plate_;
  debug_xyza = xyza;
  return aim_point_xyz(xyza.head<3>(), bullet_speed);
}

// 轨迹生成中的连续预测：
// - CenterDegraded：全 HORIZON 沿车体中心前缘平顺推进（含目标平动与自车速度前馈），彻底消除超高速追板失锁；
// - NormalPlate：沿当前选中板保持光滑无跳变参考斜坡，避免非因果双边 MPC 因未来阶跃提前拉偏当前板瞄准角。
Trajectory Planner::get_trajectory(
  predict::Target & target, double yaw0, double bullet_speed, const Eigen::Vector3d & self_vel)
{
  Trajectory traj;

  target.predict(-DT * (HALF_HORIZON + 1), self_vel);
  auto yaw_pitch_last = aim(target, bullet_speed);

  target.predict(DT, self_vel);  // [0] = -HALF_HORIZON * DT -> [HALF_HORIZON] = 0
  auto yaw_pitch = aim(target, bullet_speed);

  for (int i = 0; i < HORIZON; i++) {
    target.predict(DT, self_vel);
    auto yaw_pitch_next = aim(target, bullet_speed);

    auto yaw_vel = utils::limit_rad(yaw_pitch_next(0) - yaw_pitch_last(0)) / (2 * DT);
    auto pitch_vel = (yaw_pitch_next(1) - yaw_pitch_last(1)) / (2 * DT);

    traj.col(i) << utils::limit_rad(yaw_pitch(0) - yaw0), yaw_vel, yaw_pitch(1), pitch_vel;

    yaw_pitch_last = yaw_pitch;
    yaw_pitch = yaw_pitch_next;
  }

  return traj;
}

// ============ OutpostTarget 版本的实现 ============

Plan Planner::plan(
  predict::OutpostTarget target, double bullet_speed, const Eigen::Vector3d & self_vel)
{
  reset_selection();
  const Eigen::Vector3d safe_self_vel =
    self_vel.allFinite() ? self_vel : Eigen::Vector3d::Zero();
  // 0. 分兵种合法区间校验 + 变化触发一阶低通滤波
  bullet_speed = filter_bullet_speed(bullet_speed);

  // 1. Predict fly_time（与普通 Target 统一：最多 10 轮不动点迭代闭合飞行时间与自车出膛速度叠加）
  constexpr double kMinPlanDistance = 1e-3;
  constexpr double kMaxFlyTime = 2.0;
  double fly_time = 0.0;
  for (int iter = 0; iter < 10; ++iter) {
    predict::OutpostTarget pred = target;
    if (fly_time > 0.0) pred.predict(fly_time, safe_self_vel);
    Eigen::Vector3d xyz = Eigen::Vector3d::Zero();
    double min_dist = 1e10;
    for (const auto & xyza : pred.armor_xyza_list()) {
      if (!xyza.allFinite()) continue;
      const double dist = xyza.head<2>().norm();
      if (dist < min_dist) {
        min_dist = dist;
        xyz = xyza.head<3>();
      }
    }
    if (!std::isfinite(min_dist) || min_dist <= kMinPlanDistance || min_dist >= 1e10 || !xyz.allFinite()) {
      return {false};
    }
    auto bullet_traj = utils::Trajectory(bullet_speed, min_dist, xyz.z(), air_drag_k_);
    if (
      bullet_traj.unsolvable || !std::isfinite(bullet_traj.fly_time) ||
      !std::isfinite(bullet_traj.pitch) || bullet_traj.fly_time < 0.0 ||
      bullet_traj.fly_time > kMaxFlyTime) {
      return {false};
    }
    const double next_fly_time = bullet_traj.fly_time;
    const bool converged = std::abs(next_fly_time - fly_time) < 1e-4;
    fly_time = next_fly_time;
    if (converged) break;
  }
  target.predict(fly_time, safe_self_vel);

  const double max_future_delay = static_cast<double>(HORIZON - HALF_HORIZON - 1) * DT;
  const double safe_shoot_delay =
    std::isfinite(shoot_delay_) ? std::clamp(shoot_delay_, 0.0, max_future_delay) : 0.0;

  // 2. Get trajectory
  double yaw0;
  int plan_aim_id = -1;
  double aim_plate_dist = 0.0;
  double aim_plate_cos_inc = 1.0;
  bool exit_plate_visible = true;
  Trajectory traj;
  try {
    yaw0 = aim(target, bullet_speed)(0);
    plan_aim_id = aim_sel_id_;
    aim_plate_dist = debug_xyza.head<2>().norm();
    aim_plate_cos_inc = plate_cos_incidence(debug_xyza);
    if (safe_shoot_delay > 1e-4) {
      predict::OutpostTarget exit_target = target;
      exit_target.predict(safe_shoot_delay, safe_self_vel);
      const auto exit_plates = exit_target.armor_xyza_list();
      if (
        plan_aim_id >= 0 && plan_aim_id < static_cast<int>(exit_plates.size()) &&
        exit_plates[plan_aim_id].allFinite()) {
        exit_plate_visible = plate_cos_incidence(exit_plates[plan_aim_id]) >= 0.35;
      } else {
        exit_plate_visible = false;
      }
    }
    traj = get_trajectory(target, yaw0, bullet_speed, safe_self_vel);
  } catch (const std::exception & e) {
    utils::logger()->warn("Unsolvable outpost target {:.2f}", bullet_speed);
    return {false};
  }

  if (!traj.allFinite()) {
    utils::logger()->warn("[Planner] Trajectory non-finite on OutpostTarget, fail-closed");
    reset_selection();
    return {false};
  }

  // 3. Solve yaw
  Eigen::VectorXd x0(2);
  x0 << traj(0, 0), traj(1, 0);
  tiny_set_x0(yaw_solver_, x0);

  yaw_solver_->work->Xref = traj.block(0, 0, 2, HORIZON);
  tiny_solve(yaw_solver_);

  // 4. Solve pitch
  x0 << traj(2, 0), traj(3, 0);
  tiny_set_x0(pitch_solver_, x0);

  pitch_solver_->work->Xref = traj.block(2, 0, 2, HORIZON);
  tiny_solve(pitch_solver_);

  auto shoot_offset_ = 2;
  const int delay_offset = std::clamp(
    static_cast<int>(std::llround(safe_shoot_delay / DT)),
    0, HORIZON - HALF_HORIZON - 1);
  if (!mpc_workspace_finite(yaw_solver_) || !mpc_workspace_finite(pitch_solver_)) {
    utils::logger()->warn("[Planner] TinyMPC output non-finite on OutpostTarget, resetting workspace & fail-closed");
    reset_mpc_workspace(yaw_solver_);
    reset_mpc_workspace(pitch_solver_);
    reset_selection();
    return {false};
  }

  Plan plan;
  plan.control = true;
  plan.aim_plate_index = plan_aim_id;
  plan.aim_plate_dist = static_cast<float>(aim_plate_dist);
  plan.aim_plate_cos_inc = static_cast<float>(aim_plate_cos_inc);

  plan.target_yaw = utils::limit_rad(traj(0, HALF_HORIZON) + yaw0);
  
  plan.target_pitch = traj(2, HALF_HORIZON);

  plan.yaw = utils::limit_rad(yaw_solver_->work->x(0, HALF_HORIZON) + yaw0);
  plan.yaw_vel = yaw_solver_->work->x(1, HALF_HORIZON);

  plan.yaw_acc = yaw_solver_->work->u(0, HALF_HORIZON);

  plan.pitch = pitch_solver_->work->x(0, HALF_HORIZON);
  plan.pitch_vel = pitch_solver_->work->x(1, HALF_HORIZON);
  plan.pitch_acc = pitch_solver_->work->u(0, HALF_HORIZON);
  fill_check_angles(plan, yaw0, active_lead_time_);

  const bool near_on_traj =
    std::hypot(
      traj(0, HALF_HORIZON + shoot_offset_) - yaw_solver_->work->x(0, HALF_HORIZON + shoot_offset_),
      traj(2, HALF_HORIZON + shoot_offset_) -
        pitch_solver_->work->x(0, HALF_HORIZON + shoot_offset_)) < fire_thresh_;
  bool exit_on_traj = true;
  if (safe_shoot_delay > 1e-4) {
    exit_on_traj =
      std::hypot(
        traj(0, HALF_HORIZON + delay_offset) - yaw_solver_->work->x(0, HALF_HORIZON + delay_offset),
        traj(2, HALF_HORIZON + delay_offset) -
          pitch_solver_->work->x(0, HALF_HORIZON + delay_offset)) < fire_thresh_;
  }
  plan.fire = near_on_traj && exit_on_traj && exit_plate_visible;
  return plan;
}

Eigen::Matrix<double, 2, 1> Planner::aim(const predict::OutpostTarget & target, double bullet_speed)
{
  Eigen::Vector3d xyz = Eigen::Vector3d::Zero();
  double yaw = 0.0;
  auto min_dist = 1e10;

  const auto armor_xyza_list = target.armor_xyza_list();
  for (int i = 0; i < static_cast<int>(armor_xyza_list.size()); ++i) {
    const auto & xyza = armor_xyza_list[i];
    if (!xyza.allFinite()) continue;
    auto dist = xyza.head<2>().norm();
    if (dist < min_dist) {
      min_dist = dist;
      xyz = xyza.head<3>();
      yaw = xyza[3];
      aim_sel_id_ = i;
    }
  }
  if (!std::isfinite(min_dist) || min_dist <= 1e-3 || min_dist >= 1e10) {
    throw std::runtime_error("Degenerate outpost distance!");
  }
  debug_xyza = Eigen::Vector4d(xyz.x(), xyz.y(), xyz.z(), yaw);

  auto azim = std::atan2(xyz.y(), xyz.x());
  auto bullet_traj = utils::Trajectory(bullet_speed, min_dist, xyz.z(), air_drag_k_);
  if (bullet_traj.unsolvable || !std::isfinite(bullet_traj.pitch) || !std::isfinite(bullet_traj.fly_time)) {
    throw std::runtime_error("Unsolvable bullet trajectory!");
  }

  return {utils::limit_rad(azim + yaw_offset_), -bullet_traj.pitch - pitch_offset_};
}

Trajectory Planner::get_trajectory(
  predict::OutpostTarget & target, double yaw0, double bullet_speed,
  const Eigen::Vector3d & self_vel)
{
  Trajectory traj;

  target.predict(-DT * (HALF_HORIZON + 1), self_vel);
  auto yaw_pitch_last = aim(target, bullet_speed);

  target.predict(DT, self_vel);
  auto yaw_pitch = aim(target, bullet_speed);

  for (int i = 0; i < HORIZON; i++) {
    target.predict(DT, self_vel);
    auto yaw_pitch_next = aim(target, bullet_speed);

    auto yaw_vel = utils::limit_rad(yaw_pitch_next(0) - yaw_pitch_last(0)) / (2 * DT);
    auto pitch_vel = (yaw_pitch_next(1) - yaw_pitch_last(1)) / (2 * DT);

    traj.col(i) << utils::limit_rad(yaw_pitch(0) - yaw0), yaw_vel, yaw_pitch(1), pitch_vel;

    yaw_pitch_last = yaw_pitch;
    yaw_pitch = yaw_pitch_next;
  }

  return traj;
}

// ============ TargetVariant 版本的实现 ============

Plan Planner::plan(TargetVariant target, double bullet_speed, const Eigen::Vector3d & self_vel)
{
  return std::visit([this, bullet_speed, &self_vel](auto & t) {
    return this->plan(t, bullet_speed, self_vel);
  }, target);
}

Plan Planner::plan(std::optional<TargetVariant> target, double bullet_speed)
{
  return plan(
    std::move(target), bullet_speed, std::chrono::steady_clock::now(), Eigen::Vector3d::Zero());
}

Plan Planner::plan(
  std::optional<TargetVariant> target, double bullet_speed,
  std::chrono::steady_clock::time_point now,
  const Eigen::Vector3d & self_vel)
{
  if (!target.has_value()) { reset_selection(); return {false}; }

  const Eigen::Vector3d safe_self_vel =
    self_vel.allFinite() ? self_vel : Eigen::Vector3d::Zero();
  auto t_wall_entry = std::chrono::steady_clock::now();

  // 使用 std::visit 获取 ekf_x
  double omega = std::visit([](auto & t) { return std::abs(t.ekf_x()[7]); }, *target);
  double delay_time = omega > decision_speed_ ? high_speed_delay_time_ : low_speed_delay_time_;
  // compute_lead_：仅在启用挂钟补偿时（实车默认开启）叠加 MPC 求解耗时 EMA；仿真时钟/离线单测关闭以保严格确定性。
  // shoot_delay_（拨弹发弹延迟）已与云台瞄准角 lead_time 解耦：云台跟踪仅补偿通信/执行滞后与计算耗时，
  // 避免拨弹延迟期间云台持续跟进而被双重提前；shoot_delay_ 专门用于开火时的未来出膛双时刻校验。
  const double active_compute_lead = compensate_compute_time_ ? compute_lead_ : 0.0;
  double lead_time = delay_time + active_compute_lead;
  if (!std::isfinite(lead_time)) {
    lead_time = 0.0;
  } else {
    lead_time = std::clamp(lead_time, -1.0, 2.0);
  }

  auto future = now + std::chrono::microseconds(static_cast<int64_t>(std::llround(lead_time * 1e6)));

  // 延迟预判步同步扣除自车在 lead_time 内的位移（普通 Target 与 OutpostTarget 统一注入 self_vel）
  std::visit([&future, &safe_self_vel](auto & t) { t.predict(future, safe_self_vel); }, *target);

  struct LeadScopeGuard
  {
    double & slot;
    double prev;
    ~LeadScopeGuard() { slot = prev; }
  } lead_guard{active_lead_time_, active_lead_time_};
  active_lead_time_ = lead_time;

  auto result = plan(*target, bullet_speed, safe_self_vel);

  if (compensate_compute_time_) {
    // 本帧求解耗时 → EMA 更新(留给下一帧) + 交给 PerformanceMonitor 定期打印
    double this_compute =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall_entry).count();
    compute_lead_ = 0.9 * compute_lead_ + 0.1 * this_compute;
    perf_.record("mpc_compute", static_cast<uint64_t>(this_compute * 1e6));
  }

  return result;
}

}  // namespace plan
