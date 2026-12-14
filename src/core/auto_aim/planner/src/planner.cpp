#include "planner.hpp"

#include <vector>
#include <algorithm>
#include <cmath>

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
  plate_switch_margin_ = config.plate_switch_margin;
  plate_switch_hold_time_ = config.plate_switch_hold_time;
  max_fire_aim_jump_ = config.max_fire_aim_jump;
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

  setup_yaw_solver(config);
  setup_pitch_solver(config);
}

// 子弹飞行时间补偿（含可选自车世界系速度 self_vel：弹丸出膛继承 v_self，
// d_eff(t_f) = r(t_0) + (v_enemy - v_self)*t_f + delta_plate(theta_0 + omega*t_f)）
Plan Planner::plan(predict::Target target, double bullet_speed, const Eigen::Vector3d & self_vel)
{
  const Eigen::Vector3d safe_self_vel =
    self_vel.allFinite() ? self_vel : Eigen::Vector3d::Zero();
  // 0. Check bullet speed (显式拦截 NaN/Inf，避免非有限值绕过区间比较污染弹道)
  if (!std::isfinite(bullet_speed) || bullet_speed < 10.0 || bullet_speed > 25.0) {
    bullet_speed = 22.0;
  }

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
    select_plate(target);  // Assess visibility at the predicted projectile arrival time.
    yaw0 = aim(target, bullet_speed)(0);
    plan_aim_id = aim_sel_id_;
    aim_plate_dist = debug_xyza.head<2>().norm();
    aim_plate_cos_inc = plate_cos_incidence(debug_xyza);
    // 必须在 get_trajectory(target, ...) 推进 target 时间状态之前，基于 t_arrival 评估 t_arrival + safe_shoot_delay 可见性；
    // 旋转多板模式下与 select_plate 的切板阈 (0.50) 对齐，防止拨弹延迟窗内半途触发切板甩头。
    if (safe_shoot_delay > 1e-4) {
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

  // 转速自适应切板滞回：静态/低速保留完整 plate_switch_hold_time_ 防临界抖动；
  // 随 |omega| 平滑收窄滞回并在旋转旧板转入 >60° 侧刃时直接切向最正对的新板（不受长短轴距离差阻挡）。
  const double abs_omega = std::abs(target.ekf_x()[7]);
  const bool spinning = std::isfinite(abs_omega) && abs_omega >= 1.0;
  const double omega_scale = std::isfinite(abs_omega) && abs_omega > 1e-3 ? abs_omega : 1e-3;
  const double smooth_hold = std::min(plate_switch_hold_time_, std::max(0.015, 0.10 / omega_scale));
  const double alpha = std::isfinite(abs_omega) ? std::clamp((abs_omega - 0.5) / 1.0, 0.0, 1.0) : 0.0;
  const double eff_hold = plate_switch_hold_time_ * (1.0 - alpha) + smooth_hold * alpha;
  const double eff_margin =
    plate_switch_margin_ * (1.0 - alpha) + std::min(plate_switch_margin_, 0.01) * alpha;

  const bool force_observed = target.single_plate_mode || model_changed || target.transitioning();
  int next = selected_plate_;
  if (force_observed) {
    next = target.last_id;
  } else if (
    new_track || selected_plate_ < 0 || selected_plate_ >= static_cast<int>(plates.size()) ||
    !plate_visible(plates[selected_plate_])) {
    next = best;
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

  if (next != selected_plate_ || model_changed || new_track) {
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

Eigen::Matrix<double, 2, 1> Planner::aim(const predict::Target & target, double bullet_speed)
{
  Eigen::Vector3d xyz;
  double yaw;

  const auto xyza = target.armor_xyza_list().at(selected_plate_);
  if (!xyza.allFinite()) throw std::runtime_error("Non-finite armor pose!");
  xyz = xyza.head<3>();
  yaw = xyza[3];
  aim_sel_id_ = selected_plate_;
  debug_xyza = Eigen::Vector4d(xyz.x(), xyz.y(), xyz.z(), yaw);

  const double horiz_dist = xyz.head<2>().norm();
  if (!std::isfinite(horiz_dist) || horiz_dist <= 1e-3) {
    throw std::runtime_error("Degenerate target distance!");
  }
  auto azim = std::atan2(xyz.y(), xyz.x());
  auto bullet_traj = utils::Trajectory(bullet_speed, horiz_dist, xyz.z(), air_drag_k_);
  if (bullet_traj.unsolvable || !std::isfinite(bullet_traj.pitch) || !std::isfinite(bullet_traj.fly_time)) {
    throw std::runtime_error("Unsolvable bullet trajectory!");
  }

  return {utils::limit_rad(azim + yaw_offset_), -bullet_traj.pitch - pitch_offset_};
}

// 轨迹生成中的连续预测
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
  // 0. Check bullet speed (显式拦截 NaN/Inf)
  if (!std::isfinite(bullet_speed) || bullet_speed < 10.0 || bullet_speed > 25.0) {
    bullet_speed = 22.0;
  }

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
