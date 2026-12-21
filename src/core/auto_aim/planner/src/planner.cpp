#include "planner.hpp"

#include <algorithm>
#include <array>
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
  if (!solver || !solver->work || !solver->solution) return false;
  const auto * w = solver->work;
  const auto * s = solver->solution;
  return w->x.allFinite() && w->u.allFinite() &&
         w->vnew.allFinite() && w->znew.allFinite() &&
         w->g.allFinite() && w->y.allFinite() &&
         s->x.allFinite() && s->u.allFinite();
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
  w->status = 0;
  if (solver->solution) {
    solver->solution->x.setZero();
    solver->solution->u.setZero();
    solver->solution->iter = 0;
    solver->solution->solved = 0;
  }
}

void destroy_tiny_solver(TinySolver *& solver)
{
  if (!solver) return;
  delete solver->solution;
  delete solver->cache;
  delete solver->settings;
  delete solver->work;
  delete solver;
  solver = nullptr;
}

struct DebugXyzaGuard
{
  Eigen::Vector4d & ref;
  Eigen::Vector4d saved;
  explicit DebugXyzaGuard(Eigen::Vector4d & target_ref) : ref(target_ref), saved(target_ref) {}
  ~DebugXyzaGuard() { ref = saved; }
};
}  // namespace

Planner::~Planner()
{
  destroy_tiny_solver(yaw_solver_);
  destroy_tiny_solver(pitch_solver_);
}

Planner::Planner(const app_config::PlannerConfig & config)
{
  // 字段从 SubConfig 注入（消除原 ctor + setup_yaw_solver + setup_pitch_solver 三次 utils::load）。
  yaw_offset_ = config.yaw_offset / 57.3;
  pitch_offset_ = config.pitch_offset / 57.3;
  fire_thresh_ = config.fire_thresh;
  decision_speed_ = config.decision_speed;
  high_speed_delay_time_ = config.high_speed_delay_time;
  low_speed_delay_time_ = config.low_speed_delay_time;
  max_track_spin_omega_ = config.max_track_spin_omega;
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
  max_pitch_acc_ = config.max_pitch_acc;
  max_yaw_vel_ = config.max_yaw_vel;
  max_pitch_vel_ = config.max_pitch_vel;
  vel_ff_ramp_time_ = config.vel_ff_ramp_time;
  utils::logger()->info("[Planner] plate selection margin={:.3f}m hold={:.3f}s fire_jump={:.3f}rad",
    plate_switch_margin_, plate_switch_hold_time_, max_fire_aim_jump_);
  utils::logger()->info(
    "[Planner] vel_ff guard          = max_yaw_vel={:.2f} max_pitch_vel={:.2f} rad/s ramp={:.3f} s",
    max_yaw_vel_, max_pitch_vel_, vel_ff_ramp_time_);

  utils::logger()->info("[Planner] yaw_offset            = {:.3f} deg ({:.6f} rad)", yaw_offset_ * 57.3, yaw_offset_);
  utils::logger()->info("[Planner] pitch_offset          = {:.3f} deg ({:.6f} rad)", pitch_offset_ * 57.3, pitch_offset_);
  utils::logger()->info("[Planner] fire_thresh           = {:.6f}", fire_thresh_);
  utils::logger()->info("[Planner] decision_speed        = {:.3f}", decision_speed_);
  utils::logger()->info("[Planner] high_speed_delay_time = {:.6f}", high_speed_delay_time_);
  utils::logger()->info("[Planner] low_speed_delay_time  = {:.6f}", low_speed_delay_time_);
  utils::logger()->info("[Planner] max_track_spin_omega  = {:.3f} rad/s (0=auto)", max_track_spin_omega_);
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

bool Planner::solve_axis_mpc(
  TinySolver * solver,
  const Eigen::Ref<const Eigen::Matrix<double, 2, HORIZON>> & xref,
  double max_acc,
  Eigen::Matrix<double, 2, HORIZON> & x_proj,
  Eigen::Matrix<double, 1, HORIZON - 1> & u_proj)
{
  if (!solver || !solver->work || !solver->solution || !xref.allFinite() ||
      !std::isfinite(max_acc) || max_acc <= 0.0) {
    return false;
  }

  auto * w = solver->work;
  // 每帧从当前参考轨迹洁净初始化松弛/对偶变量：消除跨 yaw0 坐标系与 Target/Outpost 共用 solver 带来的热启动污染，
  // 同时让平滑无约束场景在 1 轮 ADMM 内精确早停。
  w->Xref = xref;
  w->v = xref;
  w->vnew = xref;
  w->g.setZero();
  w->z.setZero();
  w->znew.setZero();
  w->y.setZero();

  Eigen::VectorXd x0(2);
  x0 << xref(0, 0), xref(1, 0);
  tiny_set_x0(solver, x0);

  tiny_solve(solver);
  if (!mpc_workspace_finite(solver)) {
    return false;
  }

  // 消费投影解 solution->u 并做严格离散运动学前向展开：
  // 无论 ADMM 是否提前收敛，均 100% 保证 |acc| <= max_acc 且 (pos, vel, acc) 严格自洽。
  u_proj = solver->solution->u.cwiseMax(-max_acc).cwiseMin(max_acc);
  x_proj.col(0) = xref.col(0);
  for (int k = 0; k < HORIZON - 1; ++k) {
    x_proj(0, k + 1) = x_proj(0, k) + DT * x_proj(1, k);
    x_proj(1, k + 1) = x_proj(1, k) + DT * u_proj(0, k);
  }
  return x_proj.allFinite() && u_proj.allFinite();
}

void Planner::fill_check_angles(
  Plan & plan,
  const Eigen::Matrix<double, 2, HORIZON> & yaw_proj,
  const Eigen::Matrix<double, 2, HORIZON> & pitch_proj,
  double yaw0, double lead_time) const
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
    const double yaw_i0 = yaw_proj(0, i0);
    const double yaw_step = utils::limit_rad(yaw_proj(0, i1) - yaw_i0);
    const double rel_yaw = yaw_i0 + frac * yaw_step;
    const double pitch =
      pitch_proj(0, i0) + frac * (pitch_proj(0, i1) - pitch_proj(0, i0));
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

void Planner::reset_ff_ramp()
{
  ff_ramp_active_ = false;
  ff_ramp_completed_ = false;
  ff_ramp_is_outpost_ = false;
  ff_ramp_track_ = {};
  ff_ramp_start_ = {};
}

void Planner::apply_vel_ff_guard(
  Plan & plan,
  bool is_outpost,
  bool bypass_ramp,
  std::chrono::steady_clock::time_point track_id,
  std::chrono::steady_clock::time_point eval_stamp)
{
  auto clamp_axis = [](float v, double lim) -> double {
    const double d = static_cast<double>(v);
    if (!std::isfinite(d)) return 0.0;
    if (!std::isfinite(lim) || lim <= 0.0) return d;
    return std::clamp(d, -lim, lim);
  };

  double yv = clamp_axis(plan.yaw_vel, max_yaw_vel_);
  double pv = clamp_axis(plan.pitch_vel, max_pitch_vel_);

  if (bypass_ramp) {
    // 合成夹具（无真实轨时戳）仅执行硬限幅并清理渐入态，防止状态跨混用调用泄漏
    reset_ff_ramp();
  } else if (std::isfinite(vel_ff_ramp_time_) && vel_ff_ramp_time_ > 1e-6) {
    const auto clock_stamp = active_plan_now_.value_or(eval_stamp);
    const bool need_new_ramp =
      !ff_ramp_active_ || (ff_ramp_is_outpost_ != is_outpost) || (track_id != ff_ramp_track_);
    if (need_new_ramp) {
      ff_ramp_active_ = true;
      ff_ramp_completed_ = false;
      ff_ramp_is_outpost_ = is_outpost;
      ff_ramp_track_ = track_id;
      ff_ramp_start_ = clock_stamp;
    }
    double elapsed = utils::delta_time(clock_stamp, ff_ramp_start_);
    if (elapsed < -0.5) {
      // 大幅时钟回拨（如离线多包切换）重新锚定渐入起点
      ff_ramp_start_ = clock_stamp;
      ff_ramp_completed_ = false;
      elapsed = 0.0;
    }
    double alpha = 1.0;
    if (!ff_ramp_completed_) {
      alpha = std::clamp(elapsed / vel_ff_ramp_time_, 0.0, 1.0);
      if (alpha >= 1.0 - 1e-9) {
        ff_ramp_completed_ = true;
        alpha = 1.0;
      }
    }
    yv *= alpha;
    pv *= alpha;
  }

  plan.yaw_vel = static_cast<float>(yv);
  plan.pitch_vel = static_cast<float>(pv);
}

// 子弹飞行时间补偿（含可选自车世界系速度 self_vel：弹丸出膛继承 v_self，
// d_eff(t_f) = r(t_0) + (v_enemy - v_self)*t_f + delta_plate(theta_0 + omega*t_f)）
Plan Planner::plan(predict::Target target, double bullet_speed, const Eigen::Vector3d & self_vel)
{
  const Eigen::Vector3d safe_self_vel =
    self_vel.allFinite() ? self_vel : Eigen::Vector3d::Zero();
  // 0. 分兵种合法区间校验 + 变化触发一阶低通滤波
  bullet_speed = filter_bullet_speed(bullet_speed);

  // 1. Predict fly_time（最多 10 轮不动点迭代闭合飞行时间、目标位移与自车出膛速度叠加；
  //    后半段 iter >= 4 采用 0.5 欠松弛阻尼抑制 2-周期振荡，收敛阈 0.1 ms 早停）
  constexpr double kMinPlanDistance = 1e-3;
  constexpr double kMaxFlyTime = 2.0;
  double fly_time = 0.0;
  double fly_time_residual = 0.0;
  bool fly_time_converged = false;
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
      reset_ff_ramp();
      return {false};
    }
    auto bullet_traj = utils::Trajectory(bullet_speed, min_dist, xyz.z(), air_drag_k_);
    if (
      bullet_traj.unsolvable || !std::isfinite(bullet_traj.fly_time) ||
      !std::isfinite(bullet_traj.pitch) || bullet_traj.fly_time < 0.0 ||
      bullet_traj.fly_time > kMaxFlyTime) {
      reset_selection();
      reset_ff_ramp();
      return {false};
    }
    const double next_fly_time = bullet_traj.fly_time;
    fly_time_residual = std::abs(next_fly_time - fly_time);
    if (fly_time_residual < 1e-4) {
      fly_time = next_fly_time;
      fly_time_converged = true;
      break;
    }
    fly_time = (iter >= 4) ? (0.5 * (fly_time + next_fly_time)) : next_fly_time;
  }
  if (!fly_time_converged) {
    const auto warn_now = std::chrono::steady_clock::now();
    if (
      last_fly_time_warn_ == std::chrono::steady_clock::time_point{} ||
      utils::delta_time(warn_now, last_fly_time_warn_) >= 1.0)
    {
      utils::logger()->warn(
        "[Planner] 飞时迭代 10 轮未收敛 (fly_time={:.4f}s, residual={:.4f}s, vb={:.2f}m/s)",
        fly_time, fly_time_residual, bullet_speed);
      last_fly_time_warn_ = warn_now;
    }
  }
  target.predict(fly_time, safe_self_vel);

  const double max_future_delay = static_cast<double>(HORIZON - HALF_HORIZON - 1) * DT;
  const double safe_shoot_delay =
    std::isfinite(shoot_delay_) ? std::clamp(shoot_delay_, 0.0, max_future_delay) : 0.0;
  const int delay_offset = std::clamp(
    static_cast<int>(std::llround(safe_shoot_delay / DT)),
    0, HORIZON - HALF_HORIZON - 1);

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
    // - 窗外预瞄 PreAimBoundary 模式：云台停靠来板边界点等待来板入窗，期间禁火不浪费热量；
    // - 常规/锯齿波追板模式：无条件检验被选板在 t_arrival + safe_shoot_delay 时处于有效正向可见面（含 shoot_delay=0）。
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
    } else if (spin_aim_mode_ == SpinAimMode::PreAimBoundary) {
      exit_plate_visible = false;
    } else {
      const bool spinning_multi =
        !target.single_plate_mode && std::isfinite(target.ekf_x()[7]) &&
        std::abs(target.ekf_x()[7]) >= 1.0;
      const double min_exit_cos = spinning_multi ? 0.50 : 0.35;
      if (safe_shoot_delay > 1e-4) {
        predict::Target exit_target = target;
        exit_target.predict(safe_shoot_delay, safe_self_vel);
        const auto exit_plates = exit_target.armor_xyza_list();
        if (
          plan_aim_id >= 0 && plan_aim_id < static_cast<int>(exit_plates.size()) &&
          exit_plates[plan_aim_id].allFinite()) {
          exit_plate_visible = plate_cos_incidence(exit_plates[plan_aim_id]) >= min_exit_cos;
        } else {
          exit_plate_visible = false;
        }
      } else {
        exit_plate_visible = std::isfinite(aim_plate_cos_inc) && aim_plate_cos_inc >= min_exit_cos;
      }
    }
    {
      DebugXyzaGuard guard(debug_xyza);
      traj = get_trajectory(target, yaw0, bullet_speed, safe_self_vel, std::max(2, delay_offset));
    }
  } catch (const std::exception & e) {
    utils::logger()->warn("Unsolvable target {:.2f}", bullet_speed);
    reset_selection();
    reset_ff_ramp();
    return {false};
  }

  if (!traj.allFinite()) {
    utils::logger()->warn("[Planner] Trajectory non-finite on Target, fail-closed");
    reset_selection();
    reset_ff_ramp();
    return {false};
  }

  // 3. Solve yaw & pitch with projected solution + kinematically consistent rollout
  Eigen::Matrix<double, 2, HORIZON> yaw_proj;
  Eigen::Matrix<double, 1, HORIZON - 1> yaw_u_proj;
  Eigen::Matrix<double, 2, HORIZON> pitch_proj;
  Eigen::Matrix<double, 1, HORIZON - 1> pitch_u_proj;
  if (
    !solve_axis_mpc(yaw_solver_, traj.block<2, HORIZON>(0, 0), max_yaw_acc_, yaw_proj, yaw_u_proj) ||
    !solve_axis_mpc(
      pitch_solver_, traj.block<2, HORIZON>(2, 0), max_pitch_acc_, pitch_proj, pitch_u_proj)) {
    utils::logger()->warn("[Planner] TinyMPC output non-finite on Target, resetting workspace & fail-closed");
    reset_mpc_workspace(yaw_solver_);
    reset_mpc_workspace(pitch_solver_);
    reset_selection();
    reset_ff_ramp();
    return {false};
  }

  auto shoot_offset_ = 2;

  Plan plan;
  plan.control = true;
  plan.aim_plate_index = plan_aim_id;
  plan.aim_plate_dist = static_cast<float>(aim_plate_dist);
  plan.aim_plate_cos_inc = static_cast<float>(aim_plate_cos_inc);

  plan.target_yaw = utils::limit_rad(traj(0, HALF_HORIZON) + yaw0);
  plan.target_pitch = traj(2, HALF_HORIZON);

  plan.yaw = utils::limit_rad(yaw_proj(0, HALF_HORIZON) + yaw0);
  plan.yaw_vel = yaw_proj(1, HALF_HORIZON);
  plan.yaw_acc = yaw_u_proj(0, HALF_HORIZON);

  plan.pitch = pitch_proj(0, HALF_HORIZON);
  plan.pitch_vel = pitch_proj(1, HALF_HORIZON);
  plan.pitch_acc = pitch_u_proj(0, HALF_HORIZON);
  fill_check_angles(plan, yaw_proj, pitch_proj, yaw0, active_lead_time_);

  const bool near_on_traj =
    std::hypot(
      traj(0, HALF_HORIZON + shoot_offset_) - yaw_proj(0, HALF_HORIZON + shoot_offset_),
      traj(2, HALF_HORIZON + shoot_offset_) -
        pitch_proj(0, HALF_HORIZON + shoot_offset_)) < fire_thresh_;
  // 双时刻判火：当 safe_shoot_delay > 0 时，额外校验未来出膛时刻 (t_now + safe_shoot_delay) 的轨迹贴合度，
  // 以及被选板在出膛并飞行到达时仍处于有效正向可见面（防止现在对准但拨弹延迟后已转入侧刃切板脱靶）。
  bool exit_on_traj = true;
  if (safe_shoot_delay > 1e-4) {
    exit_on_traj =
      std::hypot(
        traj(0, HALF_HORIZON + delay_offset) - yaw_proj(0, HALF_HORIZON + delay_offset),
        traj(2, HALF_HORIZON + delay_offset) -
          pitch_proj(0, HALF_HORIZON + delay_offset)) < fire_thresh_;
  }
  plan.fire = near_on_traj && exit_on_traj && exit_plate_visible;
  const bool command_jump = command_valid_ &&
    (std::abs(utils::limit_rad(plan.yaw - last_command_yaw_)) > max_fire_aim_jump_ ||
     std::abs(plan.pitch - last_command_pitch_) > max_fire_aim_jump_);
  // 使用 max(observed_at, predicted_at) 计时：TEMP_LOST 外推切板后允许 settling 正常流逝，
  // 不因 observed_at 冻结而永久锁死禁火；正常帧中 predicted_at == observed_at 等价不变。
  const auto eval_stamp = std::max(target.observed_at(), target.predicted_at());
  // 输出端速度前馈护栏（置于 fill_check_angles 之后，对位置/check_yaw/fire 零扰动；
  // 仅无真实建轨时间戳的合成夹具跳过渐入，真实在线第 0 帧目标含移动底盘同样受软渐入保护）。
  apply_vel_ff_guard(
    plan, /*is_outpost=*/false, /*bypass_ramp=*/(!target.has_track_timestamp()),
    target.tracking_started_at(), eval_stamp);
  const bool settling = utils::delta_time(eval_stamp, selected_since_) < selection_settling_time_;
  const bool fly_time_ok_for_fire = fly_time_converged || (fly_time_residual <= 0.01);
  plan.fire = plan.fire && fly_time_ok_for_fire && !target.transitioning() && !settling && !command_jump;
  last_command_yaw_ = plan.yaw;
  last_command_pitch_ = plan.pitch;
  command_valid_ = plan.control;
  return plan;
}

// 系统延迟时间的补偿（委托给 TargetVariant 统一实现，共享 lead_time 护栏与 compute_lead_ 逻辑）
Plan Planner::plan(std::optional<predict::Target> target, double bullet_speed)
{
  if (!target.has_value()) { reset_selection(); reset_ff_ramp(); return {false}; }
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
  // rho=50 匹配 Q~O(1e6..1e7), R=1, DT=0.01 的 Hessian 量级 (B^T P B ~ O(20))；
  // max_iter=50 在平滑场景 1 轮早停，在阶跃/锯齿波下使投影解与动力学展开误差 < 1e-3 rad。
  constexpr double kTinyMpcRho = 50.0;
  tiny_setup(&yaw_solver_, A, B, f, Q.asDiagonal(), R.asDiagonal(), kTinyMpcRho, 2, 1, HORIZON, 0);

  Eigen::MatrixXd x_min = Eigen::MatrixXd::Constant(2, HORIZON, -1e17);
  Eigen::MatrixXd x_max = Eigen::MatrixXd::Constant(2, HORIZON, 1e17);
  Eigen::MatrixXd u_min = Eigen::MatrixXd::Constant(1, HORIZON - 1, -max_yaw_acc);
  Eigen::MatrixXd u_max = Eigen::MatrixXd::Constant(1, HORIZON - 1, max_yaw_acc);
  tiny_set_bound_constraints(yaw_solver_, x_min, x_max, u_min, u_max);

  yaw_solver_->settings->max_iter = 40;
  yaw_solver_->settings->abs_pri_tol = 1e-2;
  yaw_solver_->settings->abs_dua_tol = 5e-2;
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
  constexpr double kTinyMpcRho = 50.0;
  tiny_setup(&pitch_solver_, A, B, f, Q.asDiagonal(), R.asDiagonal(), kTinyMpcRho, 2, 1, HORIZON, 0);

  Eigen::MatrixXd x_min = Eigen::MatrixXd::Constant(2, HORIZON, -1e17);
  Eigen::MatrixXd x_max = Eigen::MatrixXd::Constant(2, HORIZON, 1e17);
  Eigen::MatrixXd u_min = Eigen::MatrixXd::Constant(1, HORIZON - 1, -max_pitch_acc);
  Eigen::MatrixXd u_max = Eigen::MatrixXd::Constant(1, HORIZON - 1, max_pitch_acc);
  tiny_set_bound_constraints(pitch_solver_, x_min, x_max, u_min, u_max);

  pitch_solver_->settings->max_iter = 40;
  pitch_solver_->settings->abs_pri_tol = 1e-2;
  pitch_solver_->settings->abs_dua_tol = 5e-2;
}

void Planner::reset_selection()
{
  selected_plate_ = pending_plate_ = -1;
  have_selection_ = command_valid_ = false;
  selection_settling_time_ = plate_switch_hold_time_;
  spin_aim_mode_ = SpinAimMode::NormalPlate;
  center_degraded_hyst_ = false;
  center_locked_pair_ = -1;
  pre_aim_plate_id_ = -1;
  pre_aim_half_window_ = 0.0;
  reset_mpc_workspace(yaw_solver_);
  reset_mpc_workspace(pitch_solver_);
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

  // 相邻装甲板角步距的一半（4 板 45°、3 板 60°、2 板平衡步兵 90°）
  const double phi_half = (plates.size() == 4)
                            ? (M_PI / 4.0)
                            : ((plates.size() == 2) ? (M_PI / 2.0) : (M_PI / 3.0));
  const double L_sq =
    distance * distance + radius * radius - 2.0 * distance * radius * std::cos(phi_half);
  const double L = std::sqrt(std::max(L_sq, 1e-9));
  const double sin_A = std::clamp(radius * std::sin(phi_half) / L, 0.0, 1.0);
  const double stroke = 2.0 * std::asin(sin_A);
  if (!std::isfinite(stroke) || stroke <= 1e-6) {
    return kMaxTrackHalfWindow;
  }

  // 1) 全步距锯齿波物理临界角速度（含 max_yaw_vel_ C^1 连续梯形速度饱和支）：
  //    - 三角支 (sqrt(stroke * a) <= v_max)：omega_acc = phi_half * sqrt(a / stroke)；
  //    - 梯形支 (v_max > 0 且 sqrt(stroke * a) > v_max)：omega_acc = 2 * phi_half / (stroke / v_max + v_max / a)。
  double omega_acc = phi_half * std::sqrt(max_yaw_acc_ / stroke);
  if (
    std::isfinite(max_yaw_vel_) && max_yaw_vel_ > 1e-6 &&
    std::sqrt(stroke * max_yaw_acc_) > max_yaw_vel_)
  {
    omega_acc = (2.0 * phi_half) / (stroke / max_yaw_vel_ + max_yaw_vel_ / max_yaw_acc_);
  }
  double omega_crit = omega_acc;

  // 2) 闭环响应延迟带宽约束（仅当 high_speed_delay_time_ > 1 ms 时启用，sim.yaml 零延迟不受影响）：
  //    单板切板周期 T_plate = 2 * phi_half / |omega|。当 T_plate <= 4.0 * tau_eff（相移超 ~90°）时，
  //    纯位置闭环锯齿波追板退化为高滞后/反相甩动，令 1.68 * omega_bw 对应 T_plate = 4.0 * tau_eff，
  //    即 k_lag = 4.0 * kEnterDegradedRatio = 6.72（例：48 ms 实车入口 ~8.2 rad/s）。
  constexpr double kLagCyclesPerCrit = 4.0 * kEnterDegradedRatio;  // 6.72
  if (std::isfinite(high_speed_delay_time_) && high_speed_delay_time_ > 1e-3) {
    const double omega_bw = (2.0 * phi_half) / (kLagCyclesPerCrit * high_speed_delay_time_);
    if (std::isfinite(omega_bw) && omega_bw > 1e-6) {
      omega_crit = std::min(omega_crit, omega_bw);
    }
  }

  // 3) 可选显式上限覆写（max_track_spin_omega_ > 0 时，使 CenterDegraded 入口 <= max_track_spin_omega_）
  if (std::isfinite(max_track_spin_omega_) && max_track_spin_omega_ > 1e-3) {
    omega_crit = std::min(omega_crit, max_track_spin_omega_ / kEnterDegradedRatio);
  }

  const double omega_ratio = (omega_crit > 1e-6) ? (abs_omega / omega_crit) : 0.0;

  // 施密特滞回判定是否进入/维持超临界中心退化模式（仅 |omega| >= 2.0 rad/s 允许维持）
  if (center_degraded_hyst_) {
    out_degraded = (abs_omega >= 2.0) && (omega_ratio >= kExitDegradedRatio);
  } else {
    out_degraded = (abs_omega >= 2.0) && (omega_ratio >= kEnterDegradedRatio);
  }

  // 动态追踪半窗与 CenterDegraded 共享同一物理尺度 [kNarrowStartRatio, kEnterDegradedRatio]：
  // - 低中速 (omega_ratio <= 0.85) 保持全步距追踪弧幅（上限 55°）；
  // - 中高速 (0.85 < omega_ratio < 1.68) 随转速平滑收窄至不低于 18° 的可追踪半窗，
  //   在板间空档期切入 PreAimBoundary 提前停靠来板边界，且绝不在 [1.0, 1.68) 产生 half_window=0 禁火死区；
  // - 超过 1.68 * omega_crit 后由 CenterDegraded + armor_on_ray 无缝接管。
  constexpr double kNarrowStartRatio = 0.85;
  constexpr double kMinDynamicHalfWindow = 18.0 * M_PI / 180.0;
  const double base_half = std::min(kMaxTrackHalfWindow, phi_half);
  const double u = std::clamp(
    (omega_ratio - kNarrowStartRatio) / (kEnterDegradedRatio - kNarrowStartRatio), 0.0, 1.0);
  return std::max(kMinDynamicHalfWindow, base_half * (1.0 - 0.55 * u));
}

int Planner::pick_incoming_plate(
  const predict::Target & target, double center_yaw, double boundary_delta, double omega) const
{
  const auto plates = target.armor_xyza_list();
  if (plates.empty()) return -1;
  int best_id = 0;
  double best_wait = 1e10;
  for (int i = 0; i < static_cast<int>(plates.size()); ++i) {
    if (!plates[i].allFinite()) continue;
    const double delta = utils::limit_rad(plates[i][3] - center_yaw);
    // 沿旋转方向从当前相位 delta 推进到 boundary_delta 所需的正向角距 [0, 2π)
    double advance = (omega >= 0.0) ? (boundary_delta - delta) : (delta - boundary_delta);
    while (advance < 0.0) advance += 2.0 * M_PI;
    while (advance >= 2.0 * M_PI) advance -= 2.0 * M_PI;
    if (advance < best_wait) {
      best_wait = advance;
      best_id = i;
    }
  }
  return best_id;
}

Eigen::Vector4d Planner::compute_pre_aim_boundary_xyza(
  const predict::Target & target, int incoming_plate_id, double half_window) const
{
  const auto & x = target.ekf_x();
  const auto plates = target.armor_xyza_list();
  if (x.size() < 11 || !x.allFinite() || plates.empty()) {
    throw std::runtime_error("Invalid target state for pre-aim boundary!");
  }
  const double cx = x[0];
  const double cy = x[2];
  const double center_dist = std::hypot(cx, cy);
  if (!std::isfinite(center_dist) || center_dist <= 1e-3) {
    throw std::runtime_error("Degenerate center distance for pre-aim boundary!");
  }

  // 在锁存的 incoming_plate_id 上取该板的真实半径与高度（4 板高低板车自动对齐来板高度，
  // 且在整个 1s MPC 视界内保持常数，避免高低板方波跳变注入虚假 pitch 速度尖峰）。
  const bool use_l_h = (plates.size() == 4) && (incoming_plate_id == 1 || incoming_plate_id == 3);
  const double r_in = use_l_h ? (x[8] + x[9]) : x[8];
  const double z_in = use_l_h ? (x[4] + x[10]) : x[4];
  const double safe_r = (std::isfinite(r_in) && r_in > 1e-3 && r_in < center_dist * 0.95)
                          ? r_in
                          : std::clamp(x[8], 0.05, center_dist * 0.5);

  const double center_yaw = std::atan2(cy, cx);
  // ITL h_armor_xyz 约定：delta = limit_rad(angle - center_yaw) = 0 正对相机，
  // omega > 0 时 angle 递增，来板从 -half_window 进入；omega < 0 时来板从 +half_window 进入。
  const double boundary_delta = (x[7] >= 0.0) ? -half_window : +half_window;
  const double boundary_angle = utils::limit_rad(center_yaw + boundary_delta);
  const double bx = cx - safe_r * std::cos(boundary_angle);
  const double by = cy - safe_r * std::sin(boundary_angle);
  return Eigen::Vector4d(bx, by, z_in, boundary_angle);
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
  const auto pred_stamp = target.predicted_at();
  const auto d = target.diag();
  const double raw_omega = (target.ekf_x().size() >= 8) ? target.ekf_x()[7] : 0.0;
  const double abs_omega = std::abs(raw_omega);
  const bool spinning = std::isfinite(abs_omega) && abs_omega >= 1.0;

  const bool new_track = !have_selection_ || selection_track_ != target.tracking_started_at() ||
    stamp < selection_observation_ || utils::delta_time(stamp, selection_observation_) > 0.1;
  // 静态/低速目标仍按观测时刻去重，避免高频 MPC 重复消费同一观测误计滞回时长；
  // 旋转目标当 predicted_at() 推进时（含 TEMP_LOST 外推期）放行重选，防止锁死在已转到背面的旧板。
  const bool pred_advanced = spinning && (pred_stamp != selection_prediction_);
  if (!new_track && stamp == selection_observation_ && !pred_advanced &&
      selection_model_ == target.active_model() &&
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

  // 转速自适应切板滞回、动态锯齿波攻击窗与超临界中心退化判定：
  // - 静态/低速保留完整 plate_switch_hold_time_ 防临界抖动；
  // - 旋转多板目标基于 max_yaw_acc_ 实时计算动态攻击半窗 half_window：
  //     * 超临界 (>=1.68 * omega_crit) 切入 CenterDegraded；
  //     * 中高速动态缩窗且所有板均落出窗外时切入 PreAimBoundary 提前停靠来板边界；
  //     * 窗内有板时以施密特滞回稳定追板 NormalPlate。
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
  // 真实在线跟踪期间（update_count > 0），若从未观测到多板证据（同帧 >=2 槽位或真实换板），
  // 禁止按未验证的假想邻板位姿硬切槽位（消除遮挡重捕 25–167 ms 真空期被单板平移误判小陀螺甩向假想 1/3 号板）；
  // update_count == 0 的合成旋转单元测试夹具不受影响。
  const bool unverified_single_plate =
    target.update_count() > 0 && !target.multi_plate_observed();
  const bool force_observed =
    target.single_plate_mode || model_changed || target.transitioning() ||
    cold_starting || unverified_single_plate;
  const SpinAimMode prev_mode = spin_aim_mode_;
  const int prev_pre_aim_id = pre_aim_plate_id_;
  bool degraded = false;
  double half_window = 55.0 * M_PI / 180.0;
  if (!force_observed && spinning && plates.size() >= 2) {
    half_window = compute_spin_half_window(target, degraded);
  }
  center_degraded_hyst_ = degraded;

  const auto eval_stamp = std::max(stamp, pred_stamp);
  int next = selected_plate_;
  if (force_observed) {
    spin_aim_mode_ = SpinAimMode::NormalPlate;
    center_locked_pair_ = -1;
    pre_aim_plate_id_ = -1;
    next = (target.last_id >= 0 && target.last_id < static_cast<int>(plates.size()))
             ? target.last_id
             : best;
  } else if (degraded) {
    spin_aim_mode_ = SpinAimMode::CenterDegraded;
    pre_aim_plate_id_ = -1;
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
    center_locked_pair_ = -1;
    const double phi_half = (plates.size() == 4)
                              ? (M_PI / 4.0)
                              : ((plates.size() == 2) ? (M_PI / 2.0) : (M_PI / 3.0));
    const double base_half = std::min(55.0 * M_PI / 180.0, phi_half);
    const bool dynamic_window_active =
      spinning && plates.size() >= 2 && target.ekf_x().size() >= 11 && target.ekf_x().allFinite() &&
      half_window < base_half - 1e-3;

    if (dynamic_window_active) {
      const double cx = target.ekf_x()[0];
      const double cy = target.ekf_x()[2];
      const double center_yaw = std::atan2(cy, cx);
      const double enter_half = half_window * 0.90;
      const double exit_half = std::min(base_half, half_window * 1.10);

      bool keep_current = false;
      if (
        !new_track && prev_mode == SpinAimMode::NormalPlate &&
        selected_plate_ >= 0 && selected_plate_ < static_cast<int>(plates.size()) &&
        plates[selected_plate_].allFinite()) {
        const double cur_delta = std::abs(utils::limit_rad(plates[selected_plate_][3] - center_yaw));
        if (cur_delta <= exit_half && plate_cos_incidence(plates[selected_plate_]) >= 0.50) {
          keep_current = true;
          next = selected_plate_;
        }
      }

      if (keep_current) {
        spin_aim_mode_ = SpinAimMode::NormalPlate;
        pre_aim_plate_id_ = -1;
      } else {
        int in_window_id = -1;
        double in_window_abs_delta = 1e10;
        for (int i = 0; i < static_cast<int>(plates.size()); ++i) {
          if (!plates[i].allFinite()) continue;
          if (plate_cos_incidence(plates[i]) < 0.50) continue;
          const double ad = std::abs(utils::limit_rad(plates[i][3] - center_yaw));
          if (ad <= enter_half && ad < in_window_abs_delta) {
            in_window_abs_delta = ad;
            in_window_id = i;
          }
        }
        if (in_window_id >= 0) {
          spin_aim_mode_ = SpinAimMode::NormalPlate;
          pre_aim_plate_id_ = -1;
          next = in_window_id;
        } else {
          // 窗外板间空档期：切入 PreAimBoundary，锁存即将到达入窗门槛 enter_delta 的来板号与半窗角
          // （以 enter_delta 而非 -half_window 度量角距，避免已进入 (-half_window, -enter_half) 滞回带的
          //  最近来板被 2π 卷绕跳过！）
          spin_aim_mode_ = SpinAimMode::PreAimBoundary;
          const double enter_delta = (raw_omega >= 0.0) ? -enter_half : +enter_half;
          pre_aim_plate_id_ = pick_incoming_plate(target, center_yaw, enter_delta, raw_omega);
          // 停靠角直接对齐入窗门槛 enter_half，消除 (-half_window, -enter_half) 0.1*hw 死区台阶。
          pre_aim_half_window_ = enter_half;
          next = (pre_aim_plate_id_ >= 0) ? pre_aim_plate_id_ : ((best_facing >= 0) ? best_facing : best);
        }
      }
    } else {
      spin_aim_mode_ = SpinAimMode::NormalPlate;
      pre_aim_plate_id_ = -1;
      if (
        new_track || prev_mode != SpinAimMode::NormalPlate ||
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
        if (pending_plate_ != best) { pending_plate_ = best; pending_since_ = eval_stamp; }
        if (utils::delta_time(eval_stamp, pending_since_) >= eff_hold &&
            utils::delta_time(eval_stamp, selected_since_) >= eff_hold) next = best;
      } else {
        pending_plate_ = -1;
      }
    }
  }

  const bool mode_changed = (spin_aim_mode_ != prev_mode);
  if (spin_aim_mode_ == SpinAimMode::CenterDegraded) {
    selected_plate_ = next;
    pending_plate_ = -1;
    // 中心退化稳态下不随每块过线板刷新 selected_since_，避免误触发 settling 禁火空窗。
    if (mode_changed || model_changed || new_track) {
      selected_since_ = eval_stamp;
      selection_settling_time_ = (model_changed || new_track) ? plate_switch_hold_time_ : eff_hold;
    }
  } else if (spin_aim_mode_ == SpinAimMode::PreAimBoundary) {
    selected_plate_ = next;
    pending_plate_ = -1;
    // 预瞄边界期间本身禁火，不叠加额外 settling 计时，确保来板入窗瞬间可无缝击发。
    if (model_changed || new_track) {
      selected_since_ = eval_stamp;
      selection_settling_time_ = plate_switch_hold_time_;
    } else {
      selection_settling_time_ = 0.0;
    }
  } else if (next != selected_plate_ || mode_changed || model_changed || new_track) {
    selected_plate_ = next;
    selected_since_ = eval_stamp;
    pending_plate_ = -1;
    const bool caught_pre_aimed =
      (prev_mode == SpinAimMode::PreAimBoundary) && (prev_pre_aim_id >= 0) &&
      (next == prev_pre_aim_id) && !model_changed && !new_track;
    // 从 PreAimBoundary 平滑接住已预瞄来板时无需额外 settling 禁火空窗；
    // 模型切换/新起跟保持完整 settling 保护；高速小陀螺正常切板保持 eff_hold。
    if (caught_pre_aimed) {
      selection_settling_time_ = 0.0;
    } else {
      selection_settling_time_ = (model_changed || new_track) ? plate_switch_hold_time_ : eff_hold;
    }
  }
  if (force_observed) pending_plate_ = -1;
  have_selection_ = true;
  selection_track_ = target.tracking_started_at();
  selection_observation_ = stamp;
  selection_prediction_ = pred_stamp;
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
  if (spin_aim_mode_ == SpinAimMode::PreAimBoundary) {
    const auto xyza =
      compute_pre_aim_boundary_xyza(target, pre_aim_plate_id_, pre_aim_half_window_);
    aim_sel_id_ = (pre_aim_plate_id_ >= 0) ? pre_aim_plate_id_ : selected_plate_;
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
// - NormalPlate：沿当前选中板保持光滑无跳变参考斜坡，避免非因果双边 MPC 因未来阶跃提前拉偏当前板瞄准角；
// - 核心窗 [HALF_HORIZON - 2, HALF_HORIZON + delay_offset] 严格 fail-closed，视界外围不可解采样点安全 hold 相邻有效角。
Trajectory Planner::get_trajectory(
  predict::Target & target, double yaw0, double bullet_speed, const Eigen::Vector3d & self_vel,
  int delay_offset)
{
  Trajectory traj;

  // 采样 HORIZON + 2 个时刻：s = 0 对应 i = -1，s = i + 1 对应 traj.col(i)，s = HORIZON + 1 对应 i = HORIZON
  constexpr int kNumSamples = HORIZON + 2;
  std::array<Eigen::Matrix<double, 2, 1>, kNumSamples> samples{};
  std::array<bool, kNumSamples> valid{};
  valid.fill(false);

  target.predict(-DT * (HALF_HORIZON + 1), self_vel);
  for (int s = 0; s < kNumSamples; ++s) {
    if (s > 0) {
      target.predict(DT, self_vel);
    }
    try {
      const auto yp = aim(target, bullet_speed);
      if (yp.allFinite()) {
        samples[static_cast<std::size_t>(s)] = yp;
        valid[static_cast<std::size_t>(s)] = true;
      }
    } catch (const std::exception &) {
      valid[static_cast<std::size_t>(s)] = false;
    }
  }

  const int clamped_delay = std::clamp(delay_offset, 0, HORIZON - HALF_HORIZON - 1);
  const int core_lo = std::max(0, HALF_HORIZON - 2);
  const int core_hi = std::min(HORIZON - 1, HALF_HORIZON + clamped_delay);
  for (int i = core_lo; i <= core_hi; ++i) {
    if (!valid[static_cast<std::size_t>(i + 1)]) {
      throw std::runtime_error("Unsolvable target in core horizon window!");
    }
  }

  // 外围采样点无解时向远离核心窗方向 hold 相邻有效角（前向外围 hold 前一有效角，后向历史外围 hold 后一有效角）
  for (int s = HALF_HORIZON + 2; s < kNumSamples; ++s) {
    if (!valid[static_cast<std::size_t>(s)]) {
      samples[static_cast<std::size_t>(s)] = samples[static_cast<std::size_t>(s - 1)];
      valid[static_cast<std::size_t>(s)] = true;
    }
  }
  for (int s = HALF_HORIZON; s >= 0; --s) {
    if (!valid[static_cast<std::size_t>(s)]) {
      samples[static_cast<std::size_t>(s)] = samples[static_cast<std::size_t>(s + 1)];
      valid[static_cast<std::size_t>(s)] = true;
    }
  }

  for (int i = 0; i < HORIZON; i++) {
    const auto & yaw_pitch_last = samples[static_cast<std::size_t>(i)];
    const auto & yaw_pitch = samples[static_cast<std::size_t>(i + 1)];
    const auto & yaw_pitch_next = samples[static_cast<std::size_t>(i + 2)];

    const double yaw_vel = utils::limit_rad(yaw_pitch_next(0) - yaw_pitch_last(0)) / (2 * DT);
    const double pitch_vel = (yaw_pitch_next(1) - yaw_pitch_last(1)) / (2 * DT);

    // 相对 yaw0 连续解包裹，避免目标跨 ±π 远离 yaw0 时在 Xref 中注入 ±2π 跳变
    const double rel_yaw = (i == 0)
                             ? utils::limit_rad(yaw_pitch(0) - yaw0)
                             : (traj(0, i - 1) + utils::limit_rad(yaw_pitch(0) - yaw_pitch_last(0)));
    traj.col(i) << rel_yaw, yaw_vel, yaw_pitch(1), pitch_vel;
  }
  // 将整条解包裹曲线平移到 traj(0, HALF_HORIZON) == 0（精确锚定 yaw0）
  const double anchor_shift = traj(0, HALF_HORIZON);
  if (std::abs(anchor_shift) > 1e-6) {
    traj.row(0).array() -= anchor_shift;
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
      reset_ff_ramp();
      return {false};
    }
    auto bullet_traj = utils::Trajectory(bullet_speed, min_dist, xyz.z(), air_drag_k_);
    if (
      bullet_traj.unsolvable || !std::isfinite(bullet_traj.fly_time) ||
      !std::isfinite(bullet_traj.pitch) || bullet_traj.fly_time < 0.0 ||
      bullet_traj.fly_time > kMaxFlyTime) {
      reset_ff_ramp();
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
    } else {
      exit_plate_visible = std::isfinite(aim_plate_cos_inc) && aim_plate_cos_inc >= 0.35;
    }
    {
      DebugXyzaGuard guard(debug_xyza);
      // 锁存 t_arrival 选中的前哨站装甲板 plan_aim_id 贯穿 1s MPC 视界：
      // 彻底消除视界内切板产生的 ±8 rad/s 虚假中心差分速度脉冲（该脉冲在投影限幅下会引发 >100° 甩枪）。
      traj = get_trajectory(target, yaw0, bullet_speed, plan_aim_id, safe_self_vel);
    }
  } catch (const std::exception & e) {
    utils::logger()->warn("Unsolvable outpost target {:.2f}", bullet_speed);
    reset_ff_ramp();
    return {false};
  }

  if (!traj.allFinite()) {
    utils::logger()->warn("[Planner] Trajectory non-finite on OutpostTarget, fail-closed");
    reset_selection();
    reset_ff_ramp();
    return {false};
  }

  // 3. Solve yaw & pitch with projected solution + kinematically consistent rollout
  Eigen::Matrix<double, 2, HORIZON> yaw_proj;
  Eigen::Matrix<double, 1, HORIZON - 1> yaw_u_proj;
  Eigen::Matrix<double, 2, HORIZON> pitch_proj;
  Eigen::Matrix<double, 1, HORIZON - 1> pitch_u_proj;
  if (
    !solve_axis_mpc(yaw_solver_, traj.block<2, HORIZON>(0, 0), max_yaw_acc_, yaw_proj, yaw_u_proj) ||
    !solve_axis_mpc(
      pitch_solver_, traj.block<2, HORIZON>(2, 0), max_pitch_acc_, pitch_proj, pitch_u_proj)) {
    utils::logger()->warn("[Planner] TinyMPC output non-finite on OutpostTarget, resetting workspace & fail-closed");
    reset_mpc_workspace(yaw_solver_);
    reset_mpc_workspace(pitch_solver_);
    reset_selection();
    reset_ff_ramp();
    return {false};
  }

  auto shoot_offset_ = 2;
  const int delay_offset = std::clamp(
    static_cast<int>(std::llround(safe_shoot_delay / DT)),
    0, HORIZON - HALF_HORIZON - 1);

  Plan plan;
  plan.control = true;
  plan.aim_plate_index = plan_aim_id;
  plan.aim_plate_dist = static_cast<float>(aim_plate_dist);
  plan.aim_plate_cos_inc = static_cast<float>(aim_plate_cos_inc);

  plan.target_yaw = utils::limit_rad(traj(0, HALF_HORIZON) + yaw0);
  plan.target_pitch = traj(2, HALF_HORIZON);

  plan.yaw = utils::limit_rad(yaw_proj(0, HALF_HORIZON) + yaw0);
  plan.yaw_vel = yaw_proj(1, HALF_HORIZON);
  plan.yaw_acc = yaw_u_proj(0, HALF_HORIZON);

  plan.pitch = pitch_proj(0, HALF_HORIZON);
  plan.pitch_vel = pitch_proj(1, HALF_HORIZON);
  plan.pitch_acc = pitch_u_proj(0, HALF_HORIZON);
  fill_check_angles(plan, yaw_proj, pitch_proj, yaw0, active_lead_time_);
  const auto outpost_eval_stamp = std::max(target.observed_at(), target.predicted_at());
  apply_vel_ff_guard(
    plan, /*is_outpost=*/true, /*bypass_ramp=*/(!target.has_track_timestamp()),
    target.tracking_started_at(), outpost_eval_stamp);

  const bool near_on_traj =
    std::hypot(
      traj(0, HALF_HORIZON + shoot_offset_) - yaw_proj(0, HALF_HORIZON + shoot_offset_),
      traj(2, HALF_HORIZON + shoot_offset_) -
        pitch_proj(0, HALF_HORIZON + shoot_offset_)) < fire_thresh_;
  bool exit_on_traj = true;
  if (safe_shoot_delay > 1e-4) {
    exit_on_traj =
      std::hypot(
        traj(0, HALF_HORIZON + delay_offset) - yaw_proj(0, HALF_HORIZON + delay_offset),
        traj(2, HALF_HORIZON + delay_offset) -
          pitch_proj(0, HALF_HORIZON + delay_offset)) < fire_thresh_;
  }
  plan.fire = near_on_traj && exit_on_traj && exit_plate_visible;
  return plan;
}

Eigen::Matrix<double, 2, 1> Planner::aim(
  const predict::OutpostTarget & target, double bullet_speed, int locked_plate_id)
{
  Eigen::Vector3d xyz = Eigen::Vector3d::Zero();
  double yaw = 0.0;
  auto min_dist = 1e10;

  const auto armor_xyza_list = target.armor_xyza_list();
  if (
    locked_plate_id >= 0 && locked_plate_id < static_cast<int>(armor_xyza_list.size()) &&
    armor_xyza_list[locked_plate_id].allFinite()) {
    const auto & xyza = armor_xyza_list[locked_plate_id];
    min_dist = xyza.head<2>().norm();
    xyz = xyza.head<3>();
    yaw = xyza[3];
    aim_sel_id_ = locked_plate_id;
  } else {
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
  predict::OutpostTarget & target, double yaw0, double bullet_speed, int locked_plate_id,
  const Eigen::Vector3d & self_vel)
{
  Trajectory traj;

  target.predict(-DT * (HALF_HORIZON + 1), self_vel);
  auto yaw_pitch_last = aim(target, bullet_speed, locked_plate_id);

  target.predict(DT, self_vel);
  auto yaw_pitch = aim(target, bullet_speed, locked_plate_id);

  for (int i = 0; i < HORIZON; i++) {
    target.predict(DT, self_vel);
    auto yaw_pitch_next = aim(target, bullet_speed, locked_plate_id);

    auto yaw_vel = utils::limit_rad(yaw_pitch_next(0) - yaw_pitch_last(0)) / (2 * DT);
    auto pitch_vel = (yaw_pitch_next(1) - yaw_pitch_last(1)) / (2 * DT);

    const double rel_yaw = (i == 0)
                             ? utils::limit_rad(yaw_pitch(0) - yaw0)
                             : (traj(0, i - 1) + utils::limit_rad(yaw_pitch(0) - yaw_pitch_last(0)));
    traj.col(i) << rel_yaw, yaw_vel, yaw_pitch(1), pitch_vel;

    yaw_pitch_last = yaw_pitch;
    yaw_pitch = yaw_pitch_next;
  }
  const double anchor_shift = traj(0, HALF_HORIZON);
  if (std::abs(anchor_shift) > 1e-6) {
    traj.row(0).array() -= anchor_shift;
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
  if (!target.has_value()) { reset_selection(); reset_ff_ramp(); return {false}; }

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
    std::optional<std::chrono::steady_clock::time_point> & now_slot;
    std::optional<std::chrono::steady_clock::time_point> prev_now;
    ~LeadScopeGuard()
    {
      slot = prev;
      now_slot = prev_now;
    }
  } lead_guard{active_lead_time_, active_lead_time_, active_plan_now_, active_plan_now_};
  active_lead_time_ = lead_time;
  active_plan_now_ = now;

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
