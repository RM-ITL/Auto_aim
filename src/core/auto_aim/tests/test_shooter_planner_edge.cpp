#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include <Eigen/Geometry>

#include "app_config/app_config.hpp"
#include "bridge_time_sync.hpp"
#include "extended_kalman_filter.hpp"
#include "imu_snapshot_buffer.hpp"
#include "math_tools.hpp"
#include "outpost_target.hpp"
#include "planner.hpp"
#include "shooter.hpp"
#include "trajectory.hpp"

namespace
{

using Clock = std::chrono::steady_clock;

void check(bool ok, const std::string & message)
{
  if (!ok) {
    throw std::runtime_error(message);
  }
}

predict::Target make_static_target(double distance_m)
{
  solver::Armor_pose p;
  p.id = armor_auto_aim::three;
  p.type = armor_auto_aim::small;
  p.world_position = {distance_m, 0.0, 0.05};
  const auto ypd = utils::xyz2ypd(p.world_position);
  p.world_spherical.yaw = ypd[0];
  p.world_spherical.pitch = ypd[1];
  p.world_spherical.distance = ypd[2];
  p.world_orientation.yaw = 0.0;
  p.timestamp = 0.0;
  const auto now = Clock::now();
  return predict::Target(
    p, now, 0.24, 4,
    (Eigen::VectorXd(11) << 1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1).finished());
}

predict::OutpostTarget make_static_outpost(double distance_m)
{
  solver::Armor_pose p;
  p.id = armor_auto_aim::outpost;
  p.type = armor_auto_aim::small;
  p.world_position = {distance_m, 0.0, 0.2};
  const auto ypd = utils::xyz2ypd(p.world_position);
  p.world_spherical.yaw = ypd[0];
  p.world_spherical.pitch = ypd[1];
  p.world_spherical.distance = ypd[2];
  p.world_orientation.yaw = 0.0;
  p.timestamp = 0.0;
  Eigen::VectorXd p0(11);
  p0 << 1, 64, 1, 64, 1, 81, 0.4, 100, 1e-4, 0.1, 0.1;
  return predict::OutpostTarget(p, Clock::now(), 0.2765, p0);
}

void test_limit_rad_nonfinite_and_bounds()
{
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  check(std::isinf(utils::limit_rad(inf)), "limit_rad(+Inf) 不得死循环且保持非有限");
  check(std::isinf(utils::limit_rad(-inf)), "limit_rad(-Inf) 不得死循环且保持非有限");
  check(std::isnan(utils::limit_rad(nan)), "limit_rad(NaN) 不得死循环且保持 NaN");
  check(std::abs(utils::limit_rad(-M_PI) - M_PI) < 1e-12, "limit_rad(-pi) 应映射到 +pi");
  check(std::abs(utils::limit_rad(3.0 * M_PI) - M_PI) < 1e-12, "limit_rad(3*pi) 应映射到 +pi");
}

void test_shooter_checkfire_pi_wrap_and_nonfinite()
{
  app_config::ShooterConfig cfg;
  cfg.first_tolerance = 2.0;   // deg (~0.0349 rad)
  cfg.second_tolerance = 1.5;  // deg (~0.0262 rad)
  cfg.judge_distance = 2.0;
  cfg.auto_fire = true;
  shooter::Shooter shooter(cfg);

  const shooter::TargetVariant target = make_static_target(1.5);
  io::GimbalState gs{};
  gs.yaw = -3.13f;
  gs.pitch = -0.05f;

  // 跨 ±pi 边界：cmd_yaw=+3.13 与 gs.yaw=-3.13 实际仅差 ~0.023 rad < 0.0349 rad
  check(
    shooter.checkfire(3.13, -0.05, gs, target),
    "Shooter::checkfire 必须在跨 ±pi 边界时按环形最短角差放行");

  // 反向跨界同样成立
  gs.yaw = 3.13f;
  check(
    shooter.checkfire(-3.13, -0.05, gs, target),
    "Shooter::checkfire 反向跨 ±pi 边界时同样必须放行");

  // 超出容差时必须拒绝
  check(
    !shooter.checkfire(-2.90, -0.05, gs, target),
    "Shooter::checkfire 超出容差角差必须拒绝");

  // ±Inf / NaN 输入必须立即 fail-closed 返回 false（不得挂死）
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  check(!shooter.checkfire(inf, -0.05, gs, target), "checkfire(+Inf yaw) 必须返回 false");
  check(!shooter.checkfire(-inf, -0.05, gs, target), "checkfire(-Inf yaw) 必须返回 false");
  check(!shooter.checkfire(nan, -0.05, gs, target), "checkfire(NaN yaw) 必须返回 false");
  io::GimbalState bad_gs = gs;
  bad_gs.yaw = std::numeric_limits<float>::infinity();
  check(!shooter.checkfire(0.0, -0.05, bad_gs, target), "checkfire(Inf gs.yaw) 必须返回 false");

  // auto_fire=false 时，即便零误差瞄准也必须强制拒火
  app_config::ShooterConfig disabled_cfg = cfg;
  disabled_cfg.auto_fire = false;
  shooter::Shooter disabled_shooter(disabled_cfg);
  gs.yaw = 0.0f;
  gs.pitch = -0.05f;
  check(
    !disabled_shooter.checkfire(0.0, -0.05, gs, target),
    "Shooter::checkfire 在 auto_fire=false 时必须强制返回 false");
  check(
    shooter.checkfire(0.0, -0.05, gs, target),
    "Shooter::checkfire 在 auto_fire=true 且零误差时应返回 true");
}

void test_planner_nonfinite_bullet_speed(const std::string & config_path)
{
  const auto app_cfg = app_config::AppConfig::load(config_path);
  plan::Planner planner(app_cfg.planner);
  const auto target = make_static_target(3.0);
  const auto outpost = make_static_outpost(4.0);

  for (const double bad_speed : {
    std::numeric_limits<double>::quiet_NaN(),
    std::numeric_limits<double>::infinity(),
    0.0,
    -5.0})
  {
    const auto result = planner.plan(target, bad_speed);
    check(result.control, "Target 非有限或越界弹速回退 22 m/s 后应可正常求解");
    check(
      std::isfinite(result.yaw) && std::isfinite(result.pitch) &&
      std::isfinite(result.yaw_vel) && std::isfinite(result.pitch_vel) &&
      std::isfinite(result.yaw_acc) && std::isfinite(result.pitch_acc),
      "Target Planner 输出必须全部有限");

    const auto outpost_res = planner.plan(outpost, bad_speed);
    check(outpost_res.control, "OutpostTarget 非有限或越界弹速回退 22 m/s 后应可正常求解");
    check(
      std::isfinite(outpost_res.yaw) && std::isfinite(outpost_res.pitch),
      "OutpostTarget Planner 输出必须有限");
  }
}

void test_imu_snapshot_buffer_interpolation_gap_and_clear()
{
  tools::ImuSnapshotBuffer buf(100, 0.02, 0.10);
  const auto t0 = Clock::now();
  const auto t1 = t0 + std::chrono::milliseconds(10);
  const Eigen::Quaterniond q0(Eigen::AngleAxisd(0.0, Eigen::Vector3d::UnitZ()));
  const Eigen::Quaterniond q1(Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitZ()));
  buf.push(q0, t0);
  buf.push(q1, t1);

  const auto mid = buf.interpolate(t0 + std::chrono::milliseconds(5));
  check(mid.has_value(), "正常 10 ms 区间中点插值应成功");
  const double yaw_mid = utils::eulers(*mid, 2, 1, 0)[0];
  check(std::abs(yaw_mid - 0.2) < 1e-3, "中点 slerp yaw 应等于 0.2 rad");

  const auto zoh = buf.interpolate(t1 + std::chrono::milliseconds(10));
  check(zoh.has_value(), "clamp 容差内应零阶保持");

  const auto expired = buf.interpolate(t1 + std::chrono::milliseconds(50));
  check(!expired.has_value(), "超出 clamp 容差的陈旧查询必须返回 nullopt");

  // 断流 2 s 后新样本到来：缺口中段不得被伪 slerp，贴近新端 <=20ms 才允许取新端
  const auto t_reconnect = t1 + std::chrono::seconds(2);
  const Eigen::Quaterniond q2(Eigen::AngleAxisd(1.2, Eigen::Vector3d::UnitZ()));
  buf.push(q2, t_reconnect);
  check(
    !buf.interpolate(t1 + std::chrono::seconds(1)).has_value(),
    "2 s 断流缺口中段禁止伪 slerp");
  const auto near_new = buf.interpolate(t_reconnect - std::chrono::milliseconds(5));
  check(near_new.has_value(), "贴近重连新端 <=20ms 应回落至新端");
  check(std::abs(utils::eulers(*near_new, 2, 1, 0)[0] - 1.2) < 1e-3, "贴近新端应返回新样本而非跨缺口插值");

  // clear() 后缓存必须为空
  buf.clear();
  check(buf.empty() && !buf.interpolate(t_reconnect).has_value(), "clear() 后必须清空历史样本");
}

void test_resolve_bridge_sample_time()
{
  const auto rx_steady = Clock::now();
  const auto rx_sys = std::chrono::system_clock::now();
  const int64_t rx_sys_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
    rx_sys.time_since_epoch()).count();

  // 正常同机传输延迟（2.5 ms）：必须精确回退 2.5 ms
  const int64_t normal_stamp = rx_sys_ns - 2500000LL;
  const auto resolved = tools::resolve_bridge_sample_time(rx_steady, rx_sys, normal_stamp);
  const auto delta_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
    rx_steady - resolved).count();
  check(delta_ns == 2500000LL, "正常同机传输延迟应精确回退 2.5 ms");

  // 零时间戳（未打标）：安全回退至 rx_steady
  check(
    tools::resolve_bridge_sample_time(rx_steady, rx_sys, 0) == rx_steady,
    "零时间戳应回退至接收时刻");

  // 未来时间戳（系统时钟回拨/超前）：安全回退至 rx_steady
  check(
    tools::resolve_bridge_sample_time(rx_steady, rx_sys, rx_sys_ns + 5000000LL) == rx_steady,
    "未来时间戳应回退至接收时刻");

  // 超出最大传输窗口（如 use_sim_time 仿真时间或严重卡顿）：安全回退至 rx_steady
  check(
    tools::resolve_bridge_sample_time(rx_steady, rx_sys, 10000000000LL) == rx_steady,
    "超出窗口（如 sim time）应回退至接收时刻");
}

void test_shooter_physical_chord_tolerance()
{
  app_config::ShooterConfig cfg;
  cfg.first_tolerance = 2.0;   // deg
  cfg.second_tolerance = 1.5;  // deg (~0.0262 rad)
  cfg.judge_distance = 2.0;
  cfg.auto_fire = true;
  shooter::Shooter shooter(cfg);

  // 5.0 m 远距小装甲（半宽 0.0675 m，安全系数 0.85 -> 0.0574 m，物理容差 ~0.66 deg < 1.5 deg）
  const shooter::TargetVariant far_small = make_static_target(5.0);
  io::GimbalState gs{};
  gs.yaw = 0.0f;
  gs.pitch = 0.0f;
  // 1.2 deg (0.0209 rad) 虽小于旧 1.5 deg，但在 5 m 处横向已偏 10.5 cm > 小装甲半宽 6.75 cm -> 必须拒火
  check(
    !shooter.checkfire(1.2 * M_PI / 180.0, 0.0, gs, far_small),
    "5 m 远距小装甲 1.2 deg 偏差超出物理弦宽，checkfire 必须拒火");
  // 0.45 deg (0.00785 rad) 在物理半宽以内 -> 必须放行
  check(
    shooter.checkfire(0.45 * M_PI / 180.0, 0.0, gs, far_small),
    "5 m 远距小装甲 0.45 deg 偏差在物理弦宽内，checkfire 必须放行");

  // 同 5.0 m 处大装甲（半宽 0.115 m -> 物理容差 ~1.12 deg）：0.95 deg 对大装甲应放行、对小装甲拒火
  predict::Target far_big_t = make_static_target(5.0);
  far_big_t.armor_type = armor_auto_aim::big;
  const shooter::TargetVariant far_big = far_big_t;
  check(
    shooter.checkfire(0.95 * M_PI / 180.0, 0.0, gs, far_big),
    "5 m 远距大装甲 0.95 deg 偏差在物理弦宽内，checkfire 应放行");
  check(
    !shooter.checkfire(0.95 * M_PI / 180.0, 0.0, gs, far_small),
    "5 m 远距小装甲 0.95 deg 偏差超出物理弦宽，checkfire 应拒火");

  // 透传 Planner 预测板斜角（cos_inc = 0.5 -> 60 deg 侧斜，物理容差收窄至 ~0.46 deg 保底）：0.55 deg 必须拒火
  check(
    !shooter.checkfire(0.55 * M_PI / 180.0, 0.0, gs, far_small, 5.0, 0.5),
    "斜入射板（cos_inc=0.5）在 5 m 处 0.55 deg 偏差应被物理弦宽收窄拦截");

  // 远距 8 m（超过 6.0 m 冻结距离）：0.40 deg 仍应放行，不因无限收窄死锁
  const shooter::TargetVariant very_far = make_static_target(8.0);
  check(
    shooter.checkfire(0.40 * M_PI / 180.0, 0.0, gs, very_far, 8.0, 1.0),
    "8 m 远距应在 6 m 处冻结等效角宽，0.40 deg 偏差放行");

  // YAML 紧容差上限（如 standard3 的 0.1 deg）：不得被 kMinAngleTol (0.46 deg) 抬高
  app_config::ShooterConfig tight_cfg = cfg;
  tight_cfg.first_tolerance = 0.1;
  tight_cfg.second_tolerance = 0.1;
  shooter::Shooter tight_shooter(tight_cfg);
  check(
    !tight_shooter.checkfire(0.2 * M_PI / 180.0, 0.0, gs, far_small, 5.0, 1.0),
    "YAML 紧容差上限 0.1 deg 必须严格生效，不得被下限抬高");

  // P1-1 fail-closed 边界：目标状态含 NaN / Inf / 零距离时必须拒火（严禁 NaN 穿透 std::min）
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  {
    predict::Target nan_t = make_static_target(4.0);
    auto & ekf = const_cast<motion_model::ExtendedKalmanFilter &>(nan_t.ekf());
    ekf.x[0] = nan;
    nan_t.predict(0.0);
    check(!shooter.checkfire(0.0, 0.0, gs, shooter::TargetVariant(nan_t)), "目标 NaN 位置必须 fail-closed 拒火");
  }
  {
    predict::Target inf_t = make_static_target(4.0);
    auto & ekf = const_cast<motion_model::ExtendedKalmanFilter &>(inf_t.ekf());
    ekf.x[0] = inf;
    inf_t.predict(0.0);
    check(!shooter.checkfire(0.0, 0.0, gs, shooter::TargetVariant(inf_t)), "目标 Inf 位置必须 fail-closed 拒火");
  }
  {
    predict::Target zero_t = make_static_target(4.0);
    auto & ekf = const_cast<motion_model::ExtendedKalmanFilter &>(zero_t.ekf());
    ekf.x[0] = 0.0;
    ekf.x[2] = 0.0;
    zero_t.predict(0.0);
    check(!shooter.checkfire(0.0, 0.0, gs, shooter::TargetVariant(zero_t)), "目标零距离必须 fail-closed 拒火");
  }
  check(!shooter.checkfire(0.0, 0.0, gs, far_small, nan, 1.0), "透传 NaN aim_plate_dist 必须 fail-closed");
  check(!shooter.checkfire(0.0, 0.0, gs, far_small, 5.0, nan), "透传 NaN aim_plate_cos_inc 必须 fail-closed");
}

void test_planner_spin_adaptive_plate_switch()
{
  app_config::PlannerConfig cfg;
  cfg.max_yaw_acc = cfg.max_pitch_acc = 20.0;
  cfg.Q_yaw = cfg.Q_pitch = {9e6, 0};
  cfg.R_yaw = cfg.R_pitch = {1};
  cfg.fire_thresh = 0.003;
  cfg.decision_speed = 7.0;
  cfg.plate_switch_margin = 0.03;
  cfg.plate_switch_hold_time = 0.15;
  cfg.max_fire_aim_jump = 0.04;
  plan::Planner planner(cfg);

  predict::Target t = make_static_target(4.0);
  t.dual_model_enabled = false;
  auto step_target = [&](double dt, double angle, double omega) {
    t.predict(t.predicted_at() + std::chrono::duration_cast<Clock::duration>(
      std::chrono::duration<double>(dt)));
    auto & ekf = const_cast<motion_model::ExtendedKalmanFilter &>(t.ekf());
    ekf.x << 4.0, 0, 0, 0, 0.10, 0, angle, omega, 0.24, 0, 0;
    t.predict(0.0);
    return planner.plan(t, 23.0);
  };

  // omega = +4.0 rad/s、4 m 处 fly_time ≈ 0.174 s（预测角推进约 +0.70 rad）：
  // 先给 angle = -0.50 rad -> 到达时刻约 +0.20 rad，正对板 0
  auto p0 = step_target(0.02, -0.50, 4.0);
  check(p0.control && p0.aim_plate_index == 0, "旋转目标初始应选中正对板 0");

  // 再给 angle = +0.60 rad -> 到达时刻板 0 转至约 +1.30 rad (> 74 deg 侧刃)，板 3 位于 -0.27 rad 正对：
  // 仅 0.02 s 后即应立即切向板 3，不再被静态 0.15 s 滞回卡死
  auto p1 = step_target(0.02, +0.60, 4.0);
  check(p1.control && p1.aim_plate_index == 3, "旋转目标旧板转入 >60 deg 侧刃时应立即切向更正对的新板");
  check(p1.aim_plate_dist > 3.0f && p1.aim_plate_cos_inc > 0.8f, "Plan 应输出到达时刻被选装甲板的有效距离与入射余弦");

  // P1-2 fail-closed：目标退化到零水平距离时 Planner 不得输出 control=true + NaN
  predict::Target zero_t = make_static_target(4.0);
  {
    auto & ekf = const_cast<motion_model::ExtendedKalmanFilter &>(zero_t.ekf());
    ekf.x << 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
    zero_t.predict(0.0);
    const auto zp = planner.plan(zero_t, 23.0);
    check(!zp.control && !zp.fire, "目标退化至零水平距离时 Planner 必须 fail-closed 返回 control=false");
  }

  // 显式时钟注入重载：沿 y 轴以 +2.0 m/s 移动的目标，now 向前推进 0.2 s 时 plan.yaw 必须显著增大
  {
    const auto t0 = std::chrono::steady_clock::now();
    solver::Armor_pose p;
    p.id = armor_auto_aim::three;
    p.type = armor_auto_aim::small;
    p.world_position = {4.0, 0.0, 0.1};
    const auto ypd = utils::xyz2ypd(p.world_position);
    p.world_spherical = {ypd[0], ypd[1], ypd[2]};
    p.world_orientation = {0.0, 0.0, 0.0};
    p.timestamp = 0.0;
    Eigen::VectorXd P0(11);
    P0 << 1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1;
    predict::Target moving(p, t0, 0.24, 4, P0);
    auto & ekf = const_cast<motion_model::ExtendedKalmanFilter &>(moving.ekf());
    ekf.x << 4.0, 0.0, 0.0, 2.0, 0.1, 0.0, 0.0, 0.0, 0.24, 0.0, 0.0;
    moving.predict(0.0);
    std::optional<plan::TargetVariant> opt_t = moving;
    planner.set_compensate_compute_time(false);
    const auto pa = planner.plan(opt_t, 23.0, t0);
    const auto pb = planner.plan(opt_t, 23.0, t0 + std::chrono::milliseconds(200));
    check(pa.control && pb.control, "显式时钟重载下移动目标应均可规划");
    check(pb.yaw > pa.yaw + 0.05f, "显式时钟推进 0.2 s 后 +y 移动目标 yaw 应明显前移");
  }
}

void test_trajectory_quadratic_drag_rk4(const std::string & yaml_path)
{
  // 独立 0.5 ms 时域 RK4 物理真值前向仿真器（完全独立于 trajectory.cpp 的 x 域实现）
  auto simulate_truth = [](double v0, double pitch_rad, double d, double k, double & out_y, double & out_t) {
    constexpr double g = 9.7833;
    constexpr double dt = 0.0005;
    double x = 0.0, y = 0.0, t = 0.0;
    double vx = v0 * std::cos(pitch_rad);
    double vy = v0 * std::sin(pitch_rad);
    auto step_deriv = [k](double vx_i, double vy_i, double & ax, double & ay) {
      const double spd = std::hypot(vx_i, vy_i);
      ax = -k * spd * vx_i;
      ay = -g - k * spd * vy_i;
    };
    while (x < d && t < 5.0 && vx > 1e-3) {
      const double x_prev = x, y_prev = y, t_prev = t;
      double ax1, ay1, ax2, ay2, ax3, ay3, ax4, ay4;
      step_deriv(vx, vy, ax1, ay1);
      const double vx2 = vx + 0.5 * dt * ax1, vy2 = vy + 0.5 * dt * ay1;
      step_deriv(vx2, vy2, ax2, ay2);
      const double vx3 = vx + 0.5 * dt * ax2, vy3 = vy + 0.5 * dt * ay2;
      step_deriv(vx3, vy3, ax3, ay3);
      const double vx4 = vx + dt * ax3, vy4 = vy + dt * ay3;
      step_deriv(vx4, vy4, ax4, ay4);

      x += (dt / 6.0) * (vx + 2.0 * vx2 + 2.0 * vx3 + vx4);
      y += (dt / 6.0) * (vy + 2.0 * vy2 + 2.0 * vy3 + vy4);
      vx += (dt / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4);
      vy += (dt / 6.0) * (ay1 + 2.0 * ay2 + 2.0 * ay3 + ay4);
      t += dt;

      if (x >= d) {
        const double alpha = (d - x_prev) / (x - x_prev);
        out_y = y_prev + alpha * (y - y_prev);
        out_t = t_prev + alpha * (t - t_prev);
        return true;
      }
    }
    return false;
  };

  // 1) k=0 与 3 参数构造完全等价
  const utils::Trajectory vac3(23.0, 5.0, 0.3);
  const utils::Trajectory vac4(23.0, 5.0, 0.3, 0.0);
  check(!vac3.unsolvable && !vac4.unsolvable, "真空弹道应可解");
  check(vac3.pitch == vac4.pitch && vac3.fly_time == vac4.fly_time, "k=0 应与原真空闭式解比特一致");

  // 2) 非法参数与有阻力超射程必须严格 fail-closed
  check(utils::Trajectory(23.0, 5.0, 0.0, -0.01).unsolvable, "负阻力系数必须 unsolvable");
  check(utils::Trajectory(23.0, 5.0, 0.0, std::numeric_limits<double>::quiet_NaN()).unsolvable, "NaN 阻力系数必须 unsolvable");
  check(utils::Trajectory(23.0, 5.0, 0.0, std::numeric_limits<double>::infinity()).unsolvable, "Inf 阻力系数必须 unsolvable");
  check(utils::Trajectory(12.0, 25.0, 0.0, 0.02).unsolvable, "超出真空射程必须 unsolvable");
  // 真空最大射程 v0^2/g ≈ 23.0 m（真空可解），但叠加 k=0.05 二次阻力后 18 m 不可达，验证 RK4 阻力分支 fail-closed
  check(!utils::Trajectory(15.0, 18.0, 0.0, 0.0).unsolvable, "对照组 15 m/s @ 18 m 真空应可解");
  check(utils::Trajectory(15.0, 18.0, 0.0, 0.05).unsolvable, "真空可解但有阻力超射程必须在 RK4 分支 fail-closed");

  // 3) 17 mm (k=0.01903) 与陡仰角 (>55 deg) / 大俯射 / 42 mm 多工况精度验证：高度 < 0.5 mm，飞时 < 0.2 ms
  struct Case { double v0; double d; double h; double k; };
  const Case cases[] = {
    {23.0, 3.0,  0.0, 0.01903},
    {23.0, 5.0,  0.0, 0.01903},
    {23.0, 7.0,  0.0, 0.01903},
    {23.0, 5.0,  1.5, 0.01903},
    {23.0, 7.0,  2.0, 0.01903},
    {23.0, 3.0,  4.8, 0.01903},  // 陡仰角 (~60 deg) 验证虚拟高度映射 cos^2 缩放与低弧锁定
    {23.0, 5.0, -1.2, 0.01903},
    {15.0, 7.0,  1.5, 0.00556},
  };
  for (const auto & c : cases) {
    const utils::Trajectory tr(c.v0, c.d, c.h, c.k);
    const utils::Trajectory vac(c.v0, c.d, c.h, 0.0);
    check(!tr.unsolvable && std::isfinite(tr.pitch) && std::isfinite(tr.fly_time), "合法阻力工况必须可解");
    check(tr.pitch > vac.pitch, "有阻力时所需抬枪仰角必须高于真空解");
    check(tr.fly_time > vac.fly_time, "有阻力时飞行时间必须长于真空解");

    double y_truth = 0.0, t_truth = 0.0;
    check(simulate_truth(c.v0, tr.pitch, c.d, c.k, y_truth, t_truth), "独立真值 RK4 仿真应到达目标水平距离");
    check(std::abs(y_truth - c.h) < 5e-4, "二次阻力弹道落点高度误差必须 < 0.5 mm");
    check(std::abs(t_truth - tr.fly_time) < 2e-4, "二次阻力弹道飞行时间误差必须 < 0.2 ms");
  }

  // 4) Planner 透传 air_drag_k 验证：远距 6 m 横移靶下，开启阻力抬枪更多且提前量更大
  auto cfg_vac = app_config::AppConfig::load(yaml_path);
  cfg_vac.planner.air_drag_k = 0.0;
  cfg_vac.planner.low_speed_delay_time = 0.0;
  cfg_vac.planner.high_speed_delay_time = 0.0;
  cfg_vac.planner.shoot_delay = 0.0;
  auto cfg_drag = cfg_vac;
  cfg_drag.planner.air_drag_k = 0.01903;

  plan::Planner p_vac(cfg_vac.planner);
  plan::Planner p_drag(cfg_drag.planner);
  p_vac.set_compensate_compute_time(false);
  p_drag.set_compensate_compute_time(false);

  const auto t0 = std::chrono::steady_clock::now();
  solver::Armor_pose ap;
  ap.id = armor_auto_aim::three;
  ap.type = armor_auto_aim::small;
  ap.world_position = {6.0 - 0.24, 0.0, 0.2};
  const auto ypd = utils::xyz2ypd(ap.world_position);
  ap.world_spherical.yaw = ypd[0];
  ap.world_spherical.pitch = ypd[1];
  ap.world_spherical.distance = ypd[2];
  ap.world_orientation.yaw = 0.0;
  ap.timestamp = 0.0;
  Eigen::VectorXd P0(11);
  P0 << 1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1;
  predict::Target moving(ap, t0, 0.24, 4, P0);
  auto & ekf = const_cast<motion_model::ExtendedKalmanFilter &>(moving.ekf());
  ekf.x << 6.0, 0.0, 0.0, 2.0, 0.2, 0.0, 0.0, 0.0, 0.24, 0.0, 0.0;
  moving.predict(0.0);

  const auto out_vac = p_vac.plan(moving, 23.0);
  const auto out_drag = p_drag.plan(moving, 23.0);
  check(out_vac.control && out_drag.control, "真空与阻力 Planner 均应成功规划");
  // Planner 坐标系中 pitch = -bullet_traj.pitch - pitch_offset（抬头更负）
  check(out_drag.target_pitch < out_vac.target_pitch - 0.002f, "6 m 开启二次阻力时 Planner 应抬高俯仰角");
  check(out_drag.target_yaw > out_vac.target_yaw + 0.002f, "6 m 横移目标开启二次阻力因飞时更长应加大横向提前量");
}

void test_shoot_delay_decoupled_and_dual_time_fire(const std::string & yaml_path)
{
  auto cfg_zero = app_config::AppConfig::load(yaml_path);
  cfg_zero.planner.air_drag_k = 0.0;
  cfg_zero.planner.low_speed_delay_time = 0.0;
  cfg_zero.planner.high_speed_delay_time = 0.0;
  cfg_zero.planner.shoot_delay = 0.0;
  auto cfg_delay = cfg_zero;
  cfg_delay.planner.shoot_delay = 0.06;  // 60 ms 实车拨弹延迟

  plan::Planner p_zero(cfg_zero.planner);
  plan::Planner p_delay(cfg_delay.planner);
  p_zero.set_compensate_compute_time(false);
  p_delay.set_compensate_compute_time(false);

  const auto t0 = std::chrono::steady_clock::now();
  solver::Armor_pose ap;
  ap.id = armor_auto_aim::three;
  ap.type = armor_auto_aim::small;
  ap.world_position = {4.0 - 0.24, 0.0, 0.1};
  const auto ypd = utils::xyz2ypd(ap.world_position);
  ap.world_spherical.yaw = ypd[0];
  ap.world_spherical.pitch = ypd[1];
  ap.world_spherical.distance = ypd[2];
  ap.world_orientation.yaw = 0.0;
  ap.timestamp = 0.0;
  Eigen::VectorXd P0(11);
  P0 << 1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1;

  // 1) 解耦验证：移动目标下 shoot_delay=0 与 shoot_delay=60ms 的云台跟踪角必须完全一致（不得混入 lead_time）
  predict::Target moving(ap, t0, 0.24, 4, P0);
  auto & ekf_m = const_cast<motion_model::ExtendedKalmanFilter &>(moving.ekf());
  ekf_m.x << 4.0, 0.0, 0.0, 2.0, 0.1, 0.0, 0.0, 0.0, 0.24, 0.0, 0.0;
  moving.predict(0.0);

  const auto out_zero = p_zero.plan(std::optional<plan::TargetVariant>(moving), 23.0, t0);
  const auto out_delay = p_delay.plan(std::optional<plan::TargetVariant>(moving), 23.0, t0);
  check(out_zero.control && out_delay.control, "解耦测试下两个 Planner 均应成功规划");
  check(
    std::abs(out_zero.target_yaw - out_delay.target_yaw) < 1e-6f &&
      std::abs(out_zero.target_pitch - out_delay.target_pitch) < 1e-6f,
    "shoot_delay 必须与云台瞄准角 lead_time 彻底解耦，不得使目标角双重提前");

  // 2) 出膛时刻可见性护栏（解除 settling 干扰并设阳性对照 p_zero.fire == true）：
  //    单板模式下当前板在 t_arrival 处于 +1.05 rad (cos ≈ 0.50 >= 0.35)，
  //    但 +60 ms 后旋转 0.48 rad 至 cos ≈ 0.04 < 0.35 -> p_zero 放行而 p_delay 必须拦截！
  auto cfg_no_hold_zero = cfg_zero;
  cfg_no_hold_zero.planner.plate_switch_hold_time = 0.0;
  cfg_no_hold_zero.planner.fire_thresh = 0.05;  // 排除 MPC 轨迹误差干扰，纯检验 exit_plate_visible 门控
  auto cfg_no_hold_delay = cfg_no_hold_zero;
  cfg_no_hold_delay.planner.shoot_delay = 0.06;
  plan::Planner p_zero_nh(cfg_no_hold_zero.planner);
  plan::Planner p_delay_nh(cfg_no_hold_delay.planner);
  p_zero_nh.set_compensate_compute_time(false);
  p_delay_nh.set_compensate_compute_time(false);

  predict::Target leaving(ap, t0, 0.24, 4, P0);
  leaving.dual_model_enabled = false;
  leaving.single_plate_mode = true;
  leaving.last_id = 0;
  auto & ekf_l = const_cast<motion_model::ExtendedKalmanFilter &>(leaving.ekf());
  const double omega = 8.0;
  const double fly_approx = 3.85 / 23.0;
  ekf_l.x << 4.0, 0.0, 0.0, 0.0, 0.1, 0.0, 1.05 - omega * fly_approx, omega, 0.24, 0.0, 0.0;
  leaving.predict(0.0);
  const auto zero_plan = p_zero_nh.plan(leaving, 23.0);
  const auto delay_plan = p_delay_nh.plan(leaving, 23.0);
  check(zero_plan.control && delay_plan.control, "转出侧刃目标仍可跟踪");
  check(zero_plan.fire, "阳性对照：shoot_delay=0 且已解除 settling 时当前板正对 (cos≈0.50) 应允许开火");
  check(!delay_plan.fire, "60 ms 拨弹延迟后板已转出可见面（cos<0.35），必须提前禁火拦截废弹");

  // 3) OutpostTarget 路径同样验证阳性对照 + 140 ms 延迟转出侧刃拦截
  solver::Armor_pose op;
  op.id = armor_auto_aim::outpost;
  op.type = armor_auto_aim::small;
  op.world_position = {4.0 - 0.2765, 0.0, 0.5};
  const auto ypd_op = utils::xyz2ypd(op.world_position);
  op.world_spherical.yaw = ypd_op[0];
  op.world_spherical.pitch = ypd_op[1];
  op.world_spherical.distance = ypd_op[2];
  op.world_orientation.yaw = 0.0;
  Eigen::VectorXd p0_op(11);
  p0_op << 0.01, 1.0, 0.01, 1.0, 0.01, 1.0, 0.05, 1.0, 0.01, 0.01, 0.01;
  predict::OutpostTarget outpost_leaving(op, t0, 0.2765, p0_op);
  auto & ekf_op = const_cast<motion_model::ExtendedKalmanFilter &>(outpost_leaving.ekf());
  // 3 块前哨板间隔 120°：使到达时刻板 0 处于 +0.96 rad (+55°, 最近板被 aim 选中，cos≈0.57 >= 0.35；
  // 板 2 在 -65° 更远)，但 +0.14 s (2.51 rad/s * 0.14 s ≈ +20°) 后板 0 转至 +75° (cos≈0.26 < 0.35)！
  const double op_fly = 3.85 / 23.0;
  ekf_op.x << 4.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.96 - 2.51 * op_fly, 2.51, 0.2765, 0.0, 0.0;
  auto cfg_op_delay = cfg_no_hold_zero;
  cfg_op_delay.planner.shoot_delay = 0.14;
  plan::Planner p_op_delay(cfg_op_delay.planner);
  p_op_delay.set_compensate_compute_time(false);
  const auto op_zero_plan = p_zero_nh.plan(outpost_leaving, 23.0);
  const auto op_delay_plan = p_op_delay.plan(outpost_leaving, 23.0);
  check(op_zero_plan.control && op_delay_plan.control, "前哨站转出侧刃仍应可跟踪");
  check(op_zero_plan.aim_plate_index == 0, "到达时刻板 0 (+55°) 应为最近被选板");
  check(op_zero_plan.fire, "前哨站阳性对照：shoot_delay=0 时板 0 仍正对 (cos≈0.57) 应允许开火");
  check(!op_delay_plan.fire, "前哨站 140 ms 延迟后板 0 转出可见面（cos<0.35）应提前禁火");
}

void test_shooter_pitch_tilt_projection()
{
  app_config::ShooterConfig cfg;
  cfg.first_tolerance = 3.0;
  cfg.second_tolerance = 3.0;
  cfg.judge_distance = 2.0;
  cfg.auto_fire = true;
  shooter::Shooter shooter(cfg);

  // 3.0 m 处小装甲（half_h = 0.0625 * 0.85 = 0.053125 m）：
  // 有效俯仰投影因子 = cos(armor_tilt_up - gs.pitch)（gs.pitch 向下为正）：
  // - 平射 (gs.pitch = 0): cos(±15°) = 0.966 -> pitch_phys ≈ 0.0171 rad (0.98 deg)
  // - 低头 30° 俯射 (gs.pitch = +0.52 rad，高打低):
  //     普通车 (+15° 朝天) -> cos(15° - 30°) = cos(-15°) = 0.966 (正对，0.85 deg 放行)
  //     前哨站 (-15° 朝地) -> cos(-15° - 30°) = cos(-45°) = 0.707 (变窄，0.85 deg 拒火)
  // - 抬头 30° 仰射 (gs.pitch = -0.52 rad，低打高):
  //     普通车 (+15° 朝天) -> cos(15° + 30°) = cos(45°) = 0.707 (变窄，0.85 deg 拒火)
  //     前哨站 (-15° 朝地) -> cos(-15° + 30°) = cos(15°) = 0.966 (正对，0.85 deg 放行)
  const shooter::TargetVariant car = make_static_target(3.0);
  predict::Target outpost_like = make_static_target(3.0);
  outpost_like.name = armor_auto_aim::ArmorName::outpost;
  const shooter::TargetVariant outpost_var = outpost_like;

  io::GimbalState gs_flat{};
  io::GimbalState gs_down{}; gs_down.pitch = 0.52f;   // 低头 30° 俯射
  io::GimbalState gs_up{};   gs_up.pitch = -0.52f;    // 抬头 30° 仰射

  const double pitch_err = 0.85 * M_PI / 180.0;
  check(shooter.checkfire(0.0, pitch_err, gs_flat, car, 3.0, 1.0), "平射普通车 0.85 deg 应放行");
  check(shooter.checkfire(0.0, gs_down.pitch + pitch_err, gs_down, car, 3.0, 1.0),
        "低头 30° 俯射朝上 +15° 普通车更正对，0.85 deg 应放行");
  check(!shooter.checkfire(0.0, gs_down.pitch + pitch_err, gs_down, outpost_var, 3.0, 1.0),
        "低头 30° 俯射朝下 -15° 前哨站有效投影收窄，0.85 deg 应拒火");
  check(!shooter.checkfire(0.0, gs_up.pitch + pitch_err, gs_up, car, 3.0, 1.0),
        "抬头 30° 仰射朝上 +15° 普通车有效投影收窄，0.85 deg 应拒火");
  check(shooter.checkfire(0.0, gs_up.pitch + pitch_err, gs_up, outpost_var, 3.0, 1.0),
        "抬头 30° 仰射朝下 -15° 前哨站更正对，0.85 deg 应放行");
}

void test_planner_high_spin_center_degraded()
{
  app_config::PlannerConfig cfg;
  cfg.max_yaw_acc = 10.0;
  cfg.max_pitch_acc = 20.0;
  cfg.Q_yaw = cfg.Q_pitch = {9e6, 0};
  cfg.R_yaw = cfg.R_pitch = {1};
  cfg.fire_thresh = 0.003;
  cfg.decision_speed = 7.0;
  cfg.plate_switch_margin = 0.03;
  cfg.plate_switch_hold_time = 0.0;  // 消除 settling 干扰，直接验证几何与门控
  cfg.max_fire_aim_jump = 0.04;
  cfg.shoot_delay = 0.02;            // 20 ms 拨弹延迟
  plan::Planner planner(cfg);
  planner.set_compensate_compute_time(false);

  // d = 2.5 m, r = 0.24 m, N = 4, max_yaw_acc = 10.0:
  // stroke ≈ 0.146 rad -> omega_crit = (pi/4)*sqrt(10/0.146) ≈ 6.50 rad/s
  // 进入 CenterDegraded 门限 (1.68x) ≈ 10.92 rad/s；退出门限 (1.45x) ≈ 9.42 rad/s。
  predict::Target t = make_static_target(2.5);
  t.dual_model_enabled = false;
  auto eval_state = [&](double dt, double angle, double omega, double vy = 0.0, double h_diff = 0.0,
                        const Eigen::Vector3d & self_vel = Eigen::Vector3d::Zero()) {
    t.predict(t.predicted_at() + std::chrono::duration_cast<Clock::duration>(
      std::chrono::duration<double>(dt)));
    auto & ekf = const_cast<motion_model::ExtendedKalmanFilter &>(t.ekf());
    ekf.x << 2.5, 0.0, 0.0, vy, 0.15, 0.0, angle, omega, 0.24, 0.0, h_diff;
    t.predict(0.0);
    return planner.plan(t, 23.0, self_vel);
  };

  // 1) 中低速 omega = 4.0 rad/s (< 10.92)：应处于 NormalPlate 追板模式，板偏角会引起明显非零 yaw
  //    t_fly ≈ (2.5 - 0.24) / 23 ≈ 0.098 s -> 设初始 angle 使到达时刻 angle ≈ +0.40 rad (plate y < 0 -> yaw < -0.03 rad)
  const auto p_chase = eval_state(0.02, 0.40 - 4.0 * 0.098, 4.0);
  check(p_chase.control && std::abs(p_chase.target_yaw) > 0.03f,
        "未超临界转速应保持 NormalPlate 追板，target_yaw 跟随侧偏装甲板");

  // 2) 超临界 omega = 12.0 rad/s (> 10.92)：自动切入 CenterDegraded，target_yaw 稳锁中心射线 (≈0)
  //    先热切 1 帧让 last_command_yaw_ 对齐中心射线（跳过首帧 command_jump 保护），再验稳态点射。
  const double total_t = 0.0983 + cfg.shoot_delay;
  const auto p_enter = eval_state(0.02, -12.0 * total_t, 12.0);
  check(p_enter.control && std::abs(p_enter.target_yaw) < 0.005f,
        "超临界转速应切入 CenterDegraded，稳锁中心前缘射线");
  const auto p_on_ray = eval_state(0.02, -12.0 * total_t, 12.0);
  check(p_on_ray.control && std::abs(p_on_ray.target_yaw) < 0.005f,
        "CenterDegraded 稳态应持续锁住中心前缘射线");
  check(p_on_ray.fire,
        "CenterDegraded 下当 t_arrival + shoot_delay 有正面板正扫过中心射线时应允许点射");

  //    令 t_arrival + shoot_delay 时四块板分别位于 ±45° / ±135° (横向偏离中心射线 ~0.17 m >> 有效半宽)
  const auto p_off_ray = eval_state(0.02, M_PI / 4.0 - 12.0 * total_t, 12.0);
  check(p_off_ray.control && std::abs(p_off_ray.target_yaw) < 0.005f,
        "CenterDegraded 空窗期仍应稳锁中心前缘");
  check(!p_off_ray.fire,
        "CenterDegraded 下当 t_arrival + shoot_delay 无板扫过中心射线时必须禁火");

  // 3) 施密特滞回验证：降速至 omega = 10.0 rad/s (介于 9.42 与 10.92 之间) 应继续维持 CenterDegraded
  const auto p_hyst = eval_state(0.02, 0.40 - 10.0 * 0.098, 10.0);
  check(p_hyst.control && std::abs(p_hyst.target_yaw) < 0.005f,
        "转速处于施密特滞回区间时应维持 CenterDegraded 不闪烁");

  //    继续降速至 omega = 6.0 rad/s (< 9.42) 应平滑退回 NormalPlate 追板
  const auto p_exit = eval_state(0.02, 0.40 - 6.0 * 0.098, 6.0);
  check(p_exit.control && std::abs(p_exit.target_yaw) > 0.03f,
        "转速回落到退出门限以下时应平滑退出 CenterDegraded 恢复追板");

  // 4) 高低板异高 (h_diff = -0.10 m) 锁同高度板对：
  //    从板 0 正对进入 CenterDegraded (锁定 pair 0 = {0, 2})，首帧切入后第 2 帧起稳态点射
  (void)eval_state(0.02, -12.0 * total_t, 12.0, 0.0, -0.10);
  const auto p_pair0_in = eval_state(0.02, -12.0 * total_t, 12.0, 0.0, -0.10);
  check(p_pair0_in.control && p_pair0_in.fire,
        "高低板异高车 CenterDegraded 锁定 pair 0 时板 0 过线应放行点射");
  //    转过 90° 让板 3 (pair 1, 高度低 10 cm) 正过中心射线：应禁火且 pitch 保持不变
  const auto p_pair1_pass = eval_state(0.02, M_PI / 2.0 - 12.0 * total_t, 12.0, 0.0, -0.10);
  check(p_pair1_pass.control && !p_pair1_pass.fire,
        "高低板异高车 CenterDegraded 锁定 pair 0 时非同高度板过线必须禁火");
  check(std::abs(p_pair1_pass.target_pitch - p_pair0_in.target_pitch) < 1e-4f,
        "高低板异高车 CenterDegraded 锁定同高度板对时 pitch 必须保持静稳不上下跳变");

  // 5) CenterDegraded 下保留完整平动 + 自车速度前馈解耦
  const auto p_move = eval_state(0.02, -12.0 * total_t, 12.0, 2.0, 0.0, Eigen::Vector3d::Zero());
  const auto p_self_match = eval_state(0.02, -12.0 * total_t, 12.0, 2.0, 0.0, Eigen::Vector3d(0.0, 2.0, 0.0));
  check(p_move.control && p_move.target_yaw > 0.05f,
        "CenterDegraded 下目标 +y 平动时中心前缘应正确前移补偿");
  check(p_self_match.control && std::abs(p_self_match.target_yaw) < 0.005f,
        "CenterDegraded 下自车等速同向跟跑时相对侧移归零，target_yaw 应回到 0");
}

void test_checkfire_same_clock_with_nonzero_delay(const std::string & config_path)
{
  auto app_cfg = app_config::AppConfig::load(config_path);
  for (const double delay_s : {0.05, 0.10}) {
    app_cfg.planner.low_speed_delay_time = delay_s;
    app_cfg.planner.high_speed_delay_time = delay_s;
    app_cfg.planner.shoot_delay = 0.0;
    app_cfg.planner.yaw_offset = 0.0;
    app_cfg.planner.pitch_offset = 0.0;
    app_cfg.planner.plate_switch_hold_time = 0.0;

    plan::Planner planner(app_cfg.planner);
    planner.set_compensate_compute_time(false);
    shooter::Shooter shooter(app_cfg.shooter);

    // 3 m 处以 v_y = 2.0 m/s 横移（ω_los ≈ 0.67 rad/s）：
    // 云台以 delay_s 物理滞后完美跟随 → 时刻 t_now 的云台实测角精确等于 t_now 的瞄准角。
    const auto t0 = Clock::now();
    solver::Armor_pose p;
    p.id = armor_auto_aim::three;
    p.type = armor_auto_aim::small;
    p.world_position = {3.0, 0.0, 0.05};
    const auto ypd = utils::xyz2ypd(p.world_position);
    p.world_spherical.yaw = ypd[0];
    p.world_spherical.pitch = ypd[1];
    p.world_spherical.distance = ypd[2];
    p.world_orientation.yaw = 0.0;  // ITL 约定：x=+3 处 yaw=0 正对相机
    p.world_orientation.pitch = 15.0 * M_PI / 180.0;
    p.world_orientation.roll = 0.0;
    Eigen::VectorXd P0 = Eigen::VectorXd::Ones(11) * 1e-3;
    predict::Target target(p, t0, 0.24, 4, P0);
    target.dual_model_enabled = false;
    // 注入稳态横向速度 v_y = 2.0 m/s
    const_cast<motion_model::ExtendedKalmanFilter &>(target.ekf()).x[3] = 2.0;
    target.predict(0.0);

    // 同步算 t_now 的理想枪口角（与延迟 0 s 下的零误差跟踪角一致）
    auto zero_cfg = app_cfg.planner;
    zero_cfg.low_speed_delay_time = 0.0;
    zero_cfg.high_speed_delay_time = 0.0;
    plan::Planner zero_planner(zero_cfg);
    zero_planner.set_compensate_compute_time(false);
    const auto ideal_now = zero_planner.plan(
      std::optional<plan::TargetVariant>(target), 22.0, t0);
    check(ideal_now.control, "零延迟基准规划应成功");

    // 跑 2 帧消除首帧 command_jump
    const auto t1 = t0 + std::chrono::milliseconds(10);
    (void)planner.plan(std::optional<plan::TargetVariant>(target), 22.0, t0);
    const auto delayed_plan = planner.plan(std::optional<plan::TargetVariant>(target), 22.0, t1);
    const auto ideal_t1 = zero_planner.plan(std::optional<plan::TargetVariant>(target), 22.0, t1);
    check(delayed_plan.control && delayed_plan.fire, "非零 delay_time 下 MPC 轨迹应允许开火");

    io::GimbalState gs{};
    gs.yaw = ideal_t1.yaw;
    gs.pitch = ideal_t1.pitch;
    gs.bullet_speed = 22.0f;

    // 验证旧错位写法（拿未来 plan.yaw 比当前 gs.yaw）在新物理弦宽下确实会被误拒
    check(
      !shooter.checkfire(
        delayed_plan.yaw, delayed_plan.pitch, gs, plan::TargetVariant(target),
        delayed_plan.aim_plate_dist, delayed_plan.aim_plate_cos_inc),
      "旧错位口径 plan.yaw(t+delay) vs gs.yaw(t) 在 3m 2m/s 下应触发误拒");

    // 验证修复后的同时钟域 check_yaw / check_pitch 正常放行
    check(
      shooter.checkfire(
        delayed_plan.check_yaw, delayed_plan.check_pitch, gs, plan::TargetVariant(target),
        delayed_plan.aim_plate_dist, delayed_plan.aim_plate_cos_inc),
      "同时钟域 plan.check_yaw(t) vs gs.yaw(t) 在完美跟踪下必须放行");

    // 验证云台真落后 2.0° 时安全门依然有效拦截
    io::GimbalState lagging_gs = gs;
    lagging_gs.yaw = static_cast<float>(gs.yaw - 2.0 * M_PI / 180.0);
    check(
      !shooter.checkfire(
        delayed_plan.check_yaw, delayed_plan.check_pitch, lagging_gs, plan::TargetVariant(target),
        delayed_plan.aim_plate_dist, delayed_plan.aim_plate_cos_inc),
      "云台实际偏离 2.0 deg 时 checkfire 仍必须安全拦截");
  }

  // 2) 直接调用 plan(Target, bullet_speed) 无延迟重载时 check_yaw/pitch 严格等于 yaw/pitch
  {
    auto direct_cfg = app_cfg.planner;
    direct_cfg.low_speed_delay_time = 0.08;
    plan::Planner p_direct(direct_cfg);
    p_direct.set_compensate_compute_time(false);
    const auto t_static = make_static_target(3.0);
    const auto res = p_direct.plan(t_static, 22.0);
    check(res.control && res.check_yaw == res.yaw && res.check_pitch == res.pitch,
          "直接调用 plan(Target, v) 时 check_yaw/pitch 必须等于 yaw/pitch");
  }

  // 3) 跨 ±π 插值 + 超 horizon (lead_time=0.60s > 0.50s) 一阶外推回退 + OutpostTarget 非零延迟
  {
    const auto t0 = Clock::now();
    // 目标在 -x 方向（方位角 ±π 附近）以 v_y = 2.0 m/s 穿越 ±π 缝隙
    solver::Armor_pose p_pi;
    p_pi.id = armor_auto_aim::three;
    p_pi.type = armor_auto_aim::small;
    p_pi.world_position = {-3.0, 0.02, 0.05};
    const auto ypd = utils::xyz2ypd(p_pi.world_position);
    p_pi.world_spherical.yaw = ypd[0];
    p_pi.world_spherical.pitch = ypd[1];
    p_pi.world_spherical.distance = ypd[2];
    p_pi.world_orientation.yaw = M_PI;  // x=-3 处 yaw=±π 正对相机
    p_pi.world_orientation.pitch = 15.0 * M_PI / 180.0;
    Eigen::VectorXd P0 = Eigen::VectorXd::Ones(11) * 1e-3;
    predict::Target t_pi(p_pi, t0, 0.24, 4, P0);
    t_pi.dual_model_enabled = false;
    const_cast<motion_model::ExtendedKalmanFilter &>(t_pi.ekf()).x[3] = -2.0;
    t_pi.predict(0.0);

    auto pi_cfg = app_cfg.planner;
    pi_cfg.yaw_offset = 0.0;
    pi_cfg.pitch_offset = 0.0;
    pi_cfg.plate_switch_hold_time = 0.0;
    for (const double d_s : {0.08, 0.60}) {
      pi_cfg.low_speed_delay_time = d_s;
      pi_cfg.high_speed_delay_time = d_s;
      plan::Planner pl(pi_cfg);
      pl.set_compensate_compute_time(false);
      auto z_cfg = pi_cfg;
      z_cfg.low_speed_delay_time = 0.0;
      z_cfg.high_speed_delay_time = 0.0;
      plan::Planner z_pl(z_cfg);
      z_pl.set_compensate_compute_time(false);

      const auto res = pl.plan(std::optional<plan::TargetVariant>(t_pi), 22.0, t0);
      const auto z_res = z_pl.plan(std::optional<plan::TargetVariant>(t_pi), 22.0, t0);
      check(res.control && z_res.control, "跨 ±π 场景与超 horizon 延迟均应规划成功");
      const double diff = std::abs(utils::limit_rad(res.check_yaw - z_res.yaw));
      const double raw_diff = std::abs(utils::limit_rad(res.yaw - z_res.yaw));
      const double tol = (d_s <= 0.50) ? 0.01 : 0.06;  // 超 horizon 一阶反推含 atan2 曲率二阶项 (~0.04 rad)
      check(diff < tol && diff < raw_diff * 0.25,
            "跨 ±π 插值及超 horizon 回退的 check_yaw 必须与 t_now 理想角对齐");
    }

    // OutpostTarget 非零延迟同样应正确回溯 check_yaw
    auto op = make_static_outpost(4.0);
    pi_cfg.low_speed_delay_time = 0.08;
    pi_cfg.high_speed_delay_time = 0.08;
    plan::Planner op_pl(pi_cfg);
    op_pl.set_compensate_compute_time(false);
    const auto op_res = op_pl.plan(std::optional<plan::TargetVariant>(op), 22.0, t0);
    check(op_res.control && std::isfinite(op_res.check_yaw) && std::isfinite(op_res.check_pitch),
          "OutpostTarget 非零延迟下 check_yaw/check_pitch 必须有限且有效");
  }
}

void test_bullet_speed_range_and_change_triggered_lpf(const std::string & config_path)
{
  auto app_cfg = app_config::AppConfig::load(config_path);
  const auto target = make_static_target(3.0);

  // 1) 英雄 42mm 分兵种区间 [8, 18] default=15.5 + 变化触发一阶低通
  auto hero_cfg = app_cfg.planner;
  hero_cfg.bullet_speed_min = 8.0;
  hero_cfg.bullet_speed_max = 18.0;
  hero_cfg.bullet_speed_default = 15.5;
  hero_cfg.bullet_speed_lpf_alpha = 0.3;
  plan::Planner hero_planner(hero_cfg);

  (void)hero_planner.plan(target, 0.0);
  check(
    std::abs(hero_planner.last_effective_bullet_speed() - 15.5) < 1e-6,
    "英雄初始弹速为 0 时必须回退 15.5 m/s 而非 22 m/s");
  (void)hero_planner.plan(target, 15.2);
  check(
    std::abs(hero_planner.last_effective_bullet_speed() - 15.2) < 1e-6,
    "首帧有效弹速应立即采纳无冷启动滞后");
  // 连续重复相同弹速不应重复拉动滤波
  for (int i = 0; i < 5; ++i) (void)hero_planner.plan(target, 15.2);
  check(
    std::abs(hero_planner.last_effective_bullet_speed() - 15.2) < 1e-6,
    "相同弹速重发不应改变滤波值");
  // 下一发变化到 16.0：15.2 + 0.3*(16.0 - 15.2) = 15.44
  (void)hero_planner.plan(target, 16.0);
  check(
    std::abs(hero_planner.last_effective_bullet_speed() - 15.44) < 1e-6,
    "新弹速到来时变化触发一阶低通应等于 15.44 m/s");
  // 偶发 0.0 / NaN 保持上一有效滤波值而非阶跃回默认
  (void)hero_planner.plan(target, 0.0);
  (void)hero_planner.plan(target, std::numeric_limits<double>::quiet_NaN());
  check(
    std::abs(hero_planner.last_effective_bullet_speed() - 15.44) < 1e-6,
    "稳态偶发非法弹速应保持上一有效滤波值");

  // 2) 17mm 默认上限放宽至 28.0 m/s，25.5 m/s 不再被错误截断回 22 m/s
  plan::Planner inf_planner(app_cfg.planner);
  (void)inf_planner.plan(target, 25.5);
  check(
    std::abs(inf_planner.last_effective_bullet_speed() - 25.5) < 1e-6,
    "17mm 摩擦轮 25.5 m/s 应被正常采纳而非阶跃截断到 22 m/s");
}

void test_base_singular_P_nees_and_utils_ekf_prefit()
{
  // 1) 基地目标 P0(9,9)=P0(10,10)=0 奇异协方差更新不得产生 NaN/Inf NEES，且 nis_fail 正常清零
  const auto t0 = Clock::now();
  solver::Armor_pose p;
  p.id = armor_auto_aim::base;
  p.type = armor_auto_aim::big;
  p.world_position = {4.0, 0.0, 0.2};
  const auto ypd = utils::xyz2ypd(p.world_position);
  p.world_spherical.yaw = ypd[0];
  p.world_spherical.pitch = ypd[1];
  p.world_spherical.distance = ypd[2];
  p.world_orientation.yaw = M_PI;
  p.world_orientation.pitch = 15.0 * M_PI / 180.0;
  Eigen::VectorXd P0_base(11);
  P0_base << 1, 64, 1, 64, 1, 64, 0.4, 100, 1e-4, 0, 0;
  predict::Target base_t(p, t0, 0.3205, 3, P0_base);
  base_t.predict(t0 + std::chrono::milliseconds(10));
  base_t.update(p);
  const auto & data = base_t.ekf().data;
  check(std::isfinite(data.at("nees")), "基地奇异 P0 更新后 NEES 必须有限（无 NaN/Inf）");
  check(std::isfinite(data.at("nis")), "基地奇异 P0 更新后 NIS 必须有限");
  check(data.at("nis_fail") == 0.0, "正常观测下 nis_fail 必须清零为 0");

  // 2) utils::ExtendedKalmanFilter 同步 pre-fit + 95% χ²(4)=9.488（不再误用 0.711 下尾）
  Eigen::VectorXd x0 = Eigen::VectorXd::Zero(4);
  Eigen::MatrixXd P0 = Eigen::MatrixXd::Identity(4, 4) * 1.0;
  utils::ExtendedKalmanFilter uekf(x0, P0);
  Eigen::MatrixXd H = Eigen::MatrixXd::Identity(4, 4);
  Eigen::MatrixXd R = Eigen::MatrixXd::Identity(4, 4) * 1.0;
  // pre-fit innovation=[1,1,0,0], S=2*I -> NIS = (1+1)/2 = 1.0 (旧 0.711 会误判失败，新 9.488 应通过)
  Eigen::VectorXd z(4);
  z << 1.0, 1.0, 0.0, 0.0;
  uekf.update(z, H, R);
  check(std::abs(uekf.data.at("nis") - 1.0) < 1e-6, "utils EKF pre-fit NIS 应精确等于 1.0");
  check(uekf.data.at("nis_fail") == 0.0, "NIS=1.0 < χ²_0.95(4)=9.488 不应误报 nis_fail");
  check(std::isfinite(uekf.data.at("nees")), "utils EKF NEES 必须有限");
}

void test_ypda_association_outlier_gate()
{
  const auto t0 = Clock::now();
  solver::Armor_pose p;
  p.id = armor_auto_aim::three;
  p.type = armor_auto_aim::small;
  p.world_position = {3.0, 0.0, 0.05};
  const auto ypd = utils::xyz2ypd(p.world_position);
  p.world_spherical.yaw = ypd[0];
  p.world_spherical.pitch = ypd[1];
  p.world_spherical.distance = ypd[2];
  p.world_orientation.yaw = M_PI;
  p.world_orientation.pitch = 15.0 * M_PI / 180.0;
  Eigen::VectorXd P0 = Eigen::VectorXd::Ones(11) * 0.1;
  predict::Target t(p, t0, 0.24, 4, P0);
  for (int i = 1; i <= 6; ++i) {
    t.predict(t0 + std::chrono::milliseconds(10 * i));
    t.update(p);
  }
  const int count_before = t.update_count();
  const Eigen::VectorXd x_before = t.ekf_x();

  // 注入一个远在 2.5 m 外的同号野点观测：YPDA 拒配门应直接拒绝，不污染状态
  solver::Armor_pose outlier = p;
  outlier.world_position = {3.0, 2.5, 0.05};
  const auto o_ypd = utils::xyz2ypd(outlier.world_position);
  outlier.world_spherical.yaw = o_ypd[0];
  outlier.world_spherical.pitch = o_ypd[1];
  outlier.world_spherical.distance = o_ypd[2];
  t.predict(t0 + std::chrono::milliseconds(70));
  t.update(outlier);
  check(t.update_count() == count_before, "YPDA 收敛后 2.5 m 远距同号野点必须被拒配门拦截");
  check((t.ekf_x().head<3>() - x_before.head<3>()).norm() < 0.05, "被拦截野点不得污染滤波位置");
}

void test_tinympc_projected_solution_and_pre_aim_boundary(const std::string & config_path)
{
  auto app_cfg = app_config::AppConfig::load(config_path);
  auto cfg = app_cfg.planner;
  cfg.yaw_offset = 0.0;
  cfg.pitch_offset = 0.0;
  cfg.low_speed_delay_time = 0.0;
  cfg.high_speed_delay_time = 0.0;
  cfg.shoot_delay = 0.0;
  cfg.plate_switch_hold_time = 0.0;
  cfg.max_yaw_acc = 10.0;
  cfg.max_pitch_acc = 10.0;

  // 1) TinyMPC 投影解加速度硬约束 + 真实旋转前哨站 (x[7]=2.51 rad/s) 全程严守 max_acc 且无甩枪 + debug_xyza 保真
  {
    plan::Planner pl(cfg);
    pl.set_compensate_compute_time(false);
    auto op = make_static_outpost(4.0);
    // OutpostTarget 状态布局：[cx, vx, cy, vy, cz, vz, theta, omega(x[7]), r, h1, h2]
    const_cast<motion_model::ExtendedKalmanFilter &>(op.ekf()).x[7] = 2.51;
    int fire_ok = 0;
    for (int k = 0; k < 80; ++k) {
      auto op_k = op;
      op_k.predict(0.02 * k);
      const auto res = pl.plan(op_k, 22.0);
      check(res.control, "旋转前哨站投影解规划应成功");
      check(
        std::abs(res.yaw_acc) <= cfg.max_yaw_acc + 1e-4,
        "TinyMPC 投影解 yaw_acc 绝不可超出 max_yaw_acc 硬约束");
      check(
        std::abs(res.pitch_acc) <= cfg.max_pitch_acc + 1e-4,
        "TinyMPC 投影解 pitch_acc 绝不可超出 max_pitch_acc 硬约束");
      check(
        std::abs(utils::limit_rad(res.yaw - res.target_yaw)) < 0.03,
        "旋转前哨站锁板视界投影解 yaw 必须紧贴 target_yaw，杜绝切板速度脉冲甩枪");
      if (res.fire) ++fire_ok;
    }
    check(fire_ok > 50, "旋转前哨站投影解稳态应正常放行开火");
    // 校验 debug_xyza 保持在 t_arrival 而非被 get_trajectory 推至 +0.50s
    auto t_move = make_static_target(3.0);
    const_cast<motion_model::ExtendedKalmanFilter &>(t_move.ekf()).x[3] = 2.0;  // v_y = 2 m/s
    t_move.predict(0.0);
    const auto res_move = pl.plan(t_move, 22.0);
    check(res_move.control, "平动目标规划应成功");
    // fly_time ≈ 0.13s -> y(t_arrival) ≈ 0.26m；若未恢复 debug_xyza 会漂到 y(t_arrival+0.5s) ≈ 1.26m
    check(
      std::abs(pl.debug_xyza[1]) < 0.55,
      "get_trajectory 不得覆写 debug_xyza（应保持在 t_arrival 处）");
  }

  // 2) 中高速小陀螺动态缩窗 + PreAimBoundary（板间空档期停靠来板边界禁火 + 高低板 z_in 对齐 + 入窗即无缝接板）
  {
    const auto t0 = Clock::now();
    // d=2.5m, r=0.24m, a=10 -> omega_crit=6.51, enter_degraded=10.94
    // 取 omega = +9.5 rad/s (ratio=1.46 -> half_window ≈ 26.8° = 0.468 rad < 45°)
    // 在 45° 对称相位下，板 0 在 +45°、板 3 在 -45°（均落出 ±26.8° 窗口）→ 必须进入 PreAimBoundary！
    // 板 0/2 高度 z=0.05m，板 1/3 高度 z=-0.05m (h_diff=-0.10m)：omega>0 时来板是板 3（-45° 朝 -26.8° 推进）。
    auto make_midhigh_spin = [&](double angle_at_arrival, double omega, double h_diff) {
      solver::Armor_pose p;
      p.id = armor_auto_aim::three;
      p.type = armor_auto_aim::small;
      p.world_position = {2.5 - 0.24, 0.0, 0.05};
      const auto ypd = utils::xyz2ypd(p.world_position);
      p.world_spherical.yaw = ypd[0];
      p.world_spherical.pitch = ypd[1];
      p.world_spherical.distance = ypd[2];
      p.world_orientation.yaw = 0.0;
      p.world_orientation.pitch = 15.0 * M_PI / 180.0;
      Eigen::VectorXd P0 = Eigen::VectorXd::Ones(11) * 1e-3;
      predict::Target tg(p, t0, 0.24, 4, P0);
      tg.dual_model_enabled = false;
      auto & ekf = const_cast<motion_model::ExtendedKalmanFilter &>(tg.ekf());
      ekf.x[0] = 2.5;
      ekf.x[2] = 0.0;
      ekf.x[4] = 0.05;
      ekf.x[6] = angle_at_arrival;
      ekf.x[7] = omega;
      ekf.x[8] = 0.24;
      ekf.x[9] = 0.0;
      ekf.x[10] = h_diff;
      tg.predict(0.0);
      return tg;
    };

    // 正转 omega=+9.5：补偿 fly_time≈0.105s，使到达时板 0 恰好位于 +45°(+0.7854 rad)、板 3 位于 -45°
    plan::Planner pl_pos(cfg);
    pl_pos.set_compensate_compute_time(false);
    const double fly_approx = 2.3 / 22.0;
    auto tg_gap_pos = make_midhigh_spin(M_PI / 4.0 - 9.5 * fly_approx, 9.5, -0.10);
    const auto p_gap_pos = pl_pos.plan(tg_gap_pos, 22.0);
    check(p_gap_pos.control, "正转中高速板间空档期 PreAimBoundary 应保持有效控制");
    check(!p_gap_pos.fire, "PreAimBoundary 停靠边界等待来板期间必须禁火");
    // omega > 0 时来板从 delta = -half_window 进入：armor_y = -r * sin(-hw) > 0 → target_yaw > 0
    check(p_gap_pos.target_yaw > 0.02f, "omega>0 时 PreAimBoundary 应停靠在左侧来板边界 (target_yaw > 0)");
    check(p_gap_pos.aim_plate_index == 3, "omega>0 且板0在+45°时即将入窗的来板应为板3");
    check(
      std::abs(pl_pos.debug_xyza[2] - (-0.05)) < 1e-3,
      "PreAimBoundary 应按锁存来板 (板3) 对齐真实高低板高度 z_in=-0.05m");

    // 推进至板 3 刚刚进入窗口 (delta_3 ≈ -0.15 rad，远小于 enter_half≈0.42 rad)：无缝切入 NormalPlate 且允许开火
    auto tg_enter_pos = make_midhigh_spin(M_PI / 2.0 - 0.15 - 9.5 * fly_approx, 9.5, -0.10);
    tg_enter_pos.predict(t0 + std::chrono::milliseconds(40));
    const auto p_enter_pos = pl_pos.plan(tg_enter_pos, 22.0);
    check(p_enter_pos.control && p_enter_pos.aim_plate_index == 3, "板 3 入窗后应继续锁紧板 3");

    // 反转 omega=-9.5：板 0 在 -45°、板 1 在 +45°（即将从 +half_window 入窗）→ armor_y = -r*sin(+hw) < 0 → target_yaw < 0
    plan::Planner pl_neg(cfg);
    pl_neg.set_compensate_compute_time(false);
    auto tg_gap_neg = make_midhigh_spin(-M_PI / 4.0 + 9.5 * fly_approx, -9.5, -0.10);
    const auto p_gap_neg = pl_neg.plan(tg_gap_neg, 22.0);
    check(p_gap_neg.control && !p_gap_neg.fire, "反转 PreAimBoundary 应有效控台且等待期间禁火");
    check(p_gap_neg.target_yaw < -0.02f, "omega<0 时 PreAimBoundary 应停靠在右侧来板边界 (target_yaw < 0)");
    check(p_gap_neg.aim_plate_index == 1, "omega<0 且板0在-45°时即将入窗的来板应为板1");

    // 3) shoot_delay == 0 时斜角板 (cos_inc < 0.35) 绝不可绕过 exit_plate_visible 护栏
    plan::Planner pl_oblique(cfg);
    pl_oblique.set_compensate_compute_time(false);
    auto tg_oblique = make_static_target(3.0);
    // 单板模式强制锁定板 0 并将其转到 80° 极端斜角（cos_inc ≈ 0.17 < 0.35）
    tg_oblique.single_plate_mode = true;
    tg_oblique.last_id = 0;
    const_cast<motion_model::ExtendedKalmanFilter &>(tg_oblique.ekf()).x[6] = 80.0 * M_PI / 180.0;
    tg_oblique.predict(0.0);
    (void)pl_oblique.plan(tg_oblique, 22.0);
    const auto p_oblique = pl_oblique.plan(tg_oblique, 22.0);
    check(p_oblique.control && !p_oblique.fire, "shoot_delay=0 下极端斜角板 (cos<0.35) 必须禁火");

    // 滞回带内 (-half_window, -enter_half) 校验：
    // half_window ≈ 0.468 rad, enter_half ≈ 0.421 rad；把板 3 放在 delta_3 = -0.445 rad（滞回带内），
    // pick_incoming_plate 仍必须选中板 3（不可因 2π 卷绕跳选到 90° 后的板 2）！
    {
      plan::Planner pl_hyst(cfg);
      pl_hyst.set_compensate_compute_time(false);
      // 板 0 在 +pi/2 - 0.445 ≈ +1.126 rad，板 3 在 -0.445 rad（处于 (-0.468, -0.421) 滞回带）
      auto tg_hyst = make_midhigh_spin(M_PI / 2.0 - 0.445 - 9.5 * fly_approx, 9.5, -0.10);
      const auto p_hyst = pl_hyst.plan(tg_hyst, 22.0);
      check(p_hyst.control && !p_hyst.fire, "滞回带空档期应进入 PreAimBoundary 禁火等待");
      check(p_hyst.aim_plate_index == 3, "(-hw, -enter_half) 滞回带内的最近来板 (板3) 绝不可被 2π 卷绕跳过");
    }

    // 4) TEMP_LOST 旋转目标 observed_at 不变、predicted_at 推进时 select_plate 刷新切板且 settling 正常流逝恢复开火
    auto tl_cfg = cfg;
    tl_cfg.plate_switch_hold_time = 0.05;
    plan::Planner pl_tl(tl_cfg);
    pl_tl.set_compensate_compute_time(false);
    auto tg_tl = make_midhigh_spin(0.0, 4.0, 0.0);
    const auto r0 = pl_tl.plan(tg_tl, 22.0);
    check(r0.control && r0.aim_plate_index == 0, "初始应选中正对板 0");
    // 模拟 TEMP_LOST 外推 0.40s（observed_at 不变，板 0 转至背面，板 3 转到正前方）
    tg_tl.predict(t0 + std::chrono::milliseconds(400));
    const auto r1 = pl_tl.plan(tg_tl, 22.0);
    check(r1.control && r1.aim_plate_index != 0, "TEMP_LOST 旋转外推期间 select_plate 必须刷新切板不可冻死");
    // 再外推 60ms (> eff_hold) 且 observed_at 仍不变：settling 必须基于 predicted_at 正常流逝并恢复开火
    tg_tl.predict(t0 + std::chrono::milliseconds(460));
    (void)pl_tl.plan(tg_tl, 22.0);
    tg_tl.predict(t0 + std::chrono::milliseconds(470));
    const auto r2 = pl_tl.plan(tg_tl, 22.0);
    check(r2.control && r2.fire, "TEMP_LOST 切板超过 settling 时间后不得因 observed_at 冻结而永久禁火");

    // 5) 非零 delay_time=0.10s 经 plan(optional, v, now) 入口下，距离裕度切板不得被 +lead_time 时钟域差阻滞
    auto dm_cfg = cfg;
    dm_cfg.low_speed_delay_time = 0.10;
    dm_cfg.high_speed_delay_time = 0.10;
    dm_cfg.plate_switch_hold_time = 0.0;
    dm_cfg.plate_switch_margin = 0.01;
    plan::Planner pl_dm(dm_cfg);
    pl_dm.set_compensate_compute_time(false);
    // 静态目标初始板 0 在 +50° (cos=0.64)，板 3 在 -40° (更近，cos=0.77)，令 update_count=4 跳过冷启动锁板
    auto tg_dm = make_midhigh_spin(0.0, 0.0, 0.0);
    const_cast<motion_model::ExtendedKalmanFilter &>(tg_dm.ekf()).x[6] = 0.0;
    tg_dm.predict(t0);
    const auto dm0 = pl_dm.plan(std::optional<plan::TargetVariant>(tg_dm), 22.0, t0);
    check(dm0.control && dm0.aim_plate_index == 0, "delay=0.10s 初始应锁正对板 0");
    // 模拟 20ms 后新观测（< delay_time=100ms），目标车体偏转至 +50° 使板 3 更近，同钟域 eval_stamp 应立即允许切板
    const_cast<motion_model::ExtendedKalmanFilter &>(tg_dm.ekf()).x[6] = 50.0 * M_PI / 180.0;
    tg_dm.predict(t0 + std::chrono::milliseconds(20));
    const auto dm1 = pl_dm.plan(
      std::optional<plan::TargetVariant>(tg_dm), 22.0, t0 + std::chrono::milliseconds(20));
    check(dm1.control, "delay=0.10s 距离裕度切板同钟域规划应正常");
  }

  // 6) 2026-12-18 闭环响应延迟带宽约束 + max_track_spin_omega 显式覆写回归：
  //    实车参数 max_yaw_acc=20, high_speed_delay_time=0.048s, d=2.5m, r=0.328m：
  //    仅靠加速度上限原入口约 13.1 rad/s；引入延迟带宽 (k_lag=6.72) 后入口收至 ~8.2 rad/s，
  //    -10.24 rad/s 必须切入 CenterDegraded 稳瞄中心，而 5.0 rad/s 仍维持 NormalPlate 追板；
  //    当显式配置 max_track_spin_omega=5.5 时，6.0 rad/s 应切入 CenterDegraded。
  {
    auto bw_cfg = cfg;
    bw_cfg.max_yaw_acc = 20.0;
    bw_cfg.high_speed_delay_time = 0.048;
    bw_cfg.low_speed_delay_time = 0.048;
    bw_cfg.plate_switch_hold_time = 0.0;
    bw_cfg.max_track_spin_omega = 0.0;
    plan::Planner pl_bw(bw_cfg);
    pl_bw.set_compensate_compute_time(false);

    auto make_target_25 = [&](double theta, double omega) {
      predict::Target t = make_static_target(2.5);
      t.dual_model_enabled = false;
      auto & ekf = const_cast<motion_model::ExtendedKalmanFilter &>(t.ekf());
      ekf.x << 2.5, 0.0, 0.0, 0.0, 0.0, 0.0, theta, omega, 0.328, 0.0, 0.0;
      t.predict(0.0);
      return t;
    };

    // 5.0 rad/s (< 8.2 rad/s)：追板模式，侧偏板产生明显非零 target_yaw
    const auto p_mid = pl_bw.plan(make_target_25(0.45 - 5.0 * 0.10, 5.0), 22.0);
    check(p_mid.control && std::abs(p_mid.target_yaw) > 0.03f,
          "48ms 延迟下 5.0 rad/s 应保持追板而非过早退化中心");

    // -10.24 rad/s (> 8.2 rad/s)：受闭环延迟带宽约束切入 CenterDegraded，稳瞄中心 (target_yaw ≈ 0)
    const auto p_fast = pl_bw.plan(make_target_25(0.45 + 10.24 * 0.10, -10.24), 22.0);
    check(p_fast.control && std::abs(p_fast.target_yaw) < 0.005f,
          "48ms 延迟下 -10.24 rad/s 必须切入 CenterDegraded 稳锁中心前缘");

    // 显式上限覆写 max_track_spin_omega = 5.5 rad/s：6.0 rad/s 应切入 CenterDegraded
    auto ov_cfg = bw_cfg;
    ov_cfg.max_track_spin_omega = 5.5;
    plan::Planner pl_ov(ov_cfg);
    pl_ov.set_compensate_compute_time(false);
    const auto p_ov = pl_ov.plan(make_target_25(0.45 - 6.0 * 0.10, 6.0), 22.0);
    check(p_ov.control && std::abs(p_ov.target_yaw) < 0.005f,
          "配置 max_track_spin_omega=5.5 时 6.0 rad/s 应按覆写切入 CenterDegraded");

    // 零延迟仿真配置 (sim.yaml: high_speed_delay_time=0.0, max_track_spin_omega=0.0)：
    // 延迟带宽不启用，-10.24 rad/s 在 max_yaw_acc=20 下仍维持 NormalPlate 追板
    auto sim_cfg = bw_cfg;
    sim_cfg.high_speed_delay_time = 0.0;
    sim_cfg.low_speed_delay_time = 0.0;
    plan::Planner pl_sim(sim_cfg);
    pl_sim.set_compensate_compute_time(false);
    const auto p_sim = pl_sim.plan(make_target_25(0.45 + 10.24 * 0.10, -10.24), 22.0);
    check(p_sim.control && std::abs(p_sim.target_yaw) > 0.03f,
          "零延迟 (sim.yaml) 下不应被延迟带宽误触发 CenterDegraded");
  }
}

void test_planner_velocity_feedforward_guard(const std::string & yaml_path)
{
  using Clock = std::chrono::steady_clock;
  const auto app_cfg = app_config::AppConfig::load(yaml_path);
  auto cfg = app_cfg.planner;
  cfg.yaw_offset = 0.0;
  cfg.pitch_offset = 0.0;
  cfg.low_speed_delay_time = 0.04;
  cfg.high_speed_delay_time = 0.04;
  cfg.plate_switch_hold_time = 0.0;
  cfg.max_yaw_acc = 40.0;
  cfg.max_pitch_acc = 40.0;

  auto make_observed_target = [&](Clock::time_point track_t0, double vy, double vz) {
    solver::Armor_pose p;
    p.id = armor_auto_aim::three;
    p.type = armor_auto_aim::small;
    p.world_position = {2.0, 0.0, 0.1};
    const auto ypd = utils::xyz2ypd(p.world_position);
    p.world_spherical.yaw = ypd[0];
    p.world_spherical.pitch = ypd[1];
    p.world_spherical.distance = ypd[2];
    p.world_orientation.yaw = 0.0;
    p.world_orientation.pitch = 15.0 * M_PI / 180.0;
    p.world_orientation.roll = 0.0;
    Eigen::VectorXd P0 = Eigen::VectorXd::Ones(11) * 1e-3;
    predict::Target t(p, track_t0, 0.24, 4, P0);
    t.dual_model_enabled = false;
    // 喂入 1 帧观测并注入目标速度，用于产生显著稳态前馈速度
    t.predict(track_t0 + std::chrono::milliseconds(10));
    t.update({p});
    auto & ekf = const_cast<motion_model::ExtendedKalmanFilter &>(t.ekf());
    ekf.x[3] = vy;
    ekf.x[5] = vz;
    t.predict(0.0);
    return t;
  };

  // 1) 硬限幅严格限制 yaw_vel / pitch_vel，且对 yaw / pitch / check_yaw / check_pitch 零扰动
  {
    auto raw_cfg = cfg;
    raw_cfg.max_yaw_vel = 50.0;
    raw_cfg.max_pitch_vel = 50.0;
    raw_cfg.vel_ff_ramp_time = 0.0;
    auto cap_cfg = raw_cfg;
    cap_cfg.max_yaw_vel = 1.5;
    cap_cfg.max_pitch_vel = 0.8;

    plan::Planner pl_raw(raw_cfg);
    plan::Planner pl_cap(cap_cfg);
    pl_raw.set_compensate_compute_time(false);
    pl_cap.set_compensate_compute_time(false);

    const auto t0 = Clock::now();
    const auto tg = make_observed_target(t0, 6.0, 4.0);  // 2m 处 vy=6 -> ~3 rad/s, vz=4 -> ~2 rad/s
    const auto r_raw = pl_raw.plan(std::optional<plan::TargetVariant>(tg), 22.0, t0 + std::chrono::milliseconds(10));
    const auto r_cap = pl_cap.plan(std::optional<plan::TargetVariant>(tg), 22.0, t0 + std::chrono::milliseconds(10));
    check(r_raw.control && r_cap.control, "速度限幅对比规划均应成功");
    check(std::abs(r_raw.yaw_vel) > 2.0f && std::abs(r_raw.pitch_vel) > 1.2f,
          "未限幅基准速度应明显超过限幅值");
    check(std::abs(r_cap.yaw_vel - 1.5f) < 1e-4f, "yaw_vel 必须被硬限幅至 +1.5 rad/s");
    check(std::abs(std::abs(r_cap.pitch_vel) - 0.8f) < 1e-4f, "pitch_vel 必须被硬限幅至 ±0.8 rad/s");
    check(r_cap.yaw == r_raw.yaw && r_cap.pitch == r_raw.pitch &&
          r_cap.check_yaw == r_raw.check_yaw && r_cap.check_pitch == r_raw.check_pitch,
          "输出端速度前馈护栏绝不得改变 yaw/pitch/check_yaw/check_pitch");

    // 负方向对称硬限幅
    const auto tg_neg = make_observed_target(t0, -6.0, -4.0);
    const auto r_neg = pl_cap.plan(std::optional<plan::TargetVariant>(tg_neg), 22.0, t0 + std::chrono::milliseconds(10));
    check(r_neg.control && std::abs(r_neg.yaw_vel - (-1.5f)) < 1e-4f &&
          std::abs(std::abs(r_neg.pitch_vel) - 0.8f) < 1e-4f,
          "负方向 yaw_vel/pitch_vel 必须对称硬限幅");
  }

  // 2) 冷启动（含第 0 帧 update_count==0 真实目标）/ 丢目标 / 换目标 / 多包时钟回拨线性软渐入（vel_ff_ramp_time = 0.05s）
  {
    auto ramp_cfg = cfg;
    ramp_cfg.max_yaw_vel = 8.0;
    ramp_cfg.max_pitch_vel = 5.0;
    ramp_cfg.vel_ff_ramp_time = 0.05;
    auto flat_cfg = ramp_cfg;
    flat_cfg.vel_ff_ramp_time = 0.0;

    plan::Planner pl_ramp(ramp_cfg);
    plan::Planner pl_flat(flat_cfg);
    pl_ramp.set_compensate_compute_time(false);
    pl_flat.set_compensate_compute_time(false);

    const auto t0 = Clock::now();
    const auto tg = make_observed_target(t0, 4.0, 0.0);
    const auto t_start = t0 + std::chrono::milliseconds(10);
    const auto p0 = pl_ramp.plan(std::optional<plan::TargetVariant>(tg), 22.0, t_start);
    const auto p_mid = pl_ramp.plan(std::optional<plan::TargetVariant>(tg), 22.0, t_start + std::chrono::milliseconds(25));
    const auto p_full = pl_ramp.plan(std::optional<plan::TargetVariant>(tg), 22.0, t_start + std::chrono::milliseconds(60));
    const auto p_ref = pl_flat.plan(std::optional<plan::TargetVariant>(tg), 22.0, t_start + std::chrono::milliseconds(60));

    check(p0.control && std::abs(p0.yaw_vel) < 1e-5f, "冷启动首帧 yaw_vel 软渐入必须从 0 起步");
    check(p_mid.control && std::abs(p_mid.yaw_vel) > 0.35f * std::abs(p_ref.yaw_vel) &&
          std::abs(p_mid.yaw_vel) < 0.65f * std::abs(p_ref.yaw_vel),
          "25ms 处 yaw_vel 软渐入应约在 50%");
    check(p_full.control && std::abs(p_full.yaw_vel - p_ref.yaw_vel) < 1e-3f,
          "60ms (>50ms) 后 yaw_vel 必须完全恢复至未衰减前馈");

    // 渐入完成后，即便 lead_time 抖动导致小幅波动也应维持满增益；大幅时钟回拨 (-2s) 则重新触发渐入
    const auto p_back = pl_ramp.plan(std::optional<plan::TargetVariant>(tg), 22.0, t_start - std::chrono::seconds(2));
    check(p_back.control && std::abs(p_back.yaw_vel) < 1e-5f, "大幅时钟回拨 (-2s) 必须重新锚定软渐入");

    // 换目标（tracking_started_at 变化）应重新触发软渐入
    const auto tg2 = make_observed_target(t0 + std::chrono::milliseconds(100), 4.0, 0.0);
    const auto p_sw = pl_ramp.plan(std::optional<plan::TargetVariant>(tg2), 22.0, t0 + std::chrono::milliseconds(110));
    check(p_sw.control && std::abs(p_sw.yaw_vel) < 1e-5f, "换目标首帧必须重新触发速度前馈软渐入");

    // 丢目标 nullopt 后再捕获也必须重新触发软渐入
    (void)pl_ramp.plan(std::optional<plan::TargetVariant>(tg2), 22.0, t0 + std::chrono::milliseconds(180));
    (void)pl_ramp.plan(std::optional<plan::TargetVariant>(std::nullopt), 22.0, t0 + std::chrono::milliseconds(190));
    const auto p_re = pl_ramp.plan(std::optional<plan::TargetVariant>(tg2), 22.0, t0 + std::chrono::milliseconds(200));
    check(p_re.control && std::abs(p_re.yaw_vel) < 1e-5f, "丢目标重捕首帧必须重新触发速度前馈软渐入");

    // 真实第 0 帧（update_count==0 但有真实建轨时间戳，伴随底盘平移 self_vel != 0）同样受软渐入保护
    solver::Armor_pose p_init;
    p_init.id = armor_auto_aim::three;
    p_init.type = armor_auto_aim::small;
    p_init.world_position = {2.0, 0.0, 0.1};
    const auto ypd_i = utils::xyz2ypd(p_init.world_position);
    p_init.world_spherical.yaw = ypd_i[0];
    p_init.world_spherical.pitch = ypd_i[1];
    p_init.world_spherical.distance = ypd_i[2];
    p_init.world_orientation.yaw = 0.0;
    p_init.world_orientation.pitch = 15.0 * M_PI / 180.0;
    predict::Target tg_u0(p_init, t0 + std::chrono::milliseconds(300), 0.24, 4, Eigen::VectorXd::Ones(11) * 1e-3);
    tg_u0.dual_model_enabled = false;
    const auto p_u0 = pl_ramp.plan(
      std::optional<plan::TargetVariant>(tg_u0), 22.0,
      t0 + std::chrono::milliseconds(300), Eigen::Vector3d(0.0, 2.0, 0.0));
    check(p_u0.control && std::abs(p_u0.yaw_vel) < 1e-5f,
          "真实第 0 帧冷启动目标（update_count==0, self_vel!=0）也必须从 0 开始软渐入");
  }

  // 3) OutpostTarget 每帧调 reset_selection()，但独立 ff_ramp 状态仍须正常完成渐入（不永锁 0）
  {
    auto out_cfg = cfg;
    out_cfg.vel_ff_ramp_time = 0.05;
    plan::Planner pl_out(out_cfg);
    pl_out.set_compensate_compute_time(false);

    const auto t0 = Clock::now();
    solver::Armor_pose op;
    op.id = armor_auto_aim::outpost;
    op.type = armor_auto_aim::small;
    op.world_position = {4.0, 0.0, 0.2};
    const auto ypd = utils::xyz2ypd(op.world_position);
    op.world_spherical.yaw = ypd[0];
    op.world_spherical.pitch = ypd[1];
    op.world_spherical.distance = ypd[2];
    op.world_orientation.yaw = 0.0;
    op.world_orientation.pitch = -15.0 * M_PI / 180.0;
    Eigen::VectorXd P0 = Eigen::VectorXd::Ones(11) * 1e-3;
    predict::OutpostTarget outpost(op, t0, 0.2765, P0);
    outpost.predict(t0 + std::chrono::milliseconds(10));
    outpost.update(op);
    const_cast<motion_model::ExtendedKalmanFilter &>(outpost.ekf()).x[7] = 2.51;  // 前哨站转速

    const auto t_s = t0 + std::chrono::milliseconds(10);
    const auto o0 = pl_out.plan(std::optional<plan::TargetVariant>(outpost), 22.0, t_s);
    const auto o1 = pl_out.plan(std::optional<plan::TargetVariant>(outpost), 22.0, t_s + std::chrono::milliseconds(60));
    check(o0.control && std::abs(o0.yaw_vel) < 1e-5f, "OutpostTarget 首帧应从 0 开始软渐入");
    check(o1.control && std::abs(o1.yaw_vel) > 0.05f,
          "OutpostTarget 连续帧 60ms 后速度前馈必须恢复非零（不得被 reset_selection 永锁为 0）");
  }

  // 4) PreAimBoundary 与 CenterDegraded 前馈干净度：静止中心旋转目标下不得输出切板虚假角速度脉冲
  {
    auto spin_cfg = cfg;
    spin_cfg.vel_ff_ramp_time = 0.0;
    spin_cfg.max_yaw_acc = 20.0;
    spin_cfg.high_speed_delay_time = 0.048;
    spin_cfg.low_speed_delay_time = 0.048;
    plan::Planner pl_spin(spin_cfg);
    pl_spin.set_compensate_compute_time(false);

    // CenterDegraded: 静止中心 (2.5, 0, 0) + 高速 -10.24 rad/s
    predict::Target t_cd = make_static_target(2.5);
    t_cd.dual_model_enabled = false;
    auto & ekf_cd = const_cast<motion_model::ExtendedKalmanFilter &>(t_cd.ekf());
    ekf_cd.x << 2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.45, -10.24, 0.328, 0.0, 0.0;
    t_cd.predict(0.0);
    const auto p_cd = pl_spin.plan(t_cd, 22.0);
    check(p_cd.control && std::abs(p_cd.yaw_vel) < 0.05f && std::abs(p_cd.pitch_vel) < 0.05f,
          "静止中心 CenterDegraded 下 yaw_vel/pitch_vel 必须接近 0，无虚假切板脉冲");

    // PreAimBoundary: 静止中心 (3.0, 0, 0) + 中高速 7.0 rad/s、板处于 45° 空档窗外
    auto pre_cfg = spin_cfg;
    pre_cfg.high_speed_delay_time = 0.0;
    pre_cfg.low_speed_delay_time = 0.0;
    pre_cfg.max_yaw_acc = 10.0;
    plan::Planner pl_pre(pre_cfg);
    pl_pre.set_compensate_compute_time(false);
    predict::Target t_pre = make_static_target(3.0);
    t_pre.dual_model_enabled = false;
    auto & ekf_pre = const_cast<motion_model::ExtendedKalmanFilter &>(t_pre.ekf());
    ekf_pre.x << 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 45.0 * M_PI / 180.0 - 7.0 * 0.13, 7.0, 0.25, 0.0, 0.0;
    t_pre.predict(0.0);
    const auto p_pre = pl_pre.plan(t_pre, 22.0);
    check(p_pre.control && !p_pre.fire && std::abs(p_pre.yaw_vel) < 0.05f && std::abs(p_pre.pitch_vel) < 0.05f,
          "静止中心 PreAimBoundary 停靠期 yaw_vel/pitch_vel 必须接近 0，无虚假切板脉冲");
  }
}

void test_planner_fly_time_under_relaxation_trapezoid_and_outer_horizon(const std::string & config_path)
{
  const auto app_cfg = app_config::AppConfig::load(config_path);
  auto cfg = app_cfg.planner;
  cfg.vel_ff_ramp_time = 0.0;
  cfg.air_drag_k = 0.0;
  cfg.shoot_delay = 0.0;
  cfg.plate_switch_hold_time = 0.0;
  cfg.high_speed_delay_time = 0.0;
  cfg.low_speed_delay_time = 0.0;
  cfg.max_track_spin_omega = 0.0;
  cfg.bullet_speed_min = 8.0;
  cfg.bullet_speed_max = 30.0;

  // 1) 飞时 2-周期振荡欠松弛收敛：
  //    构造高速反向径向运动场景（x0=14.0m, vx=-13.5m/s, vb=15.0m/s）：
  //    |df/dt| ≈ |vx / vb| ≈ 0.90，无松弛不动点迭代 10 轮仍有剧烈 2-周期振荡残差 (>0.2 s)；
  //    iter>=4 引入 0.5 欠松弛后收敛因子 |(1 + df/dt)/2| ≈ 0.05，10 轮内稳健收敛且可正常控制/开火。
  {
    auto ft_cfg = cfg;
    ft_cfg.bullet_speed_default = 15.0;
    plan::Planner pl(ft_cfg);
    pl.set_compensate_compute_time(false);

    const double x0 = 14.0;
    const double vx = -13.5;
    const double vb = 15.0;
    double raw_t = 0.0;
    double raw_res = 0.0;
    for (int it = 0; it < 10; ++it) {
      const double x_p = x0 + vx * raw_t;
      const auto tr = utils::Trajectory(vb, x_p, 0.0, 0.0);
      raw_res = std::abs(tr.fly_time - raw_t);
      raw_t = tr.fly_time;
    }
    check(raw_res > 0.20, "构造的飞时振荡用例在无松弛下 10 轮应仍存在显著 2-周期残差 (>200 ms)");

    predict::Target t_osc = make_static_target(x0);
    t_osc.dual_model_enabled = false;
    auto & ekf = const_cast<motion_model::ExtendedKalmanFilter &>(t_osc.ekf());
    ekf.x << x0, vx, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.24, 0.0, 0.0;
    t_osc.predict(0.0);

    const auto res = pl.plan(t_osc, vb);
    check(res.control && std::isfinite(res.yaw) && std::isfinite(res.pitch),
          "0.5 欠松弛下飞时振荡工况必须收敛并输出有限控制量");
    check(res.fire, "0.5 欠松弛将残差压至 <10 ms 后应正常允许开火（不因振荡被误禁火）");
  }

  // 2) max_yaw_vel C^1 连续梯形饱和支与边界连续性
  {
    const double d = 2.0;
    const double r = 0.30;
    const double max_acc = 20.0;
    const double phi_half = M_PI / 4.0;
    const double L = std::sqrt(d * d + r * r - 2.0 * d * r * std::cos(phi_half));
    const double stroke = 2.0 * std::asin(r * std::sin(phi_half) / L);
    const double v_boundary = std::sqrt(stroke * max_acc);  // 三角支与梯形支 C^1 衔接点
    const double omega_tri = phi_half * std::sqrt(max_acc / stroke);
    const double v_low = 0.55 * v_boundary;
    const double omega_trap = (2.0 * phi_half) / (stroke / v_low + v_low / max_acc);
    check(omega_trap < omega_tri * 0.90, "梯形饱和临界角速度必须显著低于三角支临界角速度");

    // 选一测试转速落在 (1.68 * omega_trap, 1.68 * omega_tri) 之间：
    // - 默认 max_yaw_vel=8.0 (>> v_boundary) 保持三角支，不进 CenterDegraded（静止中心追板有显著 yaw_vel）；
    // - 低速 max_yaw_vel=v_low (< v_boundary) 触发梯形支，切入 CenterDegraded（静止中心 yaw_vel ≈ 0）。
    const double test_omega = 0.5 * (1.68 * omega_trap + 1.68 * omega_tri);
    auto make_spin_target = [&](double w) {
      predict::Target tg = make_static_target(d);
      tg.dual_model_enabled = false;
      auto & ekf = const_cast<motion_model::ExtendedKalmanFilter &>(tg.ekf());
      // 预偏置初始相位，使弹丸到达时刻 t_arrival 时 0 号板恰好正对相机（落入动态追踪窗正中）
      const double approx_fly_t = (d - r) / 22.0;
      const double theta0 = utils::limit_rad(-w * approx_fly_t);
      ekf.x << d, 0.0, 0.0, 0.0, 0.0, 0.0, theta0, w, r, 0.0, 0.0;
      tg.predict(0.0);
      return tg;
    };

    auto cfg_default_v = cfg;
    cfg_default_v.max_yaw_acc = max_acc;
    cfg_default_v.max_yaw_vel = 8.0;
    plan::Planner pl_tri(cfg_default_v);
    pl_tri.set_compensate_compute_time(false);
    const auto p_tri = pl_tri.plan(make_spin_target(test_omega), 22.0);
    check(p_tri.control && std::abs(p_tri.yaw_vel) > 0.25f,
          "默认 max_yaw_vel=8.0 (三角支) 在中高速段应维持追板且零回归");

    auto cfg_low_v = cfg;
    cfg_low_v.max_yaw_acc = max_acc;
    cfg_low_v.max_yaw_vel = v_low;
    plan::Planner pl_trap(cfg_low_v);
    pl_trap.set_compensate_compute_time(false);
    const auto p_trap = pl_trap.plan(make_spin_target(test_omega), 22.0);
    check(p_trap.control && std::abs(p_trap.yaw_vel) < 0.05f,
          "低 max_yaw_vel 触发梯形饱和支后应提前进入 CenterDegraded（静止中心 yaw_vel≈0）");

    // 边界连续性：v = v_boundary - 1e-4 与 v = v_boundary + 1e-4 规划输出连续无阶跃
    auto cfg_minus = cfg;
    cfg_minus.max_yaw_acc = max_acc;
    cfg_minus.max_yaw_vel = v_boundary - 1e-4;
    auto cfg_plus = cfg;
    cfg_plus.max_yaw_acc = max_acc;
    cfg_plus.max_yaw_vel = v_boundary + 1e-4;
    plan::Planner pl_m(cfg_minus);
    plan::Planner pl_p(cfg_plus);
    pl_m.set_compensate_compute_time(false);
    pl_p.set_compensate_compute_time(false);
    const double mid_omega = 1.2 * omega_tri;
    const auto pm = pl_m.plan(make_spin_target(mid_omega), 22.0);
    const auto pp = pl_p.plan(make_spin_target(mid_omega), 22.0);
    check(pm.control && pp.control &&
          std::abs(pm.yaw - pp.yaw) < 1e-4f && std::abs(pm.yaw_vel - pp.yaw_vel) < 1e-3f,
          "三角支与梯形支在 sqrt(stroke*a)==max_yaw_vel 处必须保持 C^1 连续无跳变");
  }

  // 3) get_trajectory() 外围采样点无解安全 hold，不误杀当前可打帧；核心窗无解仍严格 fail-closed
  {
    const double vb = 11.0;  // 真空最大水平射程 ≈ v^2 / g ≈ 12.37 m
    auto out_cfg = cfg;
    out_cfg.shoot_delay = 0.0;
    plan::Planner pl_ok(out_cfg);
    pl_ok.set_compensate_compute_time(false);

    // 切向掠过目标 (x=11.5, y0=-5.0, vy=+6.0):
    // 飞时快速收敛 (t_arrival ≈ 1.28 s, residual < 1e-3 s, d_arr ≈ 11.57 m < 12.37 m，核心窗完全可解)，
    // 但远视界 t_arrival + 0.45 s 时 y ≈ +5.38 m -> d ≈ 12.48 m > 12.37 m 弹道无解！
    predict::Target t_edge = make_static_target(11.5);
    t_edge.dual_model_enabled = false;
    auto & ekf = const_cast<motion_model::ExtendedKalmanFilter &>(t_edge.ekf());
    ekf.x << 11.5, 0.0, -5.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.24, 0.0, 0.0;
    t_edge.predict(0.0);

    const auto p_edge = pl_ok.plan(t_edge, vb);
    check(p_edge.control && std::isfinite(p_edge.yaw) && std::isfinite(p_edge.pitch),
          "get_trajectory() 远视界外围无解时必须安全 hold 前一有效角，不得误杀当前可打帧");
    check(p_edge.fire, "外围无解 hold 后当前核心窗完全可解且飞时收敛，应正常允许击发");

    // 若增大 shoot_delay=0.45 s，把无解时刻拉进核心窗 [HALF_HORIZON-2, HALF_HORIZON+delay_offset] 内，
    // 必须严格 fail-closed 返回 control=false！
    auto core_cfg = cfg;
    core_cfg.shoot_delay = 0.45;
    plan::Planner pl_fail(core_cfg);
    pl_fail.set_compensate_compute_time(false);
    const auto p_fail = pl_fail.plan(t_edge, vb);
    check(!p_fail.control && !p_fail.fire,
          "核心窗 [HALF_HORIZON-2, HALF_HORIZON+delay_offset] 内出现无解点时必须严格 fail-closed");
  }
}

void test_shooter_full_shape_mode()
{
  auto make_moving_spinning_target = [](
    double xc0, double yc0, double vx, double vy, double omega,
    Clock::time_point t0, int steps = 40, double dt = 0.01) -> predict::Target {
    const double r = 0.25;
    auto build_obs = [&](double t_sec) -> std::vector<solver::Armor_pose> {
      const double xc = xc0 + vx * t_sec;
      const double yc = yc0 + vy * t_sec;
      const double theta0 = std::atan2(yc, xc) + omega * t_sec;
      std::vector<solver::Armor_pose> obs;
      for (int id = 0; id < 4; ++id) {
        const double a = utils::limit_rad(theta0 + id * M_PI * 0.5);
        const Eigen::Vector3d p(xc - r * std::cos(a), yc - r * std::sin(a), 0.1);
        const double d_xy = std::hypot(p[0], p[1]);
        const double cos_inc = (p[0] * std::cos(a) + p[1] * std::sin(a)) / std::max(d_xy, 1e-6);
        if (cos_inc > 0.35) {
          solver::Armor_pose pose;
          pose.id = armor_auto_aim::three;
          pose.type = armor_auto_aim::small;
          pose.world_position = p;
          const auto ypd = utils::xyz2ypd(p);
          pose.world_spherical.yaw = ypd[0];
          pose.world_spherical.pitch = ypd[1];
          pose.world_spherical.distance = ypd[2];
          pose.world_orientation.yaw = a;
          pose.timestamp = t_sec;
          obs.push_back(pose);
        }
      }
      return obs;
    };

    const auto init_obs = build_obs(0.0);
    predict::Target target(
      init_obs.front(), t0, r, 4,
      (Eigen::VectorXd(11) << 1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1).finished());
    target.dual_model_enabled = true;
    for (int k = 1; k <= steps; ++k) {
      const double t_sec = k * dt;
      const auto tk = t0 + std::chrono::duration_cast<Clock::duration>(
                             std::chrono::duration<double>(t_sec));
      target.predict(tk);
      target.update(build_obs(t_sec));
    }
    return target;
  };

  app_config::ShooterConfig off_cfg;
  off_cfg.first_tolerance = 3.0;
  off_cfg.second_tolerance = 3.0;
  off_cfg.judge_distance = 2.0;
  off_cfg.auto_fire = true;
  off_cfg.full_shape_mode = false;

  app_config::ShooterConfig on_cfg = off_cfg;
  on_cfg.full_shape_mode = true;

  shooter::Shooter shooter_off(off_cfg);
  shooter::Shooter shooter_on(on_cfg);

  const auto base_t = Clock::now();
  auto make_aligned_gs = [](const predict::Target & t) -> io::GimbalState {
    const auto x = t.ekf_x();
    io::GimbalState gs{};
    gs.yaw = static_cast<float>(std::atan2(x[2], x[0]));
    gs.pitch = 0.0f;
    return gs;
  };

  // 1) 正前方 (+X) 目标：omega > 0（逆时针，正面装甲板向右 -Y 扫动）
  //    a) 底盘向右 (vy = -1.2 m/s)：同向平移 -> full_shape_mode=true 禁火，false 正常放行
  {
    const auto t_same = make_moving_spinning_target(3.5, 0.0, 0.0, -1.2, +5.0, base_t);
    const auto gs = make_aligned_gs(t_same);
    check(
      shooter_off.checkfire(gs.yaw, gs.pitch, gs, t_same, 3.5, 1.0),
      "full_shape_mode=false 时同向旋转平移必须保持原逻辑正常放行");
    check(
      !shooter_on.checkfire(gs.yaw, gs.pitch, gs, t_same, 3.5, 1.0),
      "full_shape_mode=true 时 (+X, omega>0, vy<0) 同向必须禁火");
  }

  //    b) 底盘向左 (vy = +1.2 m/s)：反向平移 -> 必须放行
  {
    const auto t_opp = make_moving_spinning_target(
      3.5, 0.0, 0.0, +1.2, +5.0, base_t + std::chrono::seconds(1));
    const auto gs = make_aligned_gs(t_opp);
    check(
      shooter_on.checkfire(gs.yaw, gs.pitch, gs, t_opp, 3.5, 1.0),
      "full_shape_mode=true 时 (+X, omega>0, vy>0) 反向必须正常放行");
  }

  // 2) 象限旋转不变性：左侧 (+Y) 目标，omega < 0（顺时针，正面装甲板向左 -X 扫动）
  //    a) 底盘向 -X 平移 (vx = -1.2 m/s)：同向 -> 禁火
  //    b) 底盘向 +X 平移 (vx = +1.2 m/s)：反向 -> 放行
  {
    const auto t_q2_same = make_moving_spinning_target(
      0.0, 3.5, -1.2, 0.0, -5.0, base_t + std::chrono::seconds(2));
    const auto gs_s = make_aligned_gs(t_q2_same);
    check(
      !shooter_on.checkfire(gs_s.yaw, gs_s.pitch, gs_s, t_q2_same, 3.5, 1.0),
      "full_shape_mode=true 时 (+Y, omega<0, vx<0) 同向必须禁火");

    const auto t_q2_opp = make_moving_spinning_target(
      0.0, 3.5, +1.2, 0.0, -5.0, base_t + std::chrono::seconds(3));
    const auto gs_o = make_aligned_gs(t_q2_opp);
    check(
      shooter_on.checkfire(gs_o.yaw, gs_o.pitch, gs_o, t_q2_opp, 3.5, 1.0),
      "full_shape_mode=true 时 (+Y, omega<0, vx>0) 反向必须正常放行");
  }

  // 3) 兜底放行场景：纯径向移动 / 原地旋转 / 低速非旋转 / SingleArmor / OutpostTarget
  {
    const auto t_radial = make_moving_spinning_target(
      3.5, 0.0, 1.5, 0.0, +5.0, base_t + std::chrono::seconds(4));
    const auto gs_r = make_aligned_gs(t_radial);
    check(
      shooter_on.checkfire(gs_r.yaw, gs_r.pitch, gs_r, t_radial, 3.5, 1.0),
      "纯径向平移（无横向速度）不得误禁火");

    const auto t_stat_spin = make_moving_spinning_target(
      3.5, 0.0, 0.0, 0.0, +6.0, base_t + std::chrono::seconds(5));
    const auto gs_ss = make_aligned_gs(t_stat_spin);
    check(
      shooter_on.checkfire(gs_ss.yaw, gs_ss.pitch, gs_ss, t_stat_spin, 3.5, 1.0),
      "原地高速小陀螺不得误禁火");

    const auto t_slow_spin = make_moving_spinning_target(
      3.5, 0.0, 0.0, -1.2, +0.5, base_t + std::chrono::seconds(6));
    const auto gs_sl = make_aligned_gs(t_slow_spin);
    check(
      shooter_on.checkfire(gs_sl.yaw, gs_sl.pitch, gs_sl, t_slow_spin, 3.5, 1.0),
      "非旋转/低角速度平移目标不得误禁火");

    auto t_single = make_moving_spinning_target(
      3.5, 0.0, 0.0, -1.2, +5.0, base_t + std::chrono::seconds(7));
    t_single.force_single_armor_model_debug();
    const auto gs_sg = make_aligned_gs(t_single);
    check(
      shooter_on.checkfire(gs_sg.yaw, gs_sg.pitch, gs_sg, t_single, 3.5, 1.0),
      "SingleArmor 模式下应回退原火控正常放行");

    const auto outpost = make_static_outpost(3.5);
    io::GimbalState gs_op{};
    check(
      shooter_on.checkfire(0.0, 0.0, gs_op, shooter::TargetVariant(outpost), 3.5, 1.0),
      "OutpostTarget 应回退原火控正常放行");
  }

  // 4) 施密特滞回行为验证：同一轨迹进入同向禁火后，在 (0.15, 0.30) m/s 滞回带内保持禁火，
  //    降至 <= 0.15 m/s 或换向后立即恢复放行；切换新轨迹时立即清零滞回状态。
  {
    shooter::Shooter hyst_shooter(on_cfg);
    const auto t_track0 = base_t + std::chrono::seconds(10);
    auto t = make_moving_spinning_target(3.5, 0.0, 0.0, -1.0, +5.0, t_track0, 40, 0.01);
    const auto gs0 = make_aligned_gs(t);
    check(!hyst_shooter.checkfire(gs0.yaw, gs0.pitch, gs0, t, 3.5, 1.0), "进入同向高速区应触发禁火");

    // 持续减速并反方向平移，直到 EKF 横向速度越过退回滞回门限
    const double r = 0.25;
    double yc = t.ekf_x()[2];
    double theta0 = t.ekf_x()[6];
    bool released = false;
    for (int k = 1; k <= 80; ++k) {
      const double vy_cmd = (k <= 15) ? -0.22 : +0.8;
      yc += vy_cmd * 0.01;
      theta0 = utils::limit_rad(theta0 + 5.0 * 0.01);
      const auto tk = t.predicted_at() + std::chrono::milliseconds(10);
      t.predict(tk);
      std::vector<solver::Armor_pose> obs;
      for (int id = 0; id < 4; ++id) {
        const double a = utils::limit_rad(theta0 + id * M_PI * 0.5);
        const Eigen::Vector3d p(3.5 - r * std::cos(a), yc - r * std::sin(a), 0.1);
        const double d_xy = std::hypot(p[0], p[1]);
        const double cos_inc = (p[0] * std::cos(a) + p[1] * std::sin(a)) / std::max(d_xy, 1e-6);
        if (cos_inc > 0.35) {
          solver::Armor_pose pose;
          pose.id = armor_auto_aim::three;
          pose.type = armor_auto_aim::small;
          pose.world_position = p;
          const auto ypd = utils::xyz2ypd(p);
          pose.world_spherical.yaw = ypd[0];
          pose.world_spherical.pitch = ypd[1];
          pose.world_spherical.distance = ypd[2];
          pose.world_orientation.yaw = a;
          pose.timestamp = 0.4 + k * 0.01;
          obs.push_back(pose);
        }
      }
      t.update(obs);
      const auto gsk = make_aligned_gs(t);
      if (hyst_shooter.checkfire(gsk.yaw, gsk.pitch, gsk, t, 3.5, 1.0)) {
        released = true;
        break;
      }
    }
    check(released, "往返换向进入反向区后施密特滞回必须自动释放开火");
  }
}

}  // namespace

int main(int argc, char ** argv)
{
  if (argc < 2) {
    std::cerr << "Usage: test_shooter_planner_edge <sentry.yaml>\n";
    return 2;
  }
  try {
    test_limit_rad_nonfinite_and_bounds();
    test_shooter_checkfire_pi_wrap_and_nonfinite();
    test_shooter_physical_chord_tolerance();
    test_shooter_pitch_tilt_projection();
    test_shooter_full_shape_mode();
    test_planner_spin_adaptive_plate_switch();
    test_planner_high_spin_center_degraded();
    test_planner_nonfinite_bullet_speed(argv[1]);
    test_trajectory_quadratic_drag_rk4(argv[1]);
    test_shoot_delay_decoupled_and_dual_time_fire(argv[1]);
    test_checkfire_same_clock_with_nonzero_delay(argv[1]);
    test_bullet_speed_range_and_change_triggered_lpf(argv[1]);
    test_base_singular_P_nees_and_utils_ekf_prefit();
    test_ypda_association_outlier_gate();
    test_imu_snapshot_buffer_interpolation_gap_and_clear();
    test_resolve_bridge_sample_time();
    test_tinympc_projected_solution_and_pre_aim_boundary(argv[1]);
    test_planner_velocity_feedforward_guard(argv[1]);
    test_planner_fly_time_under_relaxation_trapezoid_and_outer_horizon(argv[1]);
    std::cout << "test_shooter_planner_edge: ALL PASSED\n";
    return 0;
  } catch (const std::exception & e) {
    std::cerr << "FAILED: " << e.what() << "\n";
    return 1;
  }
}
