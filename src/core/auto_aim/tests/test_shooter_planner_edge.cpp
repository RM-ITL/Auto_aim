#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include <Eigen/Geometry>

#include "app_config/app_config.hpp"
#include "bridge_time_sync.hpp"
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
    t.predict(t.observed_at() + std::chrono::duration_cast<Clock::duration>(
      std::chrono::duration<double>(dt)));
    t.update(std::vector<solver::Armor_pose>{});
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
    t.predict(t.observed_at() + std::chrono::duration_cast<Clock::duration>(
      std::chrono::duration<double>(dt)));
    t.update(std::vector<solver::Armor_pose>{});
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
    test_planner_spin_adaptive_plate_switch();
    test_planner_high_spin_center_degraded();
    test_planner_nonfinite_bullet_speed(argv[1]);
    test_trajectory_quadratic_drag_rk4(argv[1]);
    test_shoot_delay_decoupled_and_dual_time_fire(argv[1]);
    test_imu_snapshot_buffer_interpolation_gap_and_clear();
    test_resolve_bridge_sample_time();
    std::cout << "test_shooter_planner_edge: ALL PASSED\n";
    return 0;
  } catch (const std::exception & e) {
    std::cerr << "FAILED: " << e.what() << "\n";
    return 1;
  }
}
