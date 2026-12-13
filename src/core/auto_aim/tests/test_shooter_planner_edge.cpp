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
    test_planner_nonfinite_bullet_speed(argv[1]);
    test_imu_snapshot_buffer_interpolation_gap_and_clear();
    test_resolve_bridge_sample_time();
    std::cout << "test_shooter_planner_edge: ALL PASSED\n";
    return 0;
  } catch (const std::exception & e) {
    std::cerr << "FAILED: " << e.what() << "\n";
    return 1;
  }
}
