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
    test_planner_spin_adaptive_plate_switch();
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
