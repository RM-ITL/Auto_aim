#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <list>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "app_config/app_config.hpp"
#include "math_tools.hpp"
#include "planner.hpp"
#include "self_velocity_estimator.hpp"
#include "shooter.hpp"
#include "solver_node.hpp"
#include "tracker.hpp"
#include "trajectory.hpp"

namespace
{
using Clock = std::chrono::steady_clock;

void check(bool ok, const std::string & msg)
{
  if (!ok) throw std::runtime_error(msg);
}

// ============================================================================
// Part 1: SelfVelocityEstimator 坐标变换与 Fail-Closed 边界单测
// ============================================================================
void test_self_velocity_estimator()
{
  utils::SelfVelocityEstimator::Config cfg;
  cfg.timeout_s = 0.25;
  cfg.max_speed_mps = 5.0;
  cfg.yaw_offset_rad = M_PI / 2.0;  // odom +X -> world +Y
  cfg.lpf_alpha = 1.0;

  utils::SelfVelocityEstimator est(cfg);
  const auto t0 = Clock::now();
  check(!est.is_valid(t0) && est.velocity(t0).isZero(1e-12), "初始状态应返回零速度");

  // child 相对 odom 旋转 90 deg (+X_child -> +Y_odom)，再经 yaw_offset +90 deg (+Y_odom -> -X_world)
  const Eigen::Quaterniond q_child(Eigen::AngleAxisd(M_PI / 2.0, Eigen::Vector3d::UnitZ()));
  const Eigen::Vector3d v_child(2.0, 0.0, 0.0);
  check(est.update_from_child_twist(q_child, v_child, t0), "合法输入应更新成功");
  const Eigen::Vector3d v_w = est.velocity(t0 + std::chrono::milliseconds(50));
  check((v_w - Eigen::Vector3d(-2.0, 0.0, 0.0)).norm() < 1e-9, "双级旋转坐标变换必须精确");

  // 高频采样区间线性插值与跨 age_s=0 连续性测试
  const auto t1 = t0 + std::chrono::milliseconds(20);
  check(est.update_world_velocity(Eigen::Vector3d(0.0, 2.0, 0.0), t1), "第二次更新应成功");
  const Eigen::Vector3d v_mid = est.step_average_velocity(t1 - std::chrono::milliseconds(10));
  check((v_mid - Eigen::Vector3d(-1.0, 1.0, 0.0)).norm() < 1e-9, "区间中点线性插值必须精确");
  const Eigen::Vector3d v_at0 = est.step_average_velocity(t1);
  const Eigen::Vector3d v_eps = est.step_average_velocity(t1 + std::chrono::microseconds(1));
  check((v_at0 - Eigen::Vector3d(0.0, 2.0, 0.0)).norm() < 1e-9 && (v_eps - v_at0).norm() < 1e-3,
        "高频 /odom 跨 age_s=0 必须 C0 连续无阶跃跳变");

  // 超时 fail-closed
  check(
    !est.is_valid(t1 + std::chrono::milliseconds(300)) &&
      est.velocity(t1 + std::chrono::milliseconds(300)).isZero(1e-12),
    "超过 timeout_s 必须 fail-closed 归零");

  // 超速 fail-closed
  check(!est.update_world_velocity(Eigen::Vector3d(6.0, 0.0, 0.0), t1), "超速输入必须被拒绝");
  check(!est.is_valid(t1) && est.velocity(t1).isZero(1e-12), "超速拒用后必须清零失效状态");

  // NaN / 零四元数 fail-closed
  const double nan = std::numeric_limits<double>::quiet_NaN();
  check(est.update_world_velocity(Eigen::Vector3d(1.0, 0.0, 0.0), t1), "恢复合法输入应成功");
  check(
    !est.update_from_child_twist(Eigen::Quaterniond(0, 0, 0, 0), v_child, t1),
    "零四元数必须被拒绝");
  check(!est.is_valid(t1) && est.velocity(t1).isZero(1e-12), "零四元数后必须 fail-closed");
  check(
    !est.update_world_velocity(Eigen::Vector3d(nan, 0.0, 0.0), t1),
    "NaN 速度必须被拒绝");

  // 乱序旧帧、大幅回拨、断流超时恢复冷启动（不残留旧 LPF）与未来戳边界测试
  utils::SelfVelocityEstimator::Config lpf_cfg;
  lpf_cfg.timeout_s = 0.25;
  lpf_cfg.max_speed_mps = 5.0;
  lpf_cfg.lpf_alpha = 0.5;
  utils::SelfVelocityEstimator est2(lpf_cfg);
  const auto t2 = t0 + std::chrono::milliseconds(100);
  check(est2.update_world_velocity(Eigen::Vector3d(2.0, 0.0, 0.0), t2), "初值应更新成功");
  // 乱序旧帧（比 last_stamp_ 早 10 ms）：必须丢弃且保留原有效值
  check(!est2.update_world_velocity(Eigen::Vector3d(-1.0, 0.0, 0.0), t2 - std::chrono::milliseconds(10)),
        "乱序旧帧必须被丢弃");
  check((est2.velocity(t2) - Eigen::Vector3d(2.0, 0.0, 0.0)).norm() < 1e-9, "乱序旧帧不得污染当前速度");
  // 未来查询边界：默认 max_future_skew_s=0.12 s 下 -80 ms 容忍，-150 ms fail-closed
  check(est2.is_valid(t2 - std::chrono::milliseconds(80)), "-80 ms 合法曝光偏移应容忍");
  check(!est2.is_valid(t2 - std::chrono::milliseconds(150)), "-150 ms 超出 max_future_skew_s 下界必须 fail-closed");
  // 断流 1.0 s 后恢复首帧：必须按冷启动清零旧 LPF（等于新速度 0.0，而非 0.5*2.0=1.0）
  const auto t3 = t2 + std::chrono::seconds(1);
  check(est2.update_world_velocity(Eigen::Vector3d(0.0, 0.5, 0.0), t3), "断流恢复首帧应成功");
  check((est2.velocity(t3) - Eigen::Vector3d(0.0, 0.5, 0.0)).norm() < 1e-9,
        "断流超时恢复首帧不得混入断流前的陈旧 LPF 速度");
  check((est2.step_average_velocity(t3) - Eigen::Vector3d(0.0, 0.5, 0.0)).norm() < 1e-9,
        "断流超时恢复首帧梯形均值不得混入陈旧 prev_vel_");
  // 大幅时钟回拨（> timeout_s）：必须立即失效归零
  check(!est2.update_world_velocity(Eigen::Vector3d(1.0, 0.0, 0.0), t3 - std::chrono::milliseconds(500)),
        "大幅时钟回拨必须被拒绝");
  check(!est2.is_valid(t3) && est2.velocity(t3).isZero(1e-12), "大幅时钟回拨后必须失效归零");

  // 10 Hz Point-LIO /odom 连续时间 LPF、免滞后前推、重复戳拦截与急停零速过零保护验证
  utils::SelfVelocityEstimator::Config lio_cfg;
  lio_cfg.timeout_s = 0.35;
  lio_cfg.max_future_skew_s = 0.12;
  lio_cfg.max_speed_mps = 5.0;
  lio_cfg.max_accel_mps2 = 6.0;
  lio_cfg.max_extrap_s = 0.15;
  lio_cfg.lpf_alpha = 0.6;
  utils::SelfVelocityEstimator est10hz(lio_cfg);
  const auto t10_0 = t0;
  const auto t10_1 = t0 + std::chrono::milliseconds(100);
  check(est10hz.update_world_velocity(Eigen::Vector3d(0.0, 0.0, 0.0), t10_0), "10Hz首帧更新成功");
  check(est10hz.update_world_velocity(Eigen::Vector3d(2.0, 0.0, 0.0), t10_1), "10Hz阶跃更新成功");
  const Eigen::Vector3d v10 = est10hz.velocity(t10_1);
  const Eigen::Vector3d v10_avg = est10hz.step_average_velocity(t10_1);
  check(v10.x() > 1.95, "10 Hz /odom 下连续时间 LPF 阶跃响应不得被 0.6 离散系数拖成 1.2 m/s");
  check((v10_avg - v10).norm() < 1e-9, "10 Hz 低频 /odom 下 step_average_velocity 不得回混 100 ms 前旧速");

  // 重复时间戳（dt=0）与微小乱序（dt=-0.5ms）必须被拒绝且不得污染当前速度
  check(!est10hz.update_world_velocity(Eigen::Vector3d(0.0, 0.0, 0.0), t10_1),
        "重复时间戳样本必须被拒绝");
  check(!est10hz.update_world_velocity(
          Eigen::Vector3d(0.0, 0.0, 0.0), t10_1 - std::chrono::microseconds(500)),
        "微乱序样本必须被拒绝");
  check((est10hz.velocity(t10_1) - v10).norm() < 1e-9, "重复/微乱序样本不得修改速度估计");

  // 正 age_s 线性前推、max_extrap_s 截断与合法负 age_s（image_imu_offset 偏移）验证
  const Eigen::Vector3d v10_50ms = est10hz.velocity(t10_1 + std::chrono::milliseconds(50));
  const Eigen::Vector3d v10_200ms = est10hz.velocity(t10_1 + std::chrono::milliseconds(200));
  const Eigen::Vector3d v10_300ms = est10hz.velocity(t10_1 + std::chrono::milliseconds(300));
  check(v10_50ms.x() > v10.x() + 0.15, "正 age_s 时必须沿有界加速度线性前推");
  check(v10_200ms.norm() <= lio_cfg.max_speed_mps + 1e-9, "外推速度不得超过 max_speed_mps");
  check((v10_300ms - v10_200ms).norm() < 1e-9, "超过 max_extrap_s 后外推时长必须被截断");
  check(est10hz.is_valid(t10_1 - std::chrono::milliseconds(80)),
        "合法负 age_s（-80 ms，小于 max_future_skew_s）不得误触发 fail-closed");

  // 急刹至静止（0 速度驻留）保护：+2.0 -> +0.4 -> 0.0 m/s 期间与刹停后绝不得外推出反向假速度
  const auto t10_2 = t10_1 + std::chrono::milliseconds(100);
  const auto t10_3 = t10_2 + std::chrono::milliseconds(100);
  check(est10hz.update_world_velocity(Eigen::Vector3d(0.4, 0.0, 0.0), t10_2), "减速帧更新成功");
  const Eigen::Vector3d v_braking = est10hz.velocity(t10_2 + std::chrono::milliseconds(150));
  check(v_braking.x() >= -1e-9, "减速段外推必须过零截断，严禁推成反向假速度");
  check(est10hz.update_world_velocity(Eigen::Vector3d(0.0, 0.0, 0.0), t10_3), "刹停帧更新成功");
  const Eigen::Vector3d v_stopped = est10hz.velocity(t10_3 + std::chrono::milliseconds(150));
  check(v_stopped.norm() < 0.05, "刹停驻留帧后 150 ms 外推速度必须保持近零，不得产生反向幻觉");

  // 噪声过零急刹保护（P1-1）：+2.0 -> +0.5 -> -0.055 m/s（~1.8σ 过零噪声）绝不得外推出反向假速度
  utils::SelfVelocityEstimator est_noisy_stop(lio_cfg);
  check(est_noisy_stop.update_world_velocity(Eigen::Vector3d(2.0, 0.0, 0.0), t10_0), "噪声刹停首帧");
  check(est_noisy_stop.update_world_velocity(Eigen::Vector3d(0.5, 0.0, 0.0), t10_1), "噪声刹停减速帧");
  check(est_noisy_stop.update_world_velocity(Eigen::Vector3d(-0.055, 0.0, 0.0), t10_2), "噪声过零刹停帧");
  const Eigen::Vector3d v_noisy_stop = est_noisy_stop.velocity(t10_2 + std::chrono::milliseconds(150));
  check(v_noisy_stop.norm() < 0.08 && v_noisy_stop.x() > -0.08,
        "急刹叠加 1.8σ 过零噪声时绝不得外推出反向假速度");

  // 曲线/颠簸刹停正交轴保护（P1-2）：(1.5, 0.6, 0.2) -> (0.2, 0.0, 0.0) 后 150 ms 正交轴不得反向发散
  utils::SelfVelocityEstimator est_curve_stop(lio_cfg);
  check(est_curve_stop.update_world_velocity(Eigen::Vector3d(1.5, 0.6, 0.2), t10_0), "曲线刹停首帧");
  check(est_curve_stop.update_world_velocity(Eigen::Vector3d(0.2, 0.0, 0.0), t10_1), "曲线刹停末段帧");
  const Eigen::Vector3d v_curve_stop = est_curve_stop.velocity(t10_1 + std::chrono::milliseconds(150));
  check(v_curve_stop.x() >= -1e-6 && std::abs(v_curve_stop.y()) < 0.12 && std::abs(v_curve_stop.z()) < 0.05,
        "曲线/颠簸刹停到停点后全轴必须止步，不得在正交轴外推出大反向假速度");
}

// ============================================================================
// Part 2: 独立真值 3D 物理移动射击闭环 A/B 仿真台（含 50 Hz / 10 Hz LIO / 前哨站）
// ============================================================================
struct MotionScenario
{
  std::string name;
  double duration_s = 8.0;
  // 自车大地位置与速度解析函数
  std::function<Eigen::Vector3d(double)> self_pos;
  std::function<Eigen::Vector3d(double)> self_vel;
  // 敌车中心大地位置、朝向与角速度解析函数
  std::function<Eigen::Vector3d(double)> enemy_pos;
  double enemy_omega = 0.0;
  double enemy_radius = 0.24;
  bool inject_fault = false;
  int odom_period_steps = 2;       // 默认 2 步 = 50 Hz；10 步 = 10 Hz Point-LIO
  double odom_latency_s = 0.0;     // 里程计物理滞后（s）
  bool is_outpost = false;         // true = 3 板前哨站（r=0.2765, ±15°反向倾角）
};

struct Bullet
{
  double born_t = 0.0;
  Eigen::Vector3d origin = Eigen::Vector3d::Zero();
  Eigen::Vector3d vel = Eigen::Vector3d::Zero();
  double min_miss_m = 1e9;
};

struct SimMetrics
{
  int fired = 0;
  int hit = 0;
  int resolved = 0;
  double hit_rate() const { return resolved > 0 ? 100.0 * hit / resolved : 0.0; }
  double sum_miss_m = 0.0;
  double avg_miss_cm() const { return resolved > 0 ? 100.0 * sum_miss_m / resolved : 999.0; }
  double first_hit_s = -1.0;
  int lost_resets = 0;
};

// 真实小装甲板 3D 矩形面碰撞判定（宽 0.135 m, 高 0.125 m, 沿法向倾角 ±15 deg，厚度容差 2.5 cm）
bool check_bullet_hit_armor(
  const Eigen::Vector3d & p_b,
  const Eigen::Vector3d & enemy_center,
  double enemy_yaw,
  double enemy_radius,
  bool is_outpost,
  double & out_min_dist)
{
  constexpr double kHalfW = 0.0675;
  constexpr double kHalfH = 0.0625;
  const double tilt = (is_outpost ? -15.0 : 15.0) * M_PI / 180.0;
  const int n_plates = is_outpost ? 3 : 4;
  out_min_dist = 1e9;
  for (int i = 0; i < n_plates; ++i) {
    const double ayaw = utils::limit_rad(enemy_yaw + i * (2.0 * M_PI / n_plates));
    // 与 Target/OutpostTarget/YawOptimizer 约定一致：ayaw 指向车心（正对原点时 ayaw=0），
    // 故板中心为 center - r*(cos(ayaw), sin(ayaw))，板面外法向为 -(cos(ayaw), sin(ayaw))
    const Eigen::Vector3d inward(std::cos(ayaw), std::sin(ayaw), 0.0);
    const Eigen::Vector3d outward = -inward;
    const Eigen::Vector3d plate_center = enemy_center - enemy_radius * inward;
    const Eigen::Vector3d e_right(-outward.y(), outward.x(), 0.0);
    const Eigen::Vector3d e_normal = std::cos(tilt) * outward + Eigen::Vector3d(0, 0, std::sin(tilt));
    const Eigen::Vector3d e_up = e_normal.cross(e_right).normalized();

    const Eigen::Vector3d d = p_b - plate_center;
    const double u = d.dot(e_right);
    const double v = d.dot(e_up);
    const double w = d.dot(e_normal);
    const double d_inplane = std::hypot(std::max(0.0, std::abs(u) - kHalfW), std::max(0.0, std::abs(v) - kHalfH));
    out_min_dist = std::min(out_min_dist, std::hypot(d_inplane, std::abs(w)));
    if (std::abs(w) <= 0.025 && std::abs(u) <= kHalfW && std::abs(v) <= kHalfH) {
      return true;
    }
  }
  return false;
}

SimMetrics run_moving_closed_loop(
  const app_config::AppConfig & base_cfg,
  const MotionScenario & sc,
  bool enable_self_vel_comp)
{
  constexpr double kDt = 0.01;       // 100 Hz 感知与控制
  constexpr double kBulletSpeed = 23.0;
  constexpr double kG = 9.7833;
  constexpr double kFireInterval = 0.10;  // 10 Hz 射频

  // 使用无延迟/零畸变 sim 配置 + 真实 shoot_delay 15 ms
  app_config::AppConfig cfg = base_cfg;
  cfg.tracker.enemy_color = "blue";
  cfg.shooter.auto_fire = true;

  solver::Solver solver(cfg.solver);
  tracker::Tracker tracker(cfg.tracker, solver);
  plan::Planner planner(cfg.planner);
  // 离线闭环测试严格使用合成物理时钟，关闭挂钟 compute_lead_ 保证跨机器 100% 确定性复现
  planner.set_compensate_compute_time(false);
  shooter::Shooter shooter(cfg.shooter);
  auto * yaw_opt = solver.getYawOptimizer();
  check(yaw_opt != nullptr, "YawOptimizer 不可为空");

  utils::SelfVelocityEstimator::Config vel_cfg;
  vel_cfg.timeout_s = 0.35;
  vel_cfg.max_speed_mps = 5.0;
  vel_cfg.lpf_alpha = 0.6;
  utils::SelfVelocityEstimator vel_est(vel_cfg);

  // 云台二阶伺服动力学状态（与 rm_aim_sim simulation.gd 同构）
  const Eigen::Vector3d rel0 = sc.enemy_pos(0.0) - sc.self_pos(0.0);
  double gimbal_yaw = std::atan2(rel0.y(), rel0.x());
  double gimbal_pitch = -std::atan2(rel0.z(), rel0.head<2>().norm());
  double gimbal_yaw_vel = 0.0;
  double gimbal_pitch_vel = 0.0;
  constexpr double kResponse = 28.0;
  constexpr double kMaxSpeed = 12.0;
  constexpr double kMaxAcc = 80.0;

  auto step_axis = [&](double ang, double vel, double goal, double goal_v, double goal_a, double dt, bool wrap) {
    const double err = wrap ? utils::limit_rad(goal - ang) : (goal - ang);
    const double acc = std::clamp(
      kResponse * kResponse * err + 2.0 * kResponse * (goal_v - vel) + goal_a,
      -kMaxAcc, kMaxAcc);
    const double new_v = std::clamp(vel + acc * dt, -kMaxSpeed, kMaxSpeed);
    double new_a = ang + 0.5 * (vel + new_v) * dt;
    if (wrap) new_a = utils::limit_rad(new_a);
    return std::pair<double, double>{new_a, new_v};
  };

  // 像素噪声与里程计噪声使用独立随机流，确保改变 /odom 采样率不会扰动 OFF 基线的像素观测序列
  std::mt19937 pix_rng(42);
  std::mt19937 odom_rng(1337);
  std::normal_distribution<double> pix_noise(0.0, 0.8);   // 0.8 px 真实图像角点噪声
  std::normal_distribution<double> odom_noise(0.0, 0.03); // 3 cm/s Point-LIO 速度噪声

  const auto t_origin = Clock::now();
  std::vector<Bullet> bullets;
  SimMetrics metrics;
  double last_fire_t = -1.0;
  std::string prev_state = "lost";

  const int total_steps = static_cast<int>(sc.duration_s / kDt);
  for (int step = 0; step < total_steps; ++step) {
    const double t = step * kDt;
    const auto tp = t_origin + std::chrono::microseconds(static_cast<int64_t>(std::llround(t * 1e6)));

    const Eigen::Vector3d p_self = sc.self_pos(t);
    const Eigen::Vector3d p_enemy = sc.enemy_pos(t);
    const double enemy_yaw = utils::limit_rad(sc.enemy_omega * t);

    // 1. 模拟 /odom 速度反馈（支持 50 Hz / 10 Hz LIO + 滞后 + 噪声 + 可选故障注入）
    if (step % std::max(1, sc.odom_period_steps) == 0) {
      if (sc.inject_fault && t >= 2.5 && t < 3.5) {
        // 故障段 1：断流超时
      } else if (sc.inject_fault && t >= 3.5 && t < 4.0) {
        vel_est.update_world_velocity(Eigen::Vector3d(std::numeric_limits<double>::quiet_NaN(), 0, 0), tp);
      } else if (sc.inject_fault && t >= 4.0 && t < 4.5) {
        vel_est.update_world_velocity(Eigen::Vector3d(50.0, 0.0, 0.0), tp);
      } else {
        const double t_meas = std::max(0.0, t - sc.odom_latency_s);
        const Eigen::Vector3d v_meas =
          sc.self_vel(t_meas) + Eigen::Vector3d(odom_noise(odom_rng), odom_noise(odom_rng), 0.0);
        const auto stamp_meas =
          t_origin + std::chrono::microseconds(static_cast<int64_t>(std::llround(t_meas * 1e6)));
        vel_est.update_world_velocity(v_meas, stamp_meas);
      }
    }

    // 2. 更新云台姿态给 Solver（yaw 左正、pitch 下正 -> 绕 Y 轴正转抬头向下即 pitch_down）
    const Eigen::Quaterniond q_gimbal(
      Eigen::AngleAxisd(gimbal_yaw, Eigen::Vector3d::UnitZ()) *
      Eigen::AngleAxisd(gimbal_pitch, Eigen::Vector3d::UnitY()));
    solver.updateIMU(q_gimbal, t);

    // 3. 在相对自车系下投影敌车/前哨站全部面向相机的装甲板，合成带噪声的 4 角点观测
    std::list<armor_auto_aim::Armor> dets;
    const int n_plates = sc.is_outpost ? 3 : 4;
    const auto armor_name = sc.is_outpost ? armor_auto_aim::ArmorName::outpost : armor_auto_aim::ArmorName::three;
    for (int i = 0; i < n_plates; ++i) {
      const double ayaw = utils::limit_rad(enemy_yaw + i * (2.0 * M_PI / n_plates));
      const Eigen::Vector3d inward(std::cos(ayaw), std::sin(ayaw), 0.0);
      const Eigen::Vector3d plate_world_rel = (p_enemy - p_self) - sc.enemy_radius * inward;
      // 面向性判定：由相机指向板心的向量与板面内法向(inward)同向且 cos_inc >= 0.25（入射角 < 75 deg）
      const double d_xy = plate_world_rel.head<2>().norm();
      const double cos_inc =
        d_xy > 1e-6 ? (plate_world_rel.x() * inward.x() + plate_world_rel.y() * inward.y()) / d_xy : -1.0;
      if (cos_inc < 0.25) continue;

      auto pts = yaw_opt->reproject_armor_out(
        plate_world_rel, ayaw, armor_auto_aim::ArmorType::small, armor_name);
      if (pts.size() != 4) continue;
      bool in_img = true;
      for (auto & p : pts) {
        p.x += static_cast<float>(pix_noise(pix_rng));
        p.y += static_cast<float>(pix_noise(pix_rng));
        if (p.x < 10.0f || p.x > 1430.0f || p.y < 10.0f || p.y > 1070.0f) in_img = false;
      }
      if (!in_img) continue;

      armor_auto_aim::Armor a;
      a.color = armor_auto_aim::Color::blue;
      a.name = armor_name;
      a.type = armor_auto_aim::ArmorType::small;
      a.rank = armor_auto_aim::Armor::getRankFromName(a.name);
      a.points = pts;
      a.center = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25f;
      a.center_norm = {a.center.x / 1440.0f, a.center.y / 1080.0f};
      a.confidence = 0.95f;
      a.is_valid = true;
      dets.push_back(std::move(a));
    }

    // 4. 跟踪与规划（严格 A/B：enable_self_vel_comp 决定是否注入自车速度前馈）
    const Eigen::Vector3d v_track = enable_self_vel_comp ? vel_est.step_average_velocity(tp) : Eigen::Vector3d::Zero();
    const Eigen::Vector3d v_plan = enable_self_vel_comp ? vel_est.velocity(tp) : Eigen::Vector3d::Zero();
    auto targets = tracker.track(dets, tp, true, v_track);
    const std::string cur_state = tracker.state();
    if (prev_state == "tracking" && cur_state == "lost") metrics.lost_resets++;
    prev_state = cur_state;

    std::optional<tracker::TargetVariant> opt_t;
    if (!targets.empty()) opt_t = targets.front();

    io::GimbalState gs{};
    gs.yaw = static_cast<float>(gimbal_yaw);
    gs.pitch = static_cast<float>(gimbal_pitch);
    gs.yaw_vel = static_cast<float>(gimbal_yaw_vel);
    gs.pitch_vel = static_cast<float>(gimbal_pitch_vel);
    gs.bullet_speed = static_cast<float>(kBulletSpeed);

    const auto plan = planner.plan(opt_t, kBulletSpeed, tp, v_plan);
    check(
      !plan.control || (std::isfinite(plan.yaw) && std::isfinite(plan.pitch)),
      "规划输出不得出现 NaN/Inf");

    bool do_fire = false;
    if (plan.control && opt_t.has_value()) {
      do_fire = plan.fire && shooter.checkfire(
        plan.check_yaw, plan.check_pitch, gs, *opt_t, plan.aim_plate_dist, plan.aim_plate_cos_inc);
    }

    // 5. 推进云台二阶动力学
    if (plan.control) {
      std::tie(gimbal_yaw, gimbal_yaw_vel) =
        step_axis(gimbal_yaw, gimbal_yaw_vel, plan.yaw, plan.yaw_vel, plan.yaw_acc, kDt, true);
      std::tie(gimbal_pitch, gimbal_pitch_vel) =
        step_axis(gimbal_pitch, gimbal_pitch_vel, plan.pitch, plan.pitch_vel, plan.pitch_acc, kDt, false);
    }

    // 6. 独立真值弹丸发射（忠实模拟 sim.yaml shoot_delay=15ms 出膛延迟，出膛瞬间在大地惯性系严格叠加自车瞬时速度！）
    if (do_fire && (t - last_fire_t) >= kFireInterval - 1e-6) {
      last_fire_t = t;
      const double launch_t = t + cfg.planner.shoot_delay;
      // 用 15 ms 后精确的云台角（按当前角速度推进）与 15 ms 后自车真实位置/速度发射弹丸
      const double launch_yaw = utils::limit_rad(gimbal_yaw + gimbal_yaw_vel * cfg.planner.shoot_delay);
      const double launch_pitch_up = -(gimbal_pitch + gimbal_pitch_vel * cfg.planner.shoot_delay);
      const Eigen::Vector3d u_hat(
        std::cos(launch_pitch_up) * std::cos(launch_yaw),
        std::cos(launch_pitch_up) * std::sin(launch_yaw),
        std::sin(launch_pitch_up));
      bullets.push_back(Bullet{launch_t, sc.self_pos(launch_t), kBulletSpeed * u_hat + sc.self_vel(launch_t)});
      metrics.fired++;
    }

    // 7. 1 ms 子步精确 3D 弹丸飞行与碰撞判定
    for (auto it = bullets.begin(); it != bullets.end();) {
      bool done = false;
      for (int sub = 1; sub <= 10; ++sub) {
        const double ts = t + sub * (kDt / 10.0);
        if (ts < it->born_t) continue;
        const double age = ts - it->born_t;
        const Eigen::Vector3d pb =
          it->origin + it->vel * age + Eigen::Vector3d(0.0, 0.0, -0.5 * kG * age * age);
        const Eigen::Vector3d pe = sc.enemy_pos(ts);
        const double ey = utils::limit_rad(sc.enemy_omega * ts);
        double d_plate = 1e9;
        if (check_bullet_hit_armor(pb, pe, ey, sc.enemy_radius, sc.is_outpost, d_plate)) {
          metrics.hit++;
          metrics.resolved++;
          if (metrics.first_hit_s < 0.0) metrics.first_hit_s = ts;
          done = true;
          break;
        }
        it->min_miss_m = std::min(it->min_miss_m, d_plate);
        // 超过敌方距离平面 + 0.6 m 或超时 0.8 s 判脱靶结算
        const double r_bullet = (pb - it->origin).head<2>().norm();
        const double r_enemy = (pe - it->origin).head<2>().norm();
        if (age > 0.8 || r_bullet > r_enemy + 0.6) {
          metrics.resolved++;
          metrics.sum_miss_m += it->min_miss_m;
          done = true;
          break;
        }
      }
      if (done) it = bullets.erase(it);
      else ++it;
    }
  }
  return metrics;
}

}  // namespace

int main(int argc, char ** argv)
{
  if (argc < 2) {
    std::cerr << "Usage: test_moving_shoot_closed_loop <sim.yaml>\n";
    return 2;
  }
  try {
    utils::logger()->set_level(spdlog::level::err);
    test_self_velocity_estimator();

    const auto cfg = app_config::AppConfig::load(argv[1]);

    const std::vector<MotionScenario> scenarios = {
      {
        "S1_lateral_1.5ms_static_4m",
        8.0,
        [](double t) { return Eigen::Vector3d(0.0, 1.5 * t, 0.0); },
        [](double) { return Eigen::Vector3d(0.0, 1.5, 0.0); },
        [](double) { return Eigen::Vector3d(4.0, 4.0, 0.25); },
        0.0, 0.24, false, 2, 0.0, false
      },
      {
        "S2_accel_brake_4ms2_4m",
        8.0,
        [](double t) {
          // y(t) = 1.0 * sin(2.0 * t) -> v_max = 2.0 m/s, a_max = 4.0 m/s^2 持续强加减速
          return Eigen::Vector3d(0.3 * std::cos(1.5 * t), 1.0 * std::sin(2.0 * t), 0.0);
        },
        [](double t) {
          return Eigen::Vector3d(-0.45 * std::sin(1.5 * t), 2.0 * std::cos(2.0 * t), 0.0);
        },
        [](double) { return Eigen::Vector3d(4.0, 0.0, 0.25); },
        0.0, 0.24, false, 2, 0.0, false
      },
      {
        "S3_slalom_spin4_4m",
        8.0,
        [](double t) {
          // 哨兵 S 弯蛇形机动 v_max ~ 2.0 m/s, a_max ~ 3.6 m/s^2
          return Eigen::Vector3d(0.6 * std::sin(1.4 * t), 1.0 * std::sin(1.8 * t), 0.0);
        },
        [](double t) {
          return Eigen::Vector3d(0.84 * std::cos(1.4 * t), 1.8 * std::cos(1.8 * t), 0.0);
        },
        [](double) { return Eigen::Vector3d(4.0, 0.0, 0.25); },
        4.0, 0.24, false, 2, 0.0, false
      },
      {
        "S4_both_moving_5m",
        8.0,
        [](double t) { return Eigen::Vector3d(0.5 * std::sin(1.8 * t), 0.9 * std::sin(2.0 * t), 0.0); },
        [](double t) { return Eigen::Vector3d(0.9 * std::cos(1.8 * t), 1.8 * std::cos(2.0 * t), 0.0); },
        [](double t) { return Eigen::Vector3d(5.0 - 0.3 * t, -2.0 + 0.7 * t, 0.25); },
        0.0, 0.24, false, 2, 0.0, false
      },
      {
        "S5_far_6m_brake_turn",
        8.0,
        [](double t) { return Eigen::Vector3d(0.4 * std::sin(1.5 * t), 1.0 * std::sin(2.0 * t), 0.0); },
        [](double t) { return Eigen::Vector3d(0.6 * std::cos(1.5 * t), 2.0 * std::cos(2.0 * t), 0.0); },
        [](double) { return Eigen::Vector3d(6.0, 0.0, 0.25); },
        0.0, 0.24, false, 2, 0.0, false
      },
      {
        "S6_fault_injection",
        8.0,
        [](double t) { return Eigen::Vector3d(0.0, 1.0 * std::sin(1.8 * t), 0.0); },
        [](double t) { return Eigen::Vector3d(0.0, 1.8 * std::cos(1.8 * t), 0.0); },
        [](double) { return Eigen::Vector3d(4.0, 0.0, 0.25); },
        0.0, 0.24, true, 2, 0.0, false
      },
      {
        "S7_10hz_lio60ms_accel_4m",
        8.0,
        [](double t) { return Eigen::Vector3d(0.3 * std::cos(1.5 * t), 1.0 * std::sin(2.0 * t), 0.0); },
        [](double t) { return Eigen::Vector3d(-0.45 * std::sin(1.5 * t), 2.0 * std::cos(2.0 * t), 0.0); },
        [](double) { return Eigen::Vector3d(4.0, 0.0, 0.25); },
        0.0, 0.24, false, 10, 0.06, false
      },
      {
        "S8_outpost_moving_4.5m",
        8.0,
        [](double t) { return Eigen::Vector3d(0.4 * std::sin(1.2 * t), 1.0 * std::sin(1.6 * t), 0.0); },
        [](double t) { return Eigen::Vector3d(0.48 * std::cos(1.2 * t), 1.6 * std::cos(1.6 * t), 0.0); },
        [](double) { return Eigen::Vector3d(4.5, 0.0, 0.35); },
        2.51, 0.2765, false, 10, 0.06, true
      },
      {
        // 梯形「急停打靶」周期（4 s/周期）：0.5 s 加速至 2.0 m/s -> 0.5 s 巡航 -> 0.5 s 急刹至 0 -> 1.0 s 静止打靶 -> 反向重复
        "S9_10hz_lio_stop_shoot_4m",
        8.0,
        [](double t) {
          auto trap_pos_1cycle = [](double u) {
            if (u < 0.5) return 2.0 * u * u;
            if (u < 1.0) return 0.5 + 2.0 * (u - 0.5);
            if (u < 1.5) return 1.5 + 2.0 * (u - 1.0) - 2.0 * (u - 1.0) * (u - 1.0);
            if (u < 2.5) return 2.0;
            if (u < 3.0) return 2.0 - 2.0 * (u - 2.5) * (u - 2.5);
            if (u < 3.5) return 1.5 - 2.0 * (u - 3.0);
            return 0.5 - 2.0 * (u - 3.5) + 2.0 * (u - 3.5) * (u - 3.5);
          };
          const double u = std::fmod(t, 4.0);
          return Eigen::Vector3d(0.0, trap_pos_1cycle(u) - 1.0, 0.0);
        },
        [](double t) {
          const double u = std::fmod(t, 4.0);
          double vy = 0.0;
          if (u < 0.5) vy = 4.0 * u;
          else if (u < 1.0) vy = 2.0;
          else if (u < 1.5) vy = 2.0 - 4.0 * (u - 1.0);
          else if (u < 2.5) vy = 0.0;
          else if (u < 3.0) vy = -4.0 * (u - 2.5);
          else if (u < 3.5) vy = -2.0;
          else vy = -2.0 + 4.0 * (u - 3.5);
          return Eigen::Vector3d(0.0, vy, 0.0);
        },
        [](double) { return Eigen::Vector3d(4.0, 0.0, 0.25); },
        0.0, 0.24, false, 10, 0.06, false
      },
    };

    std::cout << "\n=== Moving-Shoot 3D Physics Closed-Loop A/B Benchmark ===\n";
    std::vector<std::string> failures;
    auto record_check = [&](bool ok, const std::string & msg) {
      if (!ok) failures.push_back(msg);
    };
    for (const auto & sc : scenarios) {
      const auto off = run_moving_closed_loop(cfg, sc, false);
      const auto on = run_moving_closed_loop(cfg, sc, true);
      std::cout << std::left << std::setw(28) << sc.name
                << " | OFF: " << std::setw(3) << off.hit << "/" << std::setw(3) << off.resolved
                << " (" << std::fixed << std::setprecision(1) << std::setw(5) << off.hit_rate() << "%)"
                << " | ON: " << std::setw(3) << on.hit << "/" << std::setw(3) << on.resolved
                << " (" << std::setw(5) << on.hit_rate() << "%)"
                << " | delta=" << std::showpos << (on.hit_rate() - off.hit_rate()) << "%"
                << std::noshowpos << " resets(OFF/ON)=" << off.lost_resets << "/" << on.lost_resets
                << "\n";

      if (sc.name == "S2_accel_brake_4ms2_4m") {
        record_check(on.hit_rate() >= 85.0 && on.hit_rate() > off.hit_rate() + 15.0 && on.hit > off.hit,
              "急加急刹场景开启自车速度补偿后命中率必须 >= 85% 且显著超越未补偿");
      } else if (sc.name == "S3_slalom_spin4_4m") {
        record_check(on.hit_rate() >= 78.0 && on.hit > off.hit && on.hit_rate() > off.hit_rate(),
              "S弯机动打 4 rad/s 小陀螺场景开启补偿后命中率与总命中数必须全面优于未补偿");
      } else if (sc.name == "S5_far_6m_brake_turn") {
        record_check(on.hit_rate() >= 60.0 && on.hit_rate() > off.hit_rate() + 15.0 && on.hit > off.hit,
              "6 m 远距机动场景开启补偿后命中率必须 >= 60% 且显著超越未补偿");
      } else if (sc.name == "S1_lateral_1.5ms_static_4m") {
        record_check(on.hit_rate() >= 95.0 && on.hit_rate() >= off.hit_rate() && on.hit >= off.hit,
              "匀速横移场景开启补偿后命中率必须 >= 95% 且命中数与命中率不劣于未补偿");
      } else if (sc.name == "S4_both_moving_5m") {
        record_check(on.hit_rate() >= 75.0 && on.hit_rate() > off.hit_rate(),
              "5 m 双动机动场景开启补偿后命中率必须 >= 75% 且优于未补偿");
      } else if (sc.name == "S6_fault_injection") {
        record_check(on.lost_resets == 0 && on.resolved > 20 && on.hit_rate() >= 55.0 &&
              on.hit_rate() > off.hit_rate(),
              "故障注入（超时/NaN/超速飞点）场景必须零丢跟、安全降级且优于未补偿");
      } else if (sc.name == "S7_10hz_lio60ms_accel_4m") {
        record_check(on.hit_rate() >= 75.0 && on.hit_rate() > off.hit_rate() + 10.0 && on.hit > off.hit,
              "真实 10 Hz /odom + 60 ms LIO 延迟工况下开启补偿后命中率必须 >= 75% 且显著超越未补偿");
      } else if (sc.name == "S8_outpost_moving_4.5m") {
        record_check(on.lost_resets == 0 && on.hit > off.hit && on.hit_rate() > off.hit_rate(),
              "移动打前哨站（10 Hz LIO）开启补偿后必须零丢跟且命中数与命中率均优于未补偿");
      } else if (sc.name == "S9_10hz_lio_stop_shoot_4m") {
        record_check(on.hit_rate() >= 82.0 && on.hit_rate() > off.hit_rate() && on.hit > off.hit,
              "10 Hz LIO 梯形急停打靶工况下开启补偿后不得因刹停过冲退化，命中率与命中数必须优于未补偿");
      }
    }
    if (!failures.empty()) {
      std::string joined;
      for (size_t i = 0; i < failures.size(); ++i) {
        if (i > 0) joined += " | ";
        joined += failures[i];
      }
      throw std::runtime_error(joined);
    }

    // 补充验证：底盘偏心杠杆臂 ω × r 与枪口云台切向速度前馈（精确物理值 + fail-closed 护栏）
    {
      using Clock = utils::SelfVelocityEstimator::Clock;
      const auto t0 = Clock::now();
      utils::SelfVelocityEstimator::Config lcfg;
      lcfg.gimbal_lever_arm_child = Eigen::Vector3d(0.15, 0.0, 0.0);  // 云台偏心 +15 cm
      lcfg.max_angular_speed_rad_s = 20.0;
      lcfg.lpf_alpha = 1.0;
      utils::SelfVelocityEstimator est(lcfg);

      // ω = (0, 0, +6 rad/s), r = (0.15, 0, 0) => ω × r = (0, +0.90, 0) m/s
      const bool ok = est.update_from_child_twist(
        Eigen::Quaterniond::Identity(), Eigen::Vector3d(1.0, 0.0, 0.0),
        Eigen::Vector3d(0.0, 0.0, 6.0), t0);
      const Eigen::Vector3d v = est.velocity(t0);
      if (!ok || (v - Eigen::Vector3d(1.0, 0.90, 0.0)).norm() > 1e-6) {
        throw std::runtime_error("底盘杠杆臂 ω × r 切向速度计算不准确");
      }
      // 角速度超限（> 20 rad/s）与 NaN 必须 fail-closed 归零
      const bool bad_w = est.update_from_child_twist(
        Eigen::Quaterniond::Identity(), Eigen::Vector3d(1.0, 0.0, 0.0),
        Eigen::Vector3d(0.0, 0.0, 30.0), t0 + std::chrono::milliseconds(20));
      if (bad_w || est.velocity(t0 + std::chrono::milliseconds(20)).norm() > 1e-9) {
        throw std::runtime_error("底盘角速度超限时必须 fail-closed 归零");
      }

      // 枪口切向速度：yaw=0, pitch=0, yaw_vel=+4 rad/s, pitch_vel=+2 rad/s(向下), L=0.22 m
      // => v_muzzle = (0, +0.88, -0.44) m/s
      const Eigen::Vector3d vm = utils::SelfVelocityEstimator::muzzle_tangential_velocity(
        0.0, 0.0, 4.0, 2.0, 0.22);
      if ((vm - Eigen::Vector3d(0.0, 0.88, -0.44)).norm() > 1e-6) {
        throw std::runtime_error("枪口云台切向速度公式不准确");
      }
      // NaN / 超速 / 零杆长必须 fail-closed 返回零向量
      const double nan = std::numeric_limits<double>::quiet_NaN();
      if (utils::SelfVelocityEstimator::muzzle_tangential_velocity(nan, 0.0, 1.0, 0.0, 0.22).norm() > 1e-9 ||
          utils::SelfVelocityEstimator::muzzle_tangential_velocity(0.0, 0.0, 50.0, 0.0, 0.22, 3.0).norm() > 1e-9 ||
          utils::SelfVelocityEstimator::muzzle_tangential_velocity(0.0, 0.0, 4.0, 0.0, 0.0).norm() > 1e-9) {
        throw std::runtime_error("枪口切向速度异常输入必须 fail-closed 归零");
      }
    }

    std::cout << "test_moving_shoot_closed_loop: ALL PASSED\n";
    return 0;
  } catch (const std::exception & e) {
    std::cerr << "FAILED: " << e.what() << "\n";
    return 1;
  }
}
