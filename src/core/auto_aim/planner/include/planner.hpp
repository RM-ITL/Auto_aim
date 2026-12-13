#ifndef AUTO_AIM__PLANNER_HPP
#define AUTO_AIM__PLANNER_HPP

#include <Eigen/Dense>
#include <list>
#include <optional>
#include <variant>

#include "app_config/app_config.hpp"
#include "performance_monitor.hpp"
#include "target.hpp"
#include "outpost_target.hpp"
#include "tinympc/tiny_api.hpp"

namespace plan
{
constexpr double DT = 0.01;
constexpr int HALF_HORIZON = 50;
constexpr int HORIZON = HALF_HORIZON * 2;

using Trajectory = Eigen::Matrix<double, 4, HORIZON>;  // yaw, yaw_vel, pitch, pitch_vel
using TargetVariant = std::variant<predict::Target, predict::OutpostTarget>;

struct Plan
{
  bool control = false;
  bool fire = false;
  float target_yaw = 0.F;
  float target_pitch = 0.F;
  float yaw = 0.F;
  float yaw_vel = 0.F;
  float yaw_acc = 0.F;
  float pitch = 0.F;
  float pitch_vel = 0.F;
  float pitch_acc = 0.F;
  int aim_plate_index = -1;
  float aim_plate_dist = 0.F;     // 预测到达时刻被选装甲板水平距离 (m)，<=0 表示未提供
  float aim_plate_cos_inc = 1.F;  // 预测到达时刻被选装甲板法向入射余弦
};

class Planner
{
public:
  Eigen::Vector4d debug_xyza;
  Planner(const app_config::PlannerConfig & config);

  // 子弹飞行时间补偿
  Plan plan(predict::Target target, double bullet_speed);
  // 系统延迟时间的补偿
  Plan plan(std::optional<predict::Target> target, double bullet_speed);

  // OutpostTarget 接口
  Plan plan(predict::OutpostTarget target, double bullet_speed);

  // 新增 TargetVariant 接口
  Plan plan(TargetVariant target, double bullet_speed);
  Plan plan(std::optional<TargetVariant> target, double bullet_speed);

private:
  int aim_sel_id_ = -1;
  int selected_plate_ = -1, pending_plate_ = -1;
  bool have_selection_ = false, command_valid_ = false;
  std::chrono::steady_clock::time_point selection_track_{};
  std::chrono::steady_clock::time_point selection_observation_{};
  std::chrono::steady_clock::time_point pending_since_{}, selected_since_{};
  predict::TrackingModelType selection_model_ = predict::TrackingModelType::Vehicle11D;
  int selection_switch_count_ = 0;
  double selection_settling_time_ = 0.0;
  double plate_switch_margin_, plate_switch_hold_time_, max_fire_aim_jump_;
  double last_command_yaw_ = 0.0, last_command_pitch_ = 0.0;

  void reset_selection();
  void select_plate(const predict::Target & target);
  bool plate_visible(const Eigen::Vector4d & plate) const;
  double plate_cos_incidence(const Eigen::Vector4d & plate) const;
  double yaw_offset_;
  double pitch_offset_;
  double fire_thresh_;
  double low_speed_delay_time_, high_speed_delay_time_, decision_speed_;  // 系统延迟时间的补偿
  double shoot_delay_;  // 拨盘发弹延迟(通信+拨弹+摩擦轮出膛)，与ω无关的物理常量
  double compute_lead_ = 0.0;  // MPC求解耗时的EMA估计(s)，用上一帧补这一帧(now→下发的compute空档)
  utils::PerformanceMonitor perf_;  // 统计 mpc_compute 耗时，定期打印

  TinySolver * yaw_solver_;
  TinySolver * pitch_solver_;

  void setup_yaw_solver(const app_config::PlannerConfig & config);
  void setup_pitch_solver(const app_config::PlannerConfig & config);

  Eigen::Matrix<double, 2, 1> aim(const predict::Target & target, double bullet_speed);
  // 轨迹生成过程中的连续预测
  Trajectory get_trajectory(predict::Target & target, double yaw0, double bullet_speed);

  // OutpostTarget 版本
  Eigen::Matrix<double, 2, 1> aim(const predict::OutpostTarget & target, double bullet_speed);
  Trajectory get_trajectory(predict::OutpostTarget & target, double yaw0, double bullet_speed);
};

}  // namespace auto_aim

#endif  // AUTO_AIM__PLANNER_HPP
