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
  // 与当前云台反馈同时钟域 (t = now) 的期望角，专供 Shooter::checkfire 比对，
  // 消除 plan.yaw(t + delay_time) 与 gs.yaw(t) 的时间参考系错位。
  float check_yaw = 0.F;
  float check_pitch = 0.F;
  int aim_plate_index = -1;
  float aim_plate_dist = 0.F;     // 预测到达时刻被选装甲板水平距离 (m)，<=0 表示未提供
  float aim_plate_cos_inc = 1.F;  // 预测到达时刻被选装甲板法向入射余弦
};

class Planner
{
public:
  Eigen::Vector4d debug_xyza;
  Planner(const app_config::PlannerConfig & config);
  ~Planner();
  Planner(const Planner &) = delete;
  Planner & operator=(const Planner &) = delete;
  Planner(Planner &&) = delete;
  Planner & operator=(Planner &&) = delete;

  // 子弹飞行时间补偿（支持可选自车世界系速度 self_vel，默认 Zero 100% 向后兼容）
  Plan plan(
    predict::Target target, double bullet_speed,
    const Eigen::Vector3d & self_vel = Eigen::Vector3d::Zero());
  // 系统延迟时间的补偿
  Plan plan(std::optional<predict::Target> target, double bullet_speed);

  // OutpostTarget 接口（同样支持可选自车速度前馈）
  Plan plan(
    predict::OutpostTarget target, double bullet_speed,
    const Eigen::Vector3d & self_vel = Eigen::Vector3d::Zero());

  // 新增 TargetVariant 接口
  Plan plan(
    TargetVariant target, double bullet_speed,
    const Eigen::Vector3d & self_vel = Eigen::Vector3d::Zero());
  Plan plan(std::optional<TargetVariant> target, double bullet_speed);
  // 允许调用方注入参考时钟与自车世界系速度（实车默认 steady_clock::now() / Zero）
  Plan plan(
    std::optional<TargetVariant> target, double bullet_speed,
    std::chrono::steady_clock::time_point now,
    const Eigen::Vector3d & self_vel = Eigen::Vector3d::Zero());
  // 控制是否在显式时钟重载中叠加挂钟 MPC 求解耗时补偿（实车默认 true；仿真时钟与离线单测可设 false 保确定性）
  void set_compensate_compute_time(bool enabled)
  {
    compensate_compute_time_ = enabled;
    if (!enabled) compute_lead_ = 0.0;
  }
  double last_effective_bullet_speed() const
  {
    return has_filtered_bullet_speed_ ? filtered_bullet_speed_ : bullet_speed_default_;
  }

private:
  int aim_sel_id_ = -1;
  int selected_plate_ = -1, pending_plate_ = -1;
  bool have_selection_ = false, command_valid_ = false;
  std::chrono::steady_clock::time_point selection_track_{};
  std::chrono::steady_clock::time_point selection_observation_{};
  std::chrono::steady_clock::time_point selection_prediction_{};
  std::chrono::steady_clock::time_point pending_since_{}, selected_since_{};
  predict::TrackingModelType selection_model_ = predict::TrackingModelType::Vehicle11D;
  int selection_switch_count_ = 0;
  double selection_settling_time_ = 0.0;
  double plate_switch_margin_, plate_switch_hold_time_, max_fire_aim_jump_;
  double max_yaw_acc_ = 20.0;
  double max_pitch_acc_ = 20.0;
  double max_yaw_vel_ = 8.0;
  double max_pitch_vel_ = 5.0;
  double vel_ff_ramp_time_ = 0.05;
  double last_command_yaw_ = 0.0, last_command_pitch_ = 0.0;
  // 速度前馈冷启动/换目标软渐入状态：独立于 reset_selection()，避免 OutpostTarget 每帧
  // reset_selection() 把前馈永锁为 0；优先使用 plan(optional, ..., now) 的单调 now 时钟避免 lead_time 抖动。
  bool ff_ramp_active_ = false;
  bool ff_ramp_completed_ = false;
  bool ff_ramp_is_outpost_ = false;
  std::chrono::steady_clock::time_point ff_ramp_track_{};
  std::chrono::steady_clock::time_point ff_ramp_start_{};
  std::optional<std::chrono::steady_clock::time_point> active_plan_now_;

  enum class SpinAimMode
  {
    NormalPlate,     // 常规 / 转速自适应切板 MPC 跟踪具体板 selected_plate_
    PreAimBoundary,  // 中高速窗外空档期：停靠来板边界点（锁存来板半径与高度），等待入窗平滑接板
    CenterDegraded,  // 超临界高速陀螺：退化为车体中心前缘点 + t_impact armor_on_ray 点射
  };
  SpinAimMode spin_aim_mode_ = SpinAimMode::NormalPlate;
  bool center_degraded_hyst_ = false;   // 进入/退出超临界中心退化的施密特滞回锁存
  int center_locked_pair_ = -1;         // 4 板车显著高低差时锁定的同高度板对 (0 -> {0,2}, 1 -> {1,3}, -1 -> 全部)
  int pre_aim_plate_id_ = -1;           // PreAimBoundary 锁存的即将入窗来板索引（防 1s 视界内高度/半径跳变）
  double pre_aim_half_window_ = 0.0;    // PreAimBoundary 锁存的本体半窗角 (rad)

  void reset_selection();
  void select_plate(const predict::Target & target);
  bool plate_visible(const Eigen::Vector4d & plate) const;
  double plate_cos_incidence(const Eigen::Vector4d & plate) const;
  double compute_spin_half_window(const predict::Target & target, bool & out_degraded) const;
  int pick_center_pair(const predict::Target & target) const;
  int pick_incoming_plate(
    const predict::Target & target, double center_yaw, double boundary_delta, double omega) const;
  Eigen::Vector4d compute_pre_aim_boundary_xyza(
    const predict::Target & target, int incoming_plate_id, double half_window) const;
  Eigen::Vector4d compute_center_aim_xyza(
    const predict::Target & target, int locked_pair, int & out_ref_id) const;
  bool check_armor_on_ray(
    const predict::Target & target, int locked_pair, int & out_hit_id,
    double & out_hit_dist, double & out_hit_cos) const;
  Eigen::Matrix<double, 2, 1> aim_point_xyz(
    const Eigen::Vector3d & xyz, double bullet_speed) const;
  double yaw_offset_;
  double pitch_offset_;
  double fire_thresh_;
  double low_speed_delay_time_, high_speed_delay_time_, decision_speed_;  // 系统延迟时间的补偿
  double max_track_spin_omega_ = 0.0;  // 可选超临界中心退化入口上限覆写 (rad/s)，0=纯物理公式自动决定
  double shoot_delay_;  // 拨盘发弹延迟(通信+拨弹+摩擦轮出膛)，与ω无关的物理常量
  double air_drag_k_ = 0.0;  // 单位质量二次空气阻力系数 (1/m)，0 走真空闭式解
  double bullet_speed_min_ = 10.0;
  double bullet_speed_max_ = 28.0;
  double bullet_speed_default_ = 22.0;
  double bullet_speed_lpf_alpha_ = 0.3;
  bool has_filtered_bullet_speed_ = false;
  double filtered_bullet_speed_ = 22.0;
  double last_raw_bullet_speed_ = 0.0;
  double active_lead_time_ = 0.0;  // 本帧 plan(optional, ...) 注入的 lead_time，用于填充同时钟域 check_yaw/pitch
  bool compensate_compute_time_ = true;  // 是否叠加挂钟 MPC 求解耗时 EMA
  double compute_lead_ = 0.0;  // MPC求解耗时的EMA估计(s)，用上一帧补这一帧(now→下发的compute空档)
  std::chrono::steady_clock::time_point last_fly_time_warn_{};
  utils::PerformanceMonitor perf_;  // 统计 mpc_compute 耗时，定期打印

  double filter_bullet_speed(double raw_speed);
  static bool solve_axis_mpc(
    TinySolver * solver,
    const Eigen::Ref<const Eigen::Matrix<double, 2, HORIZON>> & xref,
    double max_acc,
    Eigen::Matrix<double, 2, HORIZON> & x_proj,
    Eigen::Matrix<double, 1, HORIZON - 1> & u_proj);
  void fill_check_angles(
    Plan & plan,
    const Eigen::Matrix<double, 2, HORIZON> & yaw_proj,
    const Eigen::Matrix<double, 2, HORIZON> & pitch_proj,
    double yaw0, double lead_time) const;
  void reset_ff_ramp();
  void apply_vel_ff_guard(
    Plan & plan,
    bool is_outpost,
    bool bypass_ramp,
    std::chrono::steady_clock::time_point track_id,
    std::chrono::steady_clock::time_point eval_stamp);

  TinySolver * yaw_solver_ = nullptr;
  TinySolver * pitch_solver_ = nullptr;

  void setup_yaw_solver(const app_config::PlannerConfig & config);
  void setup_pitch_solver(const app_config::PlannerConfig & config);

  Eigen::Matrix<double, 2, 1> aim(const predict::Target & target, double bullet_speed);
  // 轨迹生成过程中的连续预测（同步透传 self_vel，使 MPC 前馈包含自车平移产生的视在角速度）
  Trajectory get_trajectory(
    predict::Target & target, double yaw0, double bullet_speed,
    const Eigen::Vector3d & self_vel = Eigen::Vector3d::Zero(),
    int delay_offset = 2);

  // OutpostTarget 版本
  Eigen::Matrix<double, 2, 1> aim(
    const predict::OutpostTarget & target, double bullet_speed, int locked_plate_id = -1);
  Trajectory get_trajectory(
    predict::OutpostTarget & target, double yaw0, double bullet_speed, int locked_plate_id,
    const Eigen::Vector3d & self_vel = Eigen::Vector3d::Zero());
};

}  // namespace auto_aim

#endif  // AUTO_AIM__PLANNER_HPP
