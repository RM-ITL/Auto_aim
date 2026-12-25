#ifndef AUTO_AIM__SHOOTER_HPP
#define AUTO_AIM__SHOOTER_HPP

#include <chrono>
#include <string>
#include <variant>
#include <Eigen/Dense>

#include "app_config/app_config.hpp"
#include "gimbal.hpp"
#include "target.hpp"
#include "outpost_target.hpp"

namespace shooter
{
using TargetVariant = std::variant<predict::Target, predict::OutpostTarget>;

class Shooter
{
public:
  Shooter(const app_config::ShooterConfig & config);

  /// 检查跟踪误差是否在允许范围内（物理弦宽 + 倾角投影自适应椭圆判断）。
  /// 可选传入 Planner 预测到达时刻所选装甲板的水平距离与入射余弦，保持选板与开火评估单一真源。
  bool checkfire(
    double cmd_yaw, double cmd_pitch,
    const io::GimbalState & gs,
    const TargetVariant & target,
    double aim_plate_dist = 0.0,
    double aim_plate_cos_inc = 1.0);

private:
  bool should_inhibit_full_shape_fire(const TargetVariant & target);
  void reset_full_shape_state();

  double judge_distance_;
  double first_tolerance_;
  double second_tolerance_;
  bool auto_fire_;
  bool full_shape_mode_ = false;

  // Full Shape Mode 轨迹作用域施密特滞回状态（按目标建轨时间戳隔离）
  bool fs_same_dir_inhibited_ = false;
  bool has_fs_track_ = false;
  std::chrono::steady_clock::time_point fs_track_id_{};
  std::chrono::steady_clock::time_point fs_last_eval_t_{};
  armor_auto_aim::ArmorName fs_track_name_ = armor_auto_aim::ArmorName::not_armor;
};
}  // namespace shooter

#endif  // AUTO_AIM__SHOOTER_HPP