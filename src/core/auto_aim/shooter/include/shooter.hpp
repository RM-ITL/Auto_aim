#ifndef AUTO_AIM__SHOOTER_HPP
#define AUTO_AIM__SHOOTER_HPP

#include <string>
#include <variant>
#include <Eigen/Dense>

#include "app_config/app_config.hpp"
#include "gimbal.hpp"
#include "target.hpp"
#include "outpost_target.hpp"
#include "aimer.hpp"

namespace shooter
{
using TargetVariant = std::variant<predict::Target, predict::OutpostTarget>;

class Shooter
{
public:
  Shooter(const app_config::ShooterConfig & config);

  bool shoot(
    const io::GimbalCommand & command, const aimer::Aimer & aimer,
    const TargetVariant & target, const Eigen::Vector3d & gimbal_pos);

  /// 检查跟踪误差是否在允许范围内（物理弦宽 + 倾角投影自适应椭圆判断）。
  /// 可选传入 Planner 预测到达时刻所选装甲板的水平距离与入射余弦，保持选板与开火评估单一真源。
  bool checkfire(
    double cmd_yaw, double cmd_pitch,
    const io::GimbalState & gs,
    const TargetVariant & target,
    double aim_plate_dist = 0.0,
    double aim_plate_cos_inc = 1.0);

private:
  io::GimbalCommand last_command_;
  double judge_distance_;
  double first_tolerance_;
  double second_tolerance_;
  bool auto_fire_;
};
}  // namespace shooter

#endif  // AUTO_AIM__SHOOTER_HPP