#include "single_armor_model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "math_tools.hpp"
#include "module/solver.hpp"

namespace motion_model
{
namespace
{
// 实车 100Hz 摆臂录包反演标定（2026-12-15）：
// - (16.0, 0.01, σ=10cm) 过慢(τ≈160ms)，快折返滞后 >30cm 反复触发拒收与 reinit 瞬跳；
// - (64.0, 0.0009, σ=3cm) 在高速偶发掉帧段(50~60Hz)速度增益 K_vel 偏大(7.7)，易产生端点过冲鞭打；
// - (25.0, 0.0025, σ=5cm) 兼顾低滞后(100Hz max_dxy≈22cm < 30cm 零拒收)与速度平滑(K_vel 降半)。
constexpr double kPositionAccelVariance = 25.0;
constexpr double kYawAccelVariance = 100.0;
constexpr double kPositionMeasurementVariance = 0.0025;
constexpr double kYawMeasurementVariance = 0.02;
constexpr int kMaxHealthyStaleFrames = 60;
constexpr double kMaxHealthyPositionVariance = 4.0;
constexpr double kMaxHealthyYawVariance = 4.0;
constexpr double kMaxHealthyYawRate = 30.0;
constexpr double kMaxHealthyNisFailRate = 0.8;

double clamp01(double value)
{
  return std::max(0.0, std::min(1.0, value));
}
}  // namespace

void SingleArmorModel::init(
  const solver::Armor_pose & armor_pose, int observed_id, double timestamp)
{
  Eigen::Vector4d xyza;
  xyza << armor_pose.world_position.x(),
          armor_pose.world_position.y(),
          armor_pose.world_position.z(),
          utils::limit_rad(armor_pose.world_orientation.yaw);
  init_from_xyza(xyza, Eigen::Vector3d::Zero(), 0.0, observed_id, timestamp);
}

void SingleArmorModel::init_from_vehicle(
  const Eigen::VectorXd & vehicle_x,
  const std::vector<Eigen::Vector4d> & vehicle_xyza,
  int observed_id,
  double timestamp)
{
  if (observed_id < 0 || observed_id >= static_cast<int>(vehicle_xyza.size())) {
    initialized_ = false;
    return;
  }

  Eigen::Vector3d armor_velocity = Eigen::Vector3d::Zero();
  double armor_yaw_rate = 0.0;

  if (vehicle_x.size() >= 11) {
    const int armor_num = static_cast<int>(vehicle_xyza.size());
    const bool use_l_h = armor_num == 4 && (observed_id == 1 || observed_id == 3);
    const double r_id = use_l_h ? vehicle_x[8] + vehicle_x[9] : vehicle_x[8];
    const double yaw = vehicle_xyza[observed_id][3];
    armor_yaw_rate = vehicle_x[7];

    armor_velocity.x() = vehicle_x[1] + r_id * std::sin(yaw) * armor_yaw_rate;
    armor_velocity.y() = vehicle_x[3] - r_id * std::cos(yaw) * armor_yaw_rate;
    armor_velocity.z() = vehicle_x[5];
  }

  init_from_xyza(
    vehicle_xyza[observed_id],
    armor_velocity,
    armor_yaw_rate,
    observed_id,
    timestamp);
}

void SingleArmorModel::reinit(
  const solver::Armor_pose & armor_pose,
  int observed_id,
  const Eigen::Vector3d & armor_velocity,
  double yaw_rate)
{
  const auto nis_x = x_filter_.recent_nis_failures;
  const auto nis_y = y_filter_.recent_nis_failures;
  const auto nis_z = z_filter_.recent_nis_failures;
  const auto nis_yaw = yaw_filter_.recent_nis_failures;
  const bool keep_history = initialized_;

  Eigen::Vector4d xyza;
  xyza << armor_pose.world_position.x(),
          armor_pose.world_position.y(),
          armor_pose.world_position.z(),
          utils::limit_rad(armor_pose.world_orientation.yaw);
  init_from_xyza(xyza, armor_velocity, yaw_rate, observed_id, armor_pose.timestamp);

  if (keep_history) {
    x_filter_.recent_nis_failures = nis_x;
    y_filter_.recent_nis_failures = nis_y;
    z_filter_.recent_nis_failures = nis_z;
    yaw_filter_.recent_nis_failures = nis_yaw;
  }
}

void SingleArmorModel::predict(double dt, const Eigen::Vector3d & self_vel)
{
  if (!initialized_) {
    return;
  }

  x_filter_.predict(dt, kPositionAccelVariance);
  y_filter_.predict(dt, kPositionAccelVariance);
  z_filter_.predict(dt, kPositionAccelVariance);
  if (self_vel.allFinite() && self_vel.squaredNorm() > 0.0) {
    // 已知自车世界系位移作为确定性控制输入扣除，使滤波器速度状态始终估计纯敌方大地绝对速度
    x_filter_.x[0] -= self_vel.x() * dt;
    y_filter_.x[0] -= self_vel.y() * dt;
    z_filter_.x[0] -= self_vel.z() * dt;
  }
  yaw_filter_.predict(dt, kYawAccelVariance);
  yaw_filter_.x[0] = utils::limit_rad(yaw_filter_.x[0]);
  stale_frames_++;
  last_timestamp_ += std::max(0.0, dt);
}

void SingleArmorModel::update(const solver::Armor_pose & armor_pose, int observed_id)
{
  if (!initialized_ || observed_id != observed_id_) {
    init(armor_pose, observed_id, armor_pose.timestamp);
    return;
  }

  x_filter_.update(armor_pose.world_position.x(), kPositionMeasurementVariance);
  y_filter_.update(armor_pose.world_position.y(), kPositionMeasurementVariance);
  z_filter_.update(armor_pose.world_position.z(), kPositionMeasurementVariance);
  yaw_filter_.update_angle(armor_pose.world_orientation.yaw, kYawMeasurementVariance);

  stale_frames_ = 0;
  last_timestamp_ = armor_pose.timestamp;
}

Eigen::Vector4d SingleArmorModel::xyza() const
{
  if (!initialized_) {
    return Eigen::Vector4d::Zero();
  }

  return Eigen::Vector4d(
    x_filter_.x[0],
    y_filter_.x[0],
    z_filter_.x[0],
    utils::limit_rad(yaw_filter_.x[0]));
}

Eigen::Vector3d SingleArmorModel::velocity() const
{
  if (!initialized_) {
    return Eigen::Vector3d::Zero();
  }
  return Eigen::Vector3d(x_filter_.x[1], y_filter_.x[1], z_filter_.x[1]);
}

Eigen::Vector4d SingleArmorModel::last_nis() const
{
  return Eigen::Vector4d(
    x_filter_.last_nis, y_filter_.last_nis, z_filter_.last_nis, yaw_filter_.last_nis);
}

Eigen::VectorXd SingleArmorModel::synthetic_vehicle_x(
  int armor_num, int observed_id, double r, double l, double h) const
{
  Eigen::VectorXd x11(11);
  x11.setZero();

  if (!initialized_ || armor_num <= 0) {
    return x11;
  }

  const int id = observed_id >= 0 ? observed_id : observed_id_;
  const double armor_num_d = static_cast<double>(armor_num);
  const auto armor_xyza = xyza();
  const double armor_yaw = armor_xyza[3];
  const bool use_l_h = armor_num == 4 && (id == 1 || id == 3);
  const double r_id = use_l_h ? r + l : r;

  const double base_yaw = utils::limit_rad(armor_yaw - id * 2.0 * CV_PI / armor_num_d);
  const double center_x = armor_xyza[0] + r_id * std::cos(armor_yaw);
  const double center_y = armor_xyza[1] + r_id * std::sin(armor_yaw);
  const double center_z = use_l_h ? armor_xyza[2] - h : armor_xyza[2];
  const double armor_yaw_rate = yaw_filter_.x[1];

  const double center_vx =
    x_filter_.x[1] - r_id * std::sin(armor_yaw) * armor_yaw_rate;
  const double center_vy =
    y_filter_.x[1] + r_id * std::cos(armor_yaw) * armor_yaw_rate;

  x11 << center_x,
         center_vx,
         center_y,
         center_vy,
         center_z,
         z_filter_.x[1],
         base_yaw,
         armor_yaw_rate,
         r,
         l,
         h;
  return x11;
}

bool SingleArmorModel::initialized() const { return initialized_; }

bool SingleArmorModel::healthy() const
{
  return initialized_ &&
         finite_state() &&
         stale_frames_ <= kMaxHealthyStaleFrames &&
         max_position_variance() < kMaxHealthyPositionVariance &&
         yaw_filter_.P(0, 0) < kMaxHealthyYawVariance &&
         std::abs(yaw_filter_.x[1]) < kMaxHealthyYawRate &&
         recent_nis_failure_rate() < kMaxHealthyNisFailRate;
}

double SingleArmorModel::confidence() const
{
  if (!initialized_) {
    return 0.0;
  }

  const double stale_penalty =
    std::min(0.3, static_cast<double>(stale_frames_) / kMaxHealthyStaleFrames * 0.3);
  const double position_cov_penalty =
    clamp01(max_position_variance() / kMaxHealthyPositionVariance) * 0.15;
  const double yaw_cov_penalty =
    clamp01(yaw_filter_.P(0, 0) / kMaxHealthyYawVariance) * 0.15;

  double confidence = 1.0;
  confidence -= clamp01(recent_nis_failure_rate()) * 0.5;
  confidence -= stale_penalty;
  confidence -= position_cov_penalty;
  confidence -= yaw_cov_penalty;
  return clamp01(confidence);
}

double SingleArmorModel::recent_nis_failure_rate() const
{
  if (!initialized_) {
    return 1.0;
  }

  return (
    x_filter_.recent_nis_failure_rate() +
    y_filter_.recent_nis_failure_rate() +
    z_filter_.recent_nis_failure_rate() +
    yaw_filter_.recent_nis_failure_rate()) / 4.0;
}

double SingleArmorModel::yaw_rate() const
{
  return initialized_ ? yaw_filter_.x[1] : 0.0;
}

int SingleArmorModel::observed_id() const { return observed_id_; }

int SingleArmorModel::stale_frames() const { return stale_frames_; }

void SingleArmorModel::init_from_xyza(
  const Eigen::Vector4d & xyza,
  const Eigen::Vector3d & armor_velocity,
  double yaw_rate,
  int observed_id,
  double timestamp)
{
  x_filter_.init(xyza[0], armor_velocity.x(), Eigen::Vector2d(0.01, 4.0));
  y_filter_.init(xyza[1], armor_velocity.y(), Eigen::Vector2d(0.01, 4.0));
  z_filter_.init(xyza[2], armor_velocity.z(), Eigen::Vector2d(0.01, 4.0));
  yaw_filter_.init(utils::limit_rad(xyza[3]), yaw_rate, Eigen::Vector2d(0.04, 4.0));

  observed_id_ = observed_id;
  stale_frames_ = 0;
  last_timestamp_ = timestamp;
  initialized_ = true;
}

bool SingleArmorModel::finite_state() const
{
  if (!initialized_) {
    return false;
  }

  const auto finite_vector2 = [](const Eigen::Vector2d & value) {
    return std::isfinite(value[0]) && std::isfinite(value[1]);
  };
  const auto finite_matrix2 = [](const Eigen::Matrix2d & value) {
    return value.allFinite();
  };

  return finite_vector2(x_filter_.x) &&
         finite_vector2(y_filter_.x) &&
         finite_vector2(z_filter_.x) &&
         finite_vector2(yaw_filter_.x) &&
         finite_matrix2(x_filter_.P) &&
         finite_matrix2(y_filter_.P) &&
         finite_matrix2(z_filter_.P) &&
         finite_matrix2(yaw_filter_.P);
}

double SingleArmorModel::max_position_variance() const
{
  return std::max({x_filter_.P(0, 0), y_filter_.P(0, 0), z_filter_.P(0, 0)});
}

}  // namespace motion_model
