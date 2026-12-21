#include "scalar_cv_kf.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "math_tools.hpp"

namespace motion_model
{
namespace
{
constexpr double kMinVariance = 1e-9;
constexpr double kNisThreshold95Dof1 = 3.841458820694124;
}  // namespace

void ScalarCVKalmanFilter::init(
  double value, double velocity, const Eigen::Vector2d & p0_diag)
{
  x << value, velocity;
  P = p0_diag.cwiseMax(Eigen::Vector2d::Constant(kMinVariance)).asDiagonal();
  recent_nis_failures.clear();
  last_nis = 0.0;
  initialized = true;
}

void ScalarCVKalmanFilter::predict(double dt, double accel_variance)
{
  if (!initialized) {
    return;
  }

  // dt 允许为负：Planner 会先反向预测半个 horizon 再正向生成轨迹（与 11D EKF 一致）。
  // Q = σ²·g·gᵀ，g = [dt²/2, dt]，对任意符号 dt 都半正定。
  const double safe_accel_variance = std::max(0.0, accel_variance);

  Eigen::Matrix2d F;
  F << 1.0, dt,
       0.0, 1.0;

  const double dt2 = dt * dt;
  const double dt3 = dt2 * dt;
  const double dt4 = dt2 * dt2;

  Eigen::Matrix2d Q;
  Q << dt4 * 0.25, dt3 * 0.5,
       dt3 * 0.5, dt2;
  Q *= safe_accel_variance;

  x = F * x;
  P = F * P * F.transpose() + Q;
  P = 0.5 * (P + P.transpose()).eval();
}

void ScalarCVKalmanFilter::update(double measurement, double measurement_variance)
{
  update_impl(measurement, measurement_variance, false);
}

void ScalarCVKalmanFilter::update_angle(double measurement, double measurement_variance)
{
  update_impl(measurement, measurement_variance, true);
}

double ScalarCVKalmanFilter::recent_nis_failure_rate() const
{
  if (!initialized || window_size == 0) {
    return 1.0;
  }

  // 统一失败率分母为 max(20, recent_nis_failures.size())：
  // 既防冷启动前几帧偶发 1~2 次失败触发误复位，又能及时反映连续拒收恶化。
  const int failures =
    std::accumulate(recent_nis_failures.begin(), recent_nis_failures.end(), 0);
  const std::size_t denom = std::max<std::size_t>(20, recent_nis_failures.size());
  return static_cast<double>(failures) / static_cast<double>(denom);
}

void ScalarCVKalmanFilter::update_impl(
  double measurement, double measurement_variance, bool angle_residual)
{
  const double safe_measurement_variance = std::max(kMinVariance, measurement_variance);

  if (!initialized) {
    init(measurement, 0.0, Eigen::Vector2d(safe_measurement_variance, 1.0));
    if (angle_residual) {
      x[0] = utils::limit_rad(x[0]);
    }
    return;
  }

  Eigen::RowVector2d H;
  H << 1.0, 0.0;

  const double predicted_measurement = x[0];
  double residual = measurement - predicted_measurement;
  if (angle_residual) {
    residual = utils::limit_rad(residual);
  }

  const double S = std::max(kMinVariance, (H * P * H.transpose())(0, 0) +
                                         safe_measurement_variance);
  const Eigen::Vector2d K = P * H.transpose() / S;

  x += K * residual;
  if (angle_residual) {
    x[0] = utils::limit_rad(x[0]);
  }

  const Eigen::Matrix2d I = Eigen::Matrix2d::Identity();
  const Eigen::Matrix2d KH = K * H;
  P = (I - KH) * P * (I - KH).transpose() +
      K * safe_measurement_variance * K.transpose();
  P = 0.5 * (P + P.transpose()).eval();

  last_nis = residual * residual / S;
  push_nis_result(last_nis > kNisThreshold95Dof1);
}

void ScalarCVKalmanFilter::push_nis_result(bool failed)
{
  recent_nis_failures.push_back(failed ? 1 : 0);
  while (recent_nis_failures.size() > window_size) {
    recent_nis_failures.pop_front();
  }
}

}  // namespace motion_model
