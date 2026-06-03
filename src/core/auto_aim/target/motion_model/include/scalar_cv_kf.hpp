#ifndef AUTO_AIM__SCALAR_CV_KF_HPP
#define AUTO_AIM__SCALAR_CV_KF_HPP

#include <Eigen/Dense>
#include <cstddef>
#include <deque>

namespace motion_model
{

class ScalarCVKalmanFilter
{
public:
  Eigen::Vector2d x = Eigen::Vector2d::Zero();  // value, velocity
  Eigen::Matrix2d P = Eigen::Matrix2d::Identity();
  std::deque<int> recent_nis_failures{0};
  std::size_t window_size = 100;
  double last_nis = 0.0;
  bool initialized = false;

  void init(double value, double velocity, const Eigen::Vector2d & p0_diag);
  void predict(double dt, double accel_variance);
  void update(double measurement, double measurement_variance);
  void update_angle(double measurement, double measurement_variance);
  double recent_nis_failure_rate() const;

private:
  void update_impl(double measurement, double measurement_variance, bool angle_residual);
  void push_nis_result(bool failed);
};

}  // namespace motion_model

#endif  // AUTO_AIM__SCALAR_CV_KF_HPP
